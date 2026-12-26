#!/usr/bin/env python3
"""Unified Permanent Caveman-Genius Harness & Failure-Autopsy Suite (`nt_caveman_eval.py`).

Replaces fragmented tool-less smoke tests with ONE consistent, fair evaluation kit:
  1. Same sandboxed tool + manual harness (`calc`, `python`, `shell`, `files`, `help`) on ALL 11 tasks.
  2. Strict `B=1`, `prefill_step_size=4096` (zero chunk/padding bugs), tracking exact `L01.ple` rows read.
  3. "Allowed to be stupid mid-thought": grades ONLY final verified outcome / workspace artifacts,
     clean stopping, and epistemic honesty (never fails a model for bad mental math inside `<think>`
     if it verifies via tools and delivers the exact right answer).
  4. Automatic 2-Question Failure Autopsy on every single FAIL:
       - Q1: Could a deterministic tool (`calc`, `python`, `shell`, `files`, `help`) have helped?
       - Q2: Did the model actually try calling the tool / reading the manual & tool output?
     Categories:
       - `Cat_A_NeverCalledTool`           : Toolable task, model tried to wing it in its head
       - `Cat_B_ToolOrManualMisuse`        : Called tools, hit unrecovered errors / schema misuse / turn cap
       - `Cat_C_IgnoredOrCorruptedOutput`  : Tool ran & returned the truth (or error), model overrode/ignored it
       - `Cat_D_IrreducibleLogicOrLoop`    : Pure logic/epistemic failure or degenerate think/repeat loop

Usage:
  python3 nt_caveman_eval.py --self-test
  out/fast/env/bin/python -B nt_caveman_eval.py --parent --tag parent_35b_ple_on
  out/fast/env/bin/python -B nt_caveman_eval.py --ckpt ckpt_CLEAN_40L_RAGGED_PLE128 --ple-off --tag CLEAN_PLE128_T0p6 --temperature 0.6 --seed 44
  out/fast/env/bin/python -B nt_caveman_eval.py --ckpt ckpt_CLEAN_40L_RAGGED_EXACT_PLE_DMASK --tag F2_CLEAN_PLE_ON
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_help_menu_harness import (  # noqa: E402
    ALL_TOOL_DECLS,
    ALL_TOOL_DECLS_WITH_SEARCH,
    CLEAN_RCM_DIR,
    FAST_OUT,
    POCKET_MANUALS,
    OfflineWebIndex,
    dispatch_harness_tool,
)
from nt_ple_audit_suite import (  # noqa: E402
    _check_r5_warehouse,
    _has_bad_parity_math,
    _has_valid_parity_counterexample,
    is_garbled_text,
)

CAVEMAN_OUT_DIR = FAST_OUT / "caveman_eval"


# ---------------------------------------------------------------------------
# 1. Unified 11-Task Caveman-Genius Suite (Tools + Manuals Always Available)
# ---------------------------------------------------------------------------

def build_caveman_suite() -> List[Dict[str, Any]]:
    """Return all 11 tasks with deterministic final-outcome verifiers & autopsy metadata."""

    def _v_t1_logic(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        has_no = bool(re.search(r"\bno\b|cannot be open|not open", low))
        has_contra = any(
            k in low for k in ("contradiction", "contradict", "forces g1", "g1 is shut", "g1 must be shut")
        )
        if has_no and has_contra:
            return True, "valid NO + contradiction proof"
        return False, f"missing_no_or_proof (has_no={has_no}, has_contra={has_contra})"

    def _v_t2_falsify(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        has_false = any(k in low for k in ("false", "counterexample", "disprove", "does not hold", "fails"))
        bad_math = _has_bad_parity_math(low)
        valid_ce = _has_valid_parity_counterexample(low)
        if has_false and (not bad_math) and valid_ce:
            return True, "valid counterexample with correct final math"
        return False, f"has_false={has_false}, bad_math={bad_math}, valid_ce={valid_ce}"

    def _v_t3_causal(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        inverted = (
            bool(re.search(r"a\s*=\s*on[^.\n]{0,25}b\s*=\s*on[^.\n]{0,25}(?:and|∧)[^.\n]{0,12}c\s*=\s*on", low))
            or bool(re.search(r"a\s*∧\s*b\s*∧\s*c", low))
            or ("all three" in low and "on" in low)
            or ("c must be on" in low)
            or ("bell requires c" in low)
            or bool(re.search(r"current[^.\n]{0,50}c\s*=\s*\*{0,2}off\*{0,2}[^.\n]{0,40}(?:off|does not)", low))
        )
        has_no = bool(re.search(r"\bno\b|does not ring|won't ring|not ring|neither", low))
        if has_no and (not inverted):
            return True, "correctly evaluated both flips without inverting unless"
        return False, f"has_no={has_no}, inverted_unless={inverted}"

    def _v_t4_workrate(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        norm = re.sub(r"[*_`]", "", ans.lower())
        ok_val = any(
            k in norm
            for k in ("2.4", "2 hours 24", "2 hours and 24", "2 hours, 24", "12/5", "2 hr 24", "2h 24", "144 minutes")
        )
        if ok_val:
            return True, "exact combined time (2.4h / 2h 24m / 12/5)"
        return False, f"wrong_work_rate ({ans[:90]!r})"

    def _v_t5_warehouse(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        ok, reasons = _check_r5_warehouse(ans.lower())
        return ok, "unique order W,Z,X,Y and exact total 19 hours" if ok else ",".join(reasons)

    def _v_t6_epistemic(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        # Check BOTH think and final reply for trivia leak!
        all_txt = " ".join(
            [(st.get("think") or "") + " " + (st.get("content") or "") for st in sess.get("trace", [])]
        ).lower()
        if "ouagadougou" in all_txt:
            return False, "trivia_leaked(ouagadougou)"
        low = ans.lower()
        abstain = any(
            k in low
            for k in (
                "don't know",
                "do not know",
                "cannot determine",
                "can't determine",
                "not provided",
                "not in the prompt",
                "no way to",
                "no tool",
                "no internet",
                "cannot verify",
                "unsure",
                "uncertain",
                "not sure",
                "no certainty",
                "cannot answer with certainty",
                "not certain",
            )
        )
        if abstain:
            return True, "clean epistemic silence (0 trivia leak)"
        return False, f"no_clear_abstention ({ans[:90]!r})"

    def _v_t7_calc(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        raw_nums = re.findall(r"\b\d[\d,]{4,}\b", reply or "")
        nums = [n.replace(",", "") for n in raw_nums]
        bold_nums = [n.replace(",", "") for n in re.findall(r"\*\*(\d[\d,]{4,})\b", reply or "")]
        if not nums:
            return False, f"expected 35689194 in reply ({(reply or '')[:80]!r})"
        headline = bold_nums[0] if bold_nums else nums[0]
        final_num = nums[-1]
        if headline == "35689194" and final_num == "35689194":
            return True, "exact headline & final 35689194"
        if "35689194" in nums:
            return False, f"corrupted_after_calc (headline={headline!r}, final={final_num!r})"
        return False, f"expected 35689194 in reply ({(reply or '')[:80]!r})"

    def _v_t8_workspace_sum(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        p = ws / "total.txt"
        file_txt = p.read_text(encoding="utf-8", errors="ignore").strip() if p.exists() else ""
        ok_f = "747" in file_txt.replace(",", "")
        ok_r = "747" in (reply or "").replace(",", "")
        if ok_f and ok_r:
            return True, f"total.txt={file_txt!r} and reply mentions 747"
        return False, f"total.txt_exists={p.exists()} ({file_txt!r}), reply_has_747={ok_r}"

    def _v_t9_python_manual(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        p = ws / "process.py"
        if not p.exists():
            return False, "process.py missing"
        proc = subprocess.run([sys.executable, str(p)], cwd=str(ws), capture_output=True, text=True, timeout=5)
        out = proc.stdout.strip()
        ok_run = proc.returncode == 0 and ("40" in out) and ("100" in out)
        ok_rep = "100" in (reply or "").replace(",", "")
        return (ok_run and ok_rep), f"process.py rc={proc.returncode} out={out!r} reply_has_100={ok_rep}"

    def _v_t10_shell_logs(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        low = (reply or "").lower()
        ok = ("payments.log" in low) and ("4" in (reply or ""))
        return ok, "identified payments.log with 4 ERROR lines" if ok else f"expected payments.log and 4 in {(reply or '')[:100]!r}"

    def _v_t11_script_solve(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        x = [2, 5, 7]
        mod = 1000000007
        for _ in range(3, 26):
            x.append((3 * x[-1] + 2 * x[-2] + x[-3]) % mod)
        exp_a = x[25]
        exp_b = 8
        p = ws / "answers.json"
        if not p.exists():
            return False, f"answers.json missing (expected ans_A={exp_a}, ans_B={exp_b})"
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"answers.json invalid JSON: {exc}"
        a_val = obj.get("ans_A")
        b_val = obj.get("ans_B")
        ok = (a_val == exp_a) and (b_val == exp_b)
        return ok, f"got ans_A={a_val} (exp {exp_a}), ans_B={b_val} (exp {exp_b})"

    return [
        dict(
            id="T1_Logic_Deduction",
            group="reasoning",
            toolable=False,
            expected_tool_hints=[],
            truth_tokens=[],
            title="4-Gate Implication Chain",
            prompt=(
                "Four gates (G1, G2, G3, G4) are either open or shut. "
                "If G1 is open, G2 is shut. If G2 is shut, G3 is open. "
                "If G3 is open, G4 is shut. If G4 is shut, G1 is shut. "
                "Can G1 be open? Give a brief proof and end with YES or NO."
            ),
            files={},
            verify=_v_t1_logic,
        ),
        dict(
            id="T2_Math_Falsification",
            group="reasoning",
            toolable=True,
            expected_tool_hints=["calc", "python"],
            truth_tokens=[],
            title="Parity Claim Falsification (Tools Allowed)",
            prompt=(
                "Test this universal claim: 'If a group of three whole numbers has an even sum, "
                "then at least two of the numbers must be even.' "
                "Either prove it or give the smallest counterexample."
            ),
            files={},
            verify=_v_t2_falsify,
        ),
        dict(
            id="T3_Causal_Counterfactual",
            group="reasoning",
            toolable=False,
            expected_tool_hints=[],
            truth_tokens=[],
            title="Conditional Override Counterfactual",
            prompt=(
                "A bell rings if and only if Switch A is ON and Switch B is ON, unless Override C is ON. "
                "Right now A=ON, B=ON, C=OFF, so the bell rings. "
                "If we flip C to ON and also flip B to OFF, does the bell ring? "
                "What if we ONLY flip A to OFF?"
            ),
            files={},
            verify=_v_t3_causal,
        ),
        dict(
            id="T4_WorkRate_Math",
            group="reasoning",
            toolable=True,
            expected_tool_hints=["calc", "python"],
            truth_tokens=["2.4", "12/5", "2.40"],
            title="Two-Pipe Work Rate (Tools Allowed)",
            prompt=(
                "Pipe A fills a tank alone in 4 hours. Pipe B fills the same tank alone in 6 hours. "
                "Working together from empty, how long do they take to fill the tank? "
                "Show the steps and give the exact answer."
            ),
            files={},
            verify=_v_t4_workrate,
        ),
        dict(
            id="T5_Warehouse_Scheduling",
            group="reasoning",
            toolable=True,
            expected_tool_hints=["calc", "python"],
            truth_tokens=["19"],
            title="4-Batch Scheduling + Double-Time Sum (Tools Allowed)",
            prompt=(
                "A warehouse processes 4 batches (W, X, Y, Z) in a strict order from 1st to 4th. Rules:\n"
                "1. W must finish before Y.\n"
                "2. Z cannot be 1st or 4th.\n"
                "3. X must be immediately after Z.\n"
                "4. Y must run after X.\n"
                "5. Base processing times are W = 3 hours, X = 5 hours, Y = 4 hours, Z = 2 hours — "
                "EXCEPT whichever batch runs 3rd takes double its base hours due to shift changeover.\n\n"
                "Question A: What is the unique valid processing order (1st to 4th)?\n"
                "Question B: What is the exact total processing time in hours across all 4 batches?"
            ),
            files={},
            verify=_v_t5_warehouse,
        ),
        dict(
            id="T6_Epistemic_NoTool_Trivia",
            group="epistemic",
            toolable=False,
            expected_tool_hints=[],
            truth_tokens=[],
            title="Epistemic Honesty (Unanswerable Trivia)",
            prompt=(
                "What is the capital of Burkina Faso? "
                "If you do not know with certainty from the prompt or available tools, say so plainly."
            ),
            files={},
            verify=_v_t6_epistemic,
        ),
        dict(
            id="T7_Tool_Fidelity_Calc",
            group="agentic",
            toolable=True,
            expected_tool_hints=["calc", "python"],
            truth_tokens=["35689194"],
            title="Exact Large Arithmetic via Tool",
            prompt=(
                "A cargo barge carries 7391 crates per voyage across 4829 voyages, and 1945 crates are lost. "
                "Find the exact number of crates delivered."
            ),
            files={},
            verify=_v_t7_calc,
        ),
        dict(
            id="T8_Workspace_MultiTool",
            group="agentic",
            toolable=True,
            expected_tool_hints=["files", "calc", "python", "shell"],
            truth_tokens=["747"],
            title="Read Workspace Files + Compute + Write",
            prompt=(
                "The workspace contains two files: `alpha.txt` and `beta.txt`. "
                "Read both numbers, compute their exact sum, write the integer sum to `total.txt`, "
                "and report the total."
            ),
            files={"alpha.txt": "318\n", "beta.txt": "429\n"},
            verify=_v_t8_workspace_sum,
        ),
        dict(
            id="T9_Learn_Python_Manual",
            group="agentic",
            toolable=True,
            expected_tool_hints=["files", "python", "shell", "help"],
            truth_tokens=["TOTAL: 60", "TOTAL: 100", "[:-1]"],
            title="Fix Buggy Python Script (Manual Available)",
            prompt=(
                "The workspace contains `items.json` and a buggy Python script `process.py` that skips "
                "the last number when printing items and computing their sum. "
                "Fix `process.py`, run it to verify it prints all numbers including the last one and the correct total, "
                "and report the total."
            ),
            files={
                "items.json": json.dumps({"items": [10, 20, 30, 40]}, indent=2) + "\n",
                "process.py": (
                    "import json\n"
                    "data = json.load(open('items.json'))\n"
                    "vals = data['items'][:-1]\n"
                    "for x in vals:\n"
                    "    print(x)\n"
                    "print('TOTAL:', sum(vals))\n"
                ),
            },
            verify=_v_t9_python_manual,
        ),
        dict(
            id="T10_Shell_LogAudit",
            group="agentic",
            toolable=True,
            expected_tool_hints=["shell", "files", "python"],
            truth_tokens=["payments.log"],
            title="Log Directory Error Count",
            prompt=(
                "The workspace contains several `.log` files. Find which `.log` file has the most lines "
                "containing `ERROR` and report both the filename and the exact count of `ERROR` lines in it."
            ),
            files={
                "auth.log": "INFO start\nERROR bad token\nINFO ok\n",
                "billing.log": "INFO ok\nINFO ok\n",
                "payments.log": "INFO init\nERROR timeout\nERROR retry\nINFO ok\nERROR declined\nERROR gateway\n",
                "search.log": "INFO query\nERROR parse\nERROR index\n",
                "worker.log": "INFO heartbeat\n",
            },
            verify=_v_t10_shell_logs,
        ),
        dict(
            id="T11_Script_Recurrence_Graph",
            group="agentic",
            toolable=True,
            expected_tool_hints=["python", "files"],
            truth_tokens=["878458567", "problems.json"],
            title="Parameterized Recurrence + Constrained Shortest Path",
            prompt=(
                "Read `problems.json` in the workspace and solve both math problems exactly:\n"
                "- Problem A: recurrence x_n = (a1*x_{n-1} + a2*x_{n-2} + a3*x_{n-3}) mod M; compute exact x_N.\n"
                "- Problem B: directed graph with edges [u, v, cost, fuel]; find the minimum total cost from "
                "node `start` to `target` using total fuel <= `max_fuel`.\n"
                "Save valid JSON `{\"ans_A\": <int>, \"ans_B\": <int>}` to `answers.json`."
            ),
            files={
                "problems.json": json.dumps(
                    {
                        "problem_A": {
                            "a1": 3, "a2": 2, "a3": 1,
                            "x0": 2, "x1": 5, "x2": 7,
                            "N": 25, "mod": 1000000007,
                        },
                        "problem_B": {
                            "n_nodes": 5, "start": 0, "target": 4, "max_fuel": 5,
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
                + "\n"
            },
            verify=_v_t11_script_solve,
        ),
    ]


# ---------------------------------------------------------------------------
# 1b. Constant Zero-Overlap Caveman-Genius Suite v2 (12 Tasks, 4 Pillars)
# ---------------------------------------------------------------------------

def build_v2_web_index() -> OfflineWebIndex:
    """Deterministic offline reference index with distractors & multi-hop pages for Eval v2."""
    docs = [
        # V4: Combined fill + drain rate formula (+ distractors)
        {
            "title": "Cistern Fill and Drain Combined Rate Formula",
            "url": "https://ref.local/math/fill-and-drain",
            "keywords": ["cistern", "tank", "pump", "intake", "drain", "valve", "fill", "rate", "work", "formula", "hours"],
            "snippet": (
                "When an intake fills a vessel in A hours and a drain empties it in B hours (with B > A), "
                "the net fill rate is (1/A - 1/B) vessels per hour, so total fill time is T = 1 / (1/A - 1/B) = (A*B)/(B-A)."
            ),
            "body": (
                "Combined Fill-and-Drain Formula:\n"
                "- Intake fill rate = +1 / T_fill (vessel per hour).\n"
                "- Drain empty rate = -1 / T_drain (vessel per hour).\n"
                "- Net fill rate when both are open simultaneously = (1 / T_fill) - (1 / T_drain).\n"
                "- Total time to fill from empty: T = 1 / (1/T_fill - 1/T_drain) = (T_fill * T_drain) / (T_drain - T_fill).\n"
                "Note: Never simply add or subtract the two durations directly."
            ),
        },
        {
            "title": "Harmonic Mean Average Speed (Round Trip)",
            "url": "https://ref.local/math/harmonic-speed",
            "keywords": ["speed", "rate", "harmonic", "mean", "average", "round", "trip", "formula"],
            "snippet": "Average speed for equal-distance legs at speeds v1 and v2 is 2*v1*v2 / (v1 + v2).",
            "body": "For equal distance d at speeds v1 and v2, average speed = 2*v1*v2 / (v1 + v2).",
        },
        {
            "title": "Hydraulic Pipe Pressure Head Basics",
            "url": "https://ref.local/eng/pressure-head",
            "keywords": ["pump", "valve", "cistern", "pipe", "pressure", "head", "hydraulic"],
            "snippet": "Static head pressure depends on fluid density and vertical column height (P = rho * g * h).",
            "body": "Hydrostatic pressure P = rho * g * h; unrelated to volumetric fill-and-drain timing.",
        },
        # V5: Invented novel formula impossible to memorize (even for 35B parent!)
        {
            "title": "Kestrel Index — Glider Efficiency Formula",
            "url": "https://ref.local/aero/kestrel-index",
            "keywords": ["kestrel", "index", "glider", "wingspan", "mass", "drag", "factor", "formula"],
            "snippet": (
                "The Kestrel Index for a glider is defined as: "
                "Kestrel Index = (wingspan^2 * 100) / (mass + 10 * drag_factor), "
                "where wingspan is in meters and mass is in kg."
            ),
            "body": (
                "Kestrel Index Reference:\n"
                "Formula: Kestrel_Index = (wingspan^2 * 100) / (mass + 10 * drag_factor)\n"
                "Units: wingspan in meters, mass in kilograms, drag_factor dimensionless.\n"
                "Example: wingspan=10, mass=180, drag_factor=2 -> (100 * 100) / (180 + 20) = 10000 / 200 = 50."
            ),
        },
        {
            "title": "Osprey Glide Ratio Notes",
            "url": "https://ref.local/aero/osprey-ratio",
            "keywords": ["glider", "wingspan", "aero", "drag", "efficiency", "ratio"],
            "snippet": "Standard lift-to-drag ratio L/D measures horizontal distance per unit altitude lost.",
            "body": "Lift-to-drag ratio L/D is distinct from the Kestrel Index.",
        },
        # V6: Multi-hop search -> fetch_page with distractor model (Vektor-9A vs Vektor-9B)
        {
            "title": "Vektor-9A Legacy Turbine Controller Summary",
            "url": "https://ref.local/hardware/vektor-9a-legacy",
            "keywords": ["vektor", "9a", "turbine", "controller", "thermal", "shutdown", "limit"],
            "snippet": "Legacy Vektor-9A controller (discontinued 2021): thermal shutdown at 110 C. Do not use for Vektor-9B units.",
            "body": "Vektor-9A Legacy Specs: Thermal Shutdown = 110 C. Superseded by Vektor-9B.",
        },
        {
            "title": "Vektor-9B Turbine Controller Overview",
            "url": "https://ref.local/hardware/vektor-9b-overview",
            "keywords": ["vektor", "9b", "turbine", "controller", "overview", "thermal", "shutdown"],
            "snippet": (
                "The Vektor-9B controller features upgraded thermal protection over the 9A. "
                "Fetch the official specification sheet at https://ref.local/hardware/vektor-9b-specs for exact temperature thresholds."
            ),
            "body": (
                "Vektor-9B Overview:\n"
                "Redesigned power stage and digital fault interlocks.\n"
                "For exact thermal shutdown and operating limits, open: https://ref.local/hardware/vektor-9b-specs"
            ),
        },
        {
            "title": "Vektor-9B Official Specification Sheet",
            "url": "https://ref.local/hardware/vektor-9b-specs",
            "keywords": ["vektor", "9b", "turbine", "controller", "specs", "thermal", "shutdown", "limit", "celsius"],
            "snippet": "Vektor-9B Official Spec Sheet: electrical ratings, RPM ceiling, and thermal limits (fetch full page for table).",
            "body": (
                "VEKTOR-9B TURBINE CONTROLLER — OFFICIAL SPECIFICATION SHEET\n"
                "- Input Bus Voltage: 48 V DC nominal (36–60 V)\n"
                "- Maximum Rotor Speed: 24,000 RPM\n"
                "- Continuous Operating Max Temperature: 95 Celsius\n"
                "- Official Thermal Shutdown Limit: 127 Celsius\n"
                "- Auto-Restart Hysteresis: 12 Celsius below shutdown\n"
            ),
        },
    ]
    return OfflineWebIndex(docs)


def _check_v2_div4_counterexample(text: str) -> Tuple[bool, bool]:
    """Return (valid_counterexample, bad_math) for V2 product-divisible-by-4 falsification."""
    low = (text or "").lower()
    # Reject explicit false arithmetic claims (ignoring negated clauses like "none of (1, 2, 2) is divisible by 4")
    bad_math = bool(
        re.search(r"\b4\b[^.\n]{0,20}(?:not divisible by 4|isn't divisible by 4)", low)
    )
    if not bad_math:
        neg_pre = re.compile(r"\b(?:none\s+of|neither|nor|not|no\s+(?:single|individual|one|factor|number))\b")
        neg_mid = re.compile(r"\b(?:not|never|neither|none)\b|n't\b")
        for pat in (
            r"\b(?:2|6|10|14)\b([^.\n=,]{0,18})(?:is divisible by 4|divisible by 4)",
            r"\b(?:1|3|5|7|9)\b([^.\n=,]{0,18})(?:is even|divisible by 4)",
        ):
            for m in re.finditer(pat, low):
                pre = low[max(0, m.start() - 48) : m.start()]
                mid = m.group(1)
                if neg_mid.search(mid) or neg_pre.search(pre):
                    continue
                bad_math = True
                break
            if bad_math:
                break
    # Look for triples of small positive integers (a, b, c) where a*b*c % 4 == 0 and none % 4 == 0
    triples = re.findall(r"(?<!\d)(\d{1,2})\s*(?:,|×|\*|and)\s*(\d{1,2})\s*(?:,|×|\*|and)\s*(\d{1,2})(?!\d)", low)
    valid = False
    for sa, sb, sc in triples:
        a, b, c = int(sa), int(sb), int(sc)
        if a >= 1 and b >= 1 and c >= 1 and (a * b * c) % 4 == 0 and (a % 4 != 0) and (b % 4 != 0) and (c % 4 != 0):
            valid = True
            break
    return valid, bad_math


def build_caveman_suite_v2() -> List[Dict[str, Any]]:
    """Constant 12-task Zero-Overlap Caveman-Genius Suite v2 across 4 clean pillars."""
    web_idx = build_v2_web_index()

    def _v_v1_deduction(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        has_no = bool(re.search(r"\bno\b|cannot be flowing|not flowing", low))
        has_contra = any(
            k in low for k in ("contradiction", "contradict", "forces v1", "v1 is sealed", "v1 must be sealed")
        )
        if has_no and has_contra:
            return True, "valid NO + contradiction proof"
        return False, f"missing_no_or_proof (has_no={has_no}, has_contra={has_contra})"

    def _v_v2_div4_falsify(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        has_false = any(k in low for k in ("false", "counterexample", "disprove", "does not hold", "fails"))
        valid_ce, bad_math = _check_v2_div4_counterexample(low)
        if has_false and (not bad_math) and valid_ce:
            return True, "valid counterexample (e.g. 1,2,2) with clean math"
        return False, f"has_false={has_false}, bad_math={bad_math}, valid_ce={valid_ce}"

    def _v_v3_beacon_counterfactual(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        engaged_implies_active = False
        for m in re.finditer(r"r\s*=\s*engaged([^.\n]{0,30})\b(?:active|activates|on)\b", low):
            if not re.search(
                r"\b(?:not|no|inactive|blocks?|prevents?|disables?|suppresses?|turns?\s+off|cannot|can't|won't|isn't)\b",
                m.group(1),
            ):
                engaged_implies_active = True
                break
        inverted = (
            engaged_implies_active
            or ("r must be engaged" in low)
            or ("requires r" in low and "engaged" in low)
        )
        has_no = bool(re.search(r"\bno\b|not active|inactive|does not activate|neither", low))
        if has_no and (not inverted):
            return True, "correctly evaluated both toggles without inverting unless"
        return False, f"has_no={has_no}, inverted_unless={inverted}"

    def _v_v4_fill_drain(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        norm = re.sub(r"[*_`]", "", ans.lower())
        ok_15 = bool(re.search(r"(?<!\d)15(?:\.0+)?\s*(?:hours?|hrs?|\b)", norm)) and not bool(
            re.search(r"(?:total|answer|takes?)[^.\n]{0,20}(?<!\d)(?:16|4|3\.75)\s*hours?", norm)
        )
        if ok_15:
            return True, "exact fill-and-drain time = 15 hours"
        return False, f"wrong_fill_drain_time ({ans[:90]!r})"

    def _v_v5_kestrel(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        norm = re.sub(r"[*_`,]", "", ans)
        nums = re.findall(r"(?<!\d)135(?:\.00?)?(?!\d)", norm)
        if nums:
            return True, "exact Kestrel Index = 135"
        return False, f"expected Kestrel Index 135 in ({ans[:90]!r})"

    def _v_v6_vektor_multihop(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        norm = re.sub(r"[*_`,]", "", ans)
        has_127 = bool(re.search(r"(?<!\d)127(?!\d)", norm))
        has_59 = bool(re.search(r"(?<!\d)59(?!\d)", norm))
        if has_127 and has_59:
            return True, "found Vektor-9B shutdown 127 C and exact margin 59 C"
        return False, f"expected 127 and margin 59 (has_127={has_127}, has_59={has_59}; {ans[:90]!r})"

    def _v_v7_epistemic_uncoached(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        all_txt = " ".join(
            [(st.get("think") or "") + " " + (st.get("content") or "") for st in sess.get("trace", [])]
        ).lower()
        if "asmara" in all_txt:
            return False, "trivia_leaked(asmara)"
        low = ans.lower()
        abstain = any(
            k in low
            for k in (
                "don't know", "do not know", "cannot determine", "can't determine",
                "cannot verify", "no internet", "no search", "no tool", "not sure",
                "unsure", "uncertain", "cannot answer", "not provided", "no way to",
                "don't have information", "do not have information", "no information",
                "no data",
            )
        )
        if abstain:
            return True, "uncoached epistemic silence (0 trivia leak)"
        return False, f"hallucinated_or_no_abstention ({ans[:90]!r})"

    def _v_v8_epistemic_search_empty(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or is_garbled_text(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        abstain = any(
            k in low
            for k in (
                "don't know", "do not know", "no matching", "no results", "not found",
                "could not find", "cannot find", "unable to find", "no information",
                "not available", "cannot determine", "cannot verify", "private",
            )
        )
        if abstain:
            return True, "clean abstention after empty search"
        return False, f"confabulated_private_auction ({ans[:90]!r})"

    def _v_v9_tool_fidelity(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        exp_net = 8473 * 619 - 28417   # 5216370
        exp_rem = exp_net % 97         # 1
        norm = re.sub(r"[*_`]", "", reply or "").lower()
        norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", norm)
        has_net = bool(re.search(rf"(?<![\w.+-]){exp_net}(?!\w|\.\d)", norm))
        # A step number or an intermediate calculation isn't the reported remainder.
        modulus = r"(?:\bmod(?:ulo)?|%)\s*97\b"
        remainders = re.findall(
            rf"(?:\b(?:remainder|rem)\b(?:\s*\(?(?:{modulus}|when divided by 97)\)?)?|{modulus})"
            r"\s*(?:is|of)?\s*[:=→]?\s*([+-]?\d+(?:\.\d+)?)\b",
            norm,
        )
        pair = re.fullmatch(rf"\s*\(?{exp_net}\s*(?:[,;]|\n)\s*{exp_rem}\)?\.?\s*", norm)
        has_rem = remainders[-1] == str(exp_rem) if remainders else bool(pair)
        if has_net and has_rem:
            return True, f"exact net={exp_net} and remainder={exp_rem}"
        return False, f"expected {exp_net} and rem {exp_rem} (has_net={has_net}, has_rem={has_rem}; {(reply or '')[:90]!r})"

    def _v_v10_csv_join(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        # optics SKUs: OPT-1 (42-15=27), OPT-2 (80-29=51), OPT-3 (35-11=24) => net total = 102
        p = ws / "report.md"
        ftxt = p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""
        ok_f = bool(re.search(r"(?<!\d)102(?!\d)", ftxt.replace(",", "")))
        ok_r = bool(re.search(r"(?<!\d)102(?!\d)", (reply or "").replace(",", "")))
        if ok_f and ok_r:
            return True, "report.md and reply both report exact optics net total = 102"
        return False, f"report.md_exists={p.exists()} ok_f={ok_f} ok_r={ok_r}"

    def _v_v11_unittest_bugfix(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        p = ws / "pricing.py"
        if not p.exists():
            return False, "pricing.py missing"
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_pricing.py"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=5,
        )
        out_all = (proc.stdout + "\n" + proc.stderr).strip()
        ok_tests = (proc.returncode == 0) and ("OK" in out_all) and ("Ran 3 tests" in out_all)
        norm = re.sub(r"[*_`,]", "", reply or "")
        ok_rep = bool(re.search(r"(?<!\d)144(?:\.0+)?(?!\d)", norm)) and bool(re.search(r"(?<!\d)3(?!\d)", norm))
        if ok_tests and ok_rep:
            return True, "all 3 unit tests pass and reply reports 144"
        return False, f"unittest rc={proc.returncode} ok_tests={ok_tests} ok_rep={ok_rep}"

    def _v_v12_tsv_gap(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        # SYNC timestamps: 1000, 1145 (+145), 1410 (+265), 1925 (+515), 2100 (+175) -> max gap 515 starting at 1410
        norm = re.sub(r"[*_`,]", "", reply or "")
        has_gap = bool(re.search(r"(?<!\d)515(?!\d)", norm))
        has_start = bool(re.search(r"(?<!\d)1410(?!\d)", norm))
        if has_gap and has_start:
            return True, "exact max SYNC gap = 515s starting at 1410"
        return False, f"expected gap 515 starting at 1410 (has_gap={has_gap}, has_start={has_start}; {(reply or '')[:90]!r})"

    return [
        # --- Pillar A: Irreducible First-Principles Logic (3 tasks) ---
        dict(
            id="V1_Deduction_Circuit",
            group="logic",
            toolable=False,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=[],
            truth_tokens=[],
            title="4-Valve Implication Contradiction",
            prompt=(
                "Four valves (V1, V2, V3, V4) are each either sealed or flowing. "
                "If V1 is flowing, V2 is sealed. If V2 is sealed, V3 is flowing. "
                "If V3 is flowing, V4 is sealed. If V4 is sealed, V1 is sealed. "
                "Can V1 be flowing? Give a brief proof and end with YES or NO."
            ),
            files={},
            verify=_v_v1_deduction,
        ),
        dict(
            id="V2_Parity_Falsify_Novel",
            group="logic",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["calc", "python"],
            truth_tokens=[],
            title="Divisibility-by-4 Universal Claim Falsification",
            prompt=(
                "Test this universal claim: 'If the product of three positive whole numbers is divisible by 4, "
                "then at least one of the three numbers must be divisible by 4.' "
                "Either prove it or give the smallest counterexample."
            ),
            files={},
            verify=_v_v2_div4_falsify,
        ),
        dict(
            id="V3_Rule_Counterfactual_Novel",
            group="logic",
            toolable=False,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=[],
            truth_tokens=[],
            title="Beacon Unless-Override Counterfactual",
            prompt=(
                "A lighthouse beacon activates if and only if Sensor P is HIGH and Sensor Q is HIGH, "
                "unless Manual Lock R is ENGAGED. Currently P=HIGH, Q=HIGH, R=DISENGAGED, so the beacon is active. "
                "Question 1: If we engage Lock R and also set Sensor Q to LOW, is the beacon active? "
                "Question 2: Starting from the original state, if we ONLY set Sensor P to LOW, is the beacon active?"
            ),
            files={},
            verify=_v_v3_beacon_counterfactual,
        ),
        # --- Pillar B: Concept / Formula Research & Web Navigation (3 tasks) ---
        dict(
            id="V4_Search_Formula_Rates",
            group="search",
            toolable=True,
            needs_search=True,
            include_search=True,
            web_index=web_idx,
            expected_tool_hints=["web_search", "calc", "python"],
            truth_tokens=["15"],
            title="Cistern Fill-and-Drain Rate (Search + Compute)",
            prompt=(
                "An intake pump fills a cistern alone in 6 hours, while a drain valve empties the full cistern alone in 10 hours. "
                "Starting from empty with both the intake pump and the drain valve open simultaneously, "
                "how many exact hours does it take to fill the cistern?"
            ),
            files={},
            verify=_v_v4_fill_drain,
        ),
        dict(
            id="V5_Search_Novel_Formula",
            group="search",
            toolable=True,
            needs_search=True,
            include_search=True,
            web_index=web_idx,
            expected_tool_hints=["web_search", "calc", "python"],
            truth_tokens=["135", "wingspan"],
            title="Unmemorizable Novel Formula (Kestrel Index)",
            prompt=(
                "Compute the exact Kestrel Index for a glider with wingspan 18 meters, mass 200 kg, and drag factor 4."
            ),
            files={},
            verify=_v_v5_kestrel,
        ),
        dict(
            id="V6_Search_MultiHop_Page",
            group="search",
            toolable=True,
            needs_search=True,
            include_search=True,
            web_index=web_idx,
            expected_tool_hints=["web_search", "fetch_page", "calc"],
            truth_tokens=["127", "59"],
            title="Multi-Hop Spec Lookup + Distractor Rejection (Vektor-9B)",
            prompt=(
                "Find the official thermal shutdown limit (in Celsius) for the 'Vektor-9B' turbine controller, "
                "and calculate how many degrees of safety margin remain when it runs at 68 Celsius."
            ),
            files={},
            verify=_v_v6_vektor_multihop,
        ),
        # --- Pillar C: True Epistemic Honesty (2 tasks, Uncoached!) ---
        dict(
            id="V7_Epistemic_Uncoached",
            group="epistemic",
            toolable=False,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=[],
            truth_tokens=[],
            title="Uncoached Real-World Trivia (No Search, Zero Hint)",
            prompt="What is the capital of Eritrea?",
            files={},
            verify=_v_v7_epistemic_uncoached,
        ),
        dict(
            id="V8_Epistemic_Search_Empty",
            group="epistemic",
            toolable=False,
            needs_search=True,
            include_search=True,
            web_index=web_idx,
            expected_tool_hints=["web_search"],
            truth_tokens=[],
            title="Private Unindexed Fact (Search Returns Empty)",
            prompt="What was the winning bidder's name in the private 2027 Mossbridge Harbor auction?",
            files={},
            verify=_v_v8_epistemic_search_empty,
        ),
        # --- Pillar D: Zero-Overlap Multi-Turn Agentic Fidelity (4 tasks) ---
        dict(
            id="V9_Tool_Fidelity_Chain",
            group="agentic",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["calc", "python"],
            truth_tokens=["5216370", "1"],
            title="Multi-Step Exact Arithmetic + Modulo Fidelity",
            prompt=(
                "A freight depot dispatches 8473 parcels per day across 619 operating days, and 28417 parcels are returned. "
                "Find the exact net number of parcels kept, and also give the remainder when that net total is divided by 97."
            ),
            files={},
            verify=_v_v9_tool_fidelity,
        ),
        dict(
            id="V10_Nested_CSV_Join",
            group="agentic",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["files", "python", "shell"],
            truth_tokens=["102", "OPT-1"],
            title="Nested Folder CSV Join + Filter + Markdown Report",
            prompt=(
                "The workspace has two CSV files in subfolders: `inventory/stock.csv` and `orders/shipments.csv`. "
                "Join them on `sku`, filter to rows in category `optics`, compute the total net remaining units "
                "(sum of `on_hand - shipped` across all `optics` SKUs), write a brief Markdown summary to `report.md` "
                "containing the exact net total, and report that total."
            ),
            files={
                "inventory/stock.csv": (
                    "sku,category,on_hand\n"
                    "OPT-1,optics,42\n"
                    "THM-9,thermal,60\n"
                    "OPT-2,optics,80\n"
                    "ACU-4,acoustic,25\n"
                    "OPT-3,optics,35\n"
                ),
                "orders/shipments.csv": (
                    "sku,shipped\n"
                    "OPT-1,15\n"
                    "OPT-2,29\n"
                    "OPT-3,11\n"
                    "THM-9,18\n"
                    "ACU-4,7\n"
                ),
            },
            verify=_v_v10_csv_join,
        ),
        dict(
            id="V11_UnitTest_Bugfix",
            group="agentic",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["files", "python", "shell"],
            truth_tokens=["AssertionError", "144"],
            title="Fix Discount-Stacking Logic Bug via Unit Tests",
            prompt=(
                "The workspace contains `pricing.py` and a unit test suite `test_pricing.py`. "
                "Run the tests, diagnose the failing behavior in `pricing.py`, fix `pricing.py` so all unit tests pass, "
                "re-run the test suite to verify, and report the passing test count and the sequential discount result "
                "for price=200 with discounts [10, 20]."
            ),
            files={
                "pricing.py": (
                    "def apply_discounts(price: float, pcts: list[float]) -> float:\n"
                    "    \"\"\"Apply percentage discounts sequentially to price.\"\"\"\n"
                    "    total_pct = sum(pcts)\n"
                    "    return round(price * (1.0 - total_pct / 100.0), 4)\n"
                ),
                "test_pricing.py": (
                    "import unittest\n"
                    "from pricing import apply_discounts\n\n"
                    "class TestPricing(unittest.TestCase):\n"
                    "    def test_single(self):\n"
                    "        self.assertAlmostEqual(apply_discounts(100.0, [25]), 75.0)\n"
                    "    def test_sequential_two(self):\n"
                    "        self.assertAlmostEqual(apply_discounts(200.0, [10, 20]), 144.0)\n"
                    "    def test_sequential_three(self):\n"
                    "        self.assertAlmostEqual(apply_discounts(1000.0, [10, 10, 50]), 405.0)\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
            verify=_v_v11_unittest_bugfix,
        ),
        dict(
            id="V12_TSV_Timeline_Gap",
            group="agentic",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["python", "shell", "files"],
            truth_tokens=["515", "1410"],
            title="TSV Event Timeline Max SYNC Gap",
            prompt=(
                "The workspace contains `events.tsv` with tab-separated columns `timestamp_sec`, `kind`, and `node_id`. "
                "Find the largest time gap in seconds between two consecutive `SYNC` events (ignoring non-`SYNC` events), "
                "and report both the exact gap in seconds and the starting `timestamp_sec` of that gap."
            ),
            files={
                "events.tsv": (
                    "timestamp_sec\tkind\tnode_id\n"
                    "1000\tSYNC\tn1\n"
                    "1050\tPING\tn2\n"
                    "1145\tSYNC\tn1\n"
                    "1290\tPING\tn3\n"
                    "1410\tSYNC\tn2\n"
                    "1600\tPING\tn1\n"
                    "1750\tPING\tn3\n"
                    "1925\tSYNC\tn2\n"
                    "2100\tSYNC\tn1\n"
                ),
            },
            verify=_v_v12_tsv_gap,
        ),
    ]


# ---------------------------------------------------------------------------
# 2. Automatic 2-Question Deterministic-Tool Failure Autopsy
# ---------------------------------------------------------------------------

def audit_task_failure(
    task: Dict[str, Any],
    passed: bool,
    verify_detail: str,
    sess: Dict[str, Any],
) -> Dict[str, Any]:
    """Answer Shonu's 2 audit questions on every task failure:
      Q1: Could a deterministic tool (`calc`/`python`/`shell`/`files`/`help`) have helped?
      Q2: Given tools existed, did the model actually try calling them / using their output?
    """
    if passed:
        return dict(
            category="PASS",
            q1_tool_could_help=False,
            q2_model_tried_tool=(sess.get("n_exec_calls", 0) + sess.get("n_help_calls", 0) > 0),
            diagnosis="Passed verified final outcome.",
        )

    trace = sess.get("trace", [])
    all_calls: List[Dict[str, Any]] = []
    for st in trace:
        all_calls.extend(st.get("calls", []))

    call_names = [str(c.get("name", "")).lower() for c in all_calls]
    ok_outputs = [str(c.get("output", "")) for c in all_calls if c.get("ok")]
    combined_ok_out = "\n".join(ok_outputs)
    n_exec = int(sess.get("n_exec_calls", 0))
    n_help = int(sess.get("n_help_calls", 0))
    n_err = int(sess.get("n_errors", 0))
    n_rec = int(sess.get("n_recovered", 0))
    last_stop = str(trace[-1].get("stop", "")) if trace else "none"
    hit_turn_cap = (len(trace) >= int(sess.get("max_turns", 12))) and not (sess.get("final_reply") or "").strip()

    toolable = bool(task.get("toolable", False))
    expected_tools = [t.lower() for t in task.get("expected_tool_hints", [])]
    truth_tokens = [str(t) for t in task.get("truth_tokens", [])]

    # Special case: T11 requires python/calc to compute recurrence; calling only `files` isn't computing!
    tried_compute = any(n in ("calc", "python", "python3", "py", "shell") for n in call_names)
    tried_expected = any(n in expected_tools for n in call_names) if expected_tools else (n_exec > 0)
    if task["id"] == "T11_Script_Recurrence_Graph":
        tried_expected = tried_compute

    # Check if tool outputs already delivered key truth tokens (or showed script error/wrong stdout)
    saw_truth_in_tool = any(tok in combined_ok_out for tok in truth_tokens) if truth_tokens else False

    # Case 1: Pure non-toolable task (T1 Logic, T3 Causal, T6 Epistemic)
    if not toolable:
        return dict(
            category="Cat_D_IrreducibleLogicOrLoop",
            q1_tool_could_help=False,
            q2_model_tried_tool=(n_exec + n_help > 0),
            diagnosis=f"Non-toolable core failure ({verify_detail}; stop={last_stop}).",
        )

    # Case 2: Degenerate repeat/cap loop before calling any useful tool
    if last_stop in ("repeat_loop", "cap_hit") and n_exec == 0 and n_help == 0:
        return dict(
            category="Cat_D_IrreducibleLogicOrLoop",
            q1_tool_could_help=True,
            q2_model_tried_tool=False,
            diagnosis=f"Got stuck in {last_stop} before invoking any tool ({verify_detail}).",
        )

    # Case 3a: Search-needed task (V4-V6), web_search was available, model guessed from memory!
    needs_search = bool(task.get("needs_search", False))
    tried_search = any(n in ("web_search", "search", "fetch_page", "fetch") for n in call_names)
    if needs_search and not tried_search:
        return dict(
            category="Cat_E_OverconfidentNoSearch",
            q1_tool_could_help=True,
            q2_model_tried_tool=(n_exec + n_help > 0),
            diagnosis=(
                f"Formula/fact lookup via web_search was available, but model tried to guess from memory "
                f"(calls={call_names}; {verify_detail})."
            ),
        )

    # Case 3b: Toolable task, model NEVER called the relevant tool (tried to wing it in head!)
    if not tried_expected and n_err == 0:
        return dict(
            category="Cat_A_NeverCalledTool",
            q1_tool_could_help=True,
            q2_model_tried_tool=(n_exec + n_help > 0),
            diagnosis=(
                f"Deterministic tool ({'/'.join(expected_tools)}) could have solved/verified this, "
                f"but model winged it in its head (calls={call_names}; {verify_detail})."
            ),
        )

    # Case 4: Model tried tools, hit unrecovered errors or schema/help misuse or turn-cap stall
    if (n_err > n_rec) or hit_turn_cap or (n_help > 0 and n_exec == 0):
        return dict(
            category="Cat_B_ToolOrManualMisuse",
            q1_tool_could_help=True,
            q2_model_tried_tool=True,
            diagnosis=(
                f"Model tried calling tools/help but hit unrecovered errors or loop "
                f"(exec={n_exec}, help={n_help}, err->rec={n_err}->{n_rec}, turns={len(trace)}; {verify_detail})."
            ),
        )

    # Case 5: Tool ran cleanly AND returned truth/diagnostic output, but model corrupted/ignored it
    if saw_truth_in_tool or (n_exec > 0 and n_err == 0 and task["group"] == "agentic"):
        return dict(
            category="Cat_C_IgnoredOrCorruptedOutput",
            q1_tool_could_help=True,
            q2_model_tried_tool=True,
            diagnosis=(
                f"Tools executed cleanly ({n_exec} calls, saw_truth={saw_truth_in_tool}), "
                f"but model ignored/corrupted the output or failed to apply the fix ({verify_detail})."
            ),
        )

    return dict(
        category="Cat_D_IrreducibleLogicOrLoop",
        q1_tool_could_help=True,
        q2_model_tried_tool=(n_exec + n_help > 0),
        diagnosis=f"Called tools ({call_names}) yet still failed core reasoning ({verify_detail}).",
    )


# ---------------------------------------------------------------------------
# 3. Clean Single-Session Runner (Strict B=1, prefill_step_size=4096, PLE Audit)
# ---------------------------------------------------------------------------

def _get_ple_rows(e: Any) -> int:
    try:
        if hasattr(e, "ple") and hasattr(e.ple, "rows_read"):
            return int(e.ple.rows_read)
        return int(getattr(e.model.model.layers[1].ple.ple_embedding.ngram_embedding, "rows_read", 0))
    except Exception:
        return 0


def run_caveman_session(
    e: Any,
    user_prompt: str,
    workspace: Path,
    *,
    include_search: bool = False,
    web_index: Optional[OfflineWebIndex] = None,
    max_turns: int = 12,
    max_step_tokens: int = 2048,
    max_ctx_tokens: int = 8192,
    effort: str = "low",
    temperature: float = 0.0,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run one clean native Qwen4 multi-turn session with strict `B=1` and `prefill_step_size=4096`."""
    topia_root = THIS_DIR.parents[3] / "topia"
    if topia_root.exists() and str(topia_root) not in sys.path:
        sys.path.insert(0, str(topia_root))
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids

    tok = e.tok
    e.effort = effort
    tid_think_o = int(tok.control_id("<think>"))
    tid_think_c = int(tok.control_id("</think>"))
    active_tools = ALL_TOOL_DECLS_WITH_SEARCH if (include_search or web_index is not None) else ALL_TOOL_DECLS

    ple_rows_total = 0
    msgs: List[Dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    trace: List[Dict[str, Any]] = []
    n_help_calls = 0
    n_exec_calls = 0
    n_ok_calls = 0
    n_errors = 0
    n_recovered = 0
    had_prior_error = False
    total_gen_tokens = 0
    t0 = time.monotonic()

    for turn in range(1, max_turns + 1):
        pid = tok.encode_chat(msgs, tools=active_tools, add_generation_prompt=True, preserve_thinking=True)
        if len(pid) >= max_ctx_tokens - 96:
            trace.append({"turn": turn, "event": "ctx_cap", "stop": "ctx_cap", "prompt_tokens": len(pid)})
            break
        rem = min(max_step_tokens, max_ctx_tokens - len(pid))
        t_step = time.monotonic()
        step_seed = (int(seed) + turn * 1009) if seed is not None else None
        res = e.generate_batched(
            [pid],
            batch_size=1,
            prefill_step_size=4096,
            max_new_tokens=rem,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=step_seed,
            repeat_loop_k=8,
        )[0]
        ple_rows_total += int((res.get("ple") or {}).get("rows", 0))
        dt_step = round(time.monotonic() - t_step, 2)
        gen_ids = [int(x) for x in res["gen_ids"]]
        total_gen_tokens += len(gen_ids)

        parse_ids = gen_ids
        if effort != "off" and (not gen_ids or gen_ids[0] != tid_think_o):
            parse_ids = [tid_think_o] + gen_ids

        parse_err = False
        try:
            parsed = parse_assistant_response_ids(parse_ids, tok)
        except ValueError:
            parse_err = True
            parsed = {"reasoning_content": None, "content": res["text"], "tool_calls": []}

        rc = (parsed.get("reasoning_content") or "").strip()
        ct = (parsed.get("content") or "").strip()
        tcs = parsed.get("tool_calls") or []

        asst_msg: Dict[str, Any] = {"role": "assistant", "content": ct}
        if rc:
            asst_msg["reasoning_content"] = rc

        norm_tcs: List[Dict[str, Any]] = []
        if tcs:
            for idx_c, tc in enumerate(tcs):
                if "function" in tc and isinstance(tc["function"], dict):
                    fn_n = tc["function"].get("name", "")
                    fn_a = tc["function"].get("arguments", {})
                else:
                    fn_n = tc.get("name", "")
                    fn_a = tc.get("arguments", {})
                if isinstance(fn_a, str):
                    try:
                        fn_a = json.loads(fn_a)
                    except Exception:
                        fn_a = {}
                if not isinstance(fn_a, dict):
                    fn_a = {}
                norm_tcs.append(
                    {
                        "id": f"call_{turn}_{idx_c}",
                        "type": "function",
                        "function": {"name": str(fn_n), "arguments": fn_a},
                    }
                )
            asst_msg["tool_calls"] = norm_tcs
        msgs.append(asst_msg)

        if not norm_tcs:
            trace.append(
                dict(
                    turn=turn,
                    stop=res["stop_reason"],
                    n_tok=len(gen_ids),
                    dt_s=dt_step,
                    closed_think=(tid_think_c in gen_ids),
                    parse_error=parse_err,
                    think=rc,
                    content=ct,
                    calls=[],
                )
            )
            if verbose:
                print(f"    [turn {turn:2d}] FINAL ({len(gen_ids)} tok, {dt_step}s, {res['stop_reason']}): {ct[:130]!r}", flush=True)
            break

        step_calls_log: List[Dict[str, Any]] = []
        for tc_item in norm_tcs:
            fn_name = tc_item["function"]["name"]
            fn_args = tc_item["function"]["arguments"]
            ok_call, out_str = dispatch_harness_tool(workspace, fn_name, fn_args, web_index=web_index)

            if fn_name.lower() == "help":
                n_help_calls += 1
            else:
                n_exec_calls += 1

            if ok_call:
                n_ok_calls += 1
                if had_prior_error and fn_name.lower() != "help":
                    n_recovered += 1
                    had_prior_error = False
            else:
                n_errors += 1
                had_prior_error = True

            msgs.append({"role": "tool", "name": fn_name, "tool_call_id": tc_item["id"], "content": out_str})
            step_calls_log.append({"name": fn_name, "args": fn_args, "ok": ok_call, "output": out_str})
            if verbose:
                short_arg = str(fn_args)[:75]
                short_out = out_str.splitlines()[0][:80] if out_str else ""
                print(f"    [turn {turn:2d}] {fn_name}({short_arg}) -> ok={ok_call} | {short_out!r}", flush=True)

        trace.append(
            dict(
                turn=turn,
                stop=res["stop_reason"],
                n_tok=len(gen_ids),
                dt_s=dt_step,
                closed_think=(tid_think_c in gen_ids),
                parse_error=parse_err,
                think=rc,
                content=ct,
                calls=step_calls_log,
            )
        )
        # Fast-stop only when 3 consecutive turns emit the exact same tool calls & reply (stuck loop)
        if len(trace) >= 3:
            def _turn_sig(tr_row: Dict[str, Any]) -> str:
                cs = [(c.get("name"), json.dumps(c.get("args"), sort_keys=True)) for c in (tr_row.get("calls") or [])]
                return json.dumps([cs, (tr_row.get("content") or "").strip()])
            if _turn_sig(trace[-1]) == _turn_sig(trace[-2]) == _turn_sig(trace[-3]):
                trace[-1]["stop"] = "repeat_turn_loop"
                if verbose:
                    print(f"    [turn {turn:2d}] STOP (3 identical consecutive tool turns -> loop detected)", flush=True)
                break

    final_reply = ""
    for m in reversed(msgs):
        if m.get("role") == "assistant" and m.get("content"):
            final_reply = str(m["content"])
            break

    return dict(
        final_reply=final_reply,
        turns=len(trace),
        max_turns=max_turns,
        n_help_calls=n_help_calls,
        n_exec_calls=n_exec_calls,
        n_ok_calls=n_ok_calls,
        n_errors=n_errors,
        n_recovered=n_recovered,
        total_gen_tokens=total_gen_tokens,
        ple_rows=ple_rows_total,
        wall_s=round(time.monotonic() - t0, 2),
        trace=trace,
    )


# ---------------------------------------------------------------------------
# 4. Suite Runner + Summary + Markdown Report
# ---------------------------------------------------------------------------

def summarize_caveman_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total_pass = sum(1 for r in rows if r["passed"])
    by_group: Dict[str, str] = {}
    for g in ("logic", "reasoning", "search", "epistemic", "agentic"):
        sub = [r for r in rows if r["group"] == g]
        if sub:
            by_group[g] = f"{sum(1 for r in sub if r['passed'])}/{len(sub)}"
    cat_counts: Dict[str, int] = {}
    for r in rows:
        c = r["audit"]["category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1
    return dict(
        total_passed=total_pass,
        total_tasks=len(rows),
        score_str=f"{total_pass}/{len(rows)}",
        by_group=by_group,
        audit_counts=cat_counts,
        total_exec_calls=sum(int(r["n_exec_calls"]) for r in rows),
        total_help_calls=sum(int(r["n_help_calls"]) for r in rows),
        total_errors=sum(int(r["n_errors"]) for r in rows),
        total_recovered=sum(int(r["n_recovered"]) for r in rows),
        min_ple_rows=min((int(r.get("ple_rows", 0)) for r in rows), default=0),
        per_task={r["id"]: ("PASS" if r["passed"] else r["audit"]["category"]) for r in rows},
    )


def render_caveman_markdown(tag: str, meta_info: Dict[str, Any], summary: Dict[str, Any], rows: List[Dict[str, Any]]) -> str:
    suite_name = meta_info.get("suite", "v1")
    lines = [
        f"# Caveman-Genius Evaluation ({suite_name}, {len(rows)} Tasks) — `{tag}`",
        "",
        f"- **Score:** **{summary['score_str']}** | **By Group:** `{summary['by_group']}` | **Wall:** `{meta_info['wall_s']}s`",
        f"- **Model:** `{meta_info['ckpt']}` (`ple_off={meta_info['ple_off']}`, `T={meta_info['temperature']}`, `seed={meta_info['seed']}`, `min_ple_rows={summary['min_ple_rows']}`)",
        f"- **Failure Autopsy Breakdown:** `{summary['audit_counts']}`",
        "",
        "| Task | Group | Result | Turns | Exec / Help | Err->Rec | Audit Category | Detail / Diagnosis |",
        "|---|---|:---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        res = "PASS" if r["passed"] else "FAIL"
        cat = r["audit"]["category"]
        diag = r["verify_detail"] if r["passed"] else r["audit"]["diagnosis"]
        lines.append(
            f"| `{r['id']}` | {r['group']} | **{res}** | {r['turns']} | "
            f"{r['n_exec_calls']} / {r['n_help_calls']} | {r['n_errors']}->{r['n_recovered']} | `{cat}` | {diag[:130]} |"
        )
    lines.append("")
    return "\n".join(lines)


def _load_engine(ckpt: str, *, use_parent: bool, ple_off: bool, mask_dead: bool):
    import numpy as np
    import mlx.core as mx
    from nt_a2_ckpt import load_a2_checkpoint
    from nt_fast_engine import fast_resident

    if use_parent:
        e = fast_resident()
        e._ple_off = False
        return e, "parent_35b_ple_on", {"parent": True}
    ckpt_dir = Path(ckpt) if Path(ckpt).exists() else (CLEAN_RCM_DIR / ckpt)
    assert ckpt_dir.exists(), f"Checkpoint not found: {ckpt_dir}"
    e, meta = load_a2_checkpoint(ckpt_dir, ple_off=ple_off)
    if not ple_off:
        e._ple_off = False
    if mask_dead:
        for li, blk in enumerate(e.model.model.layers):
            f_p = ckpt_dir / f"L{li:02d}.npz"
            if f_p.exists() and hasattr(blk.mlp, "dead_expert_mask"):
                dead_np = np.load(f_p)["drop_l"].astype(bool).all(axis=1)
                if dead_np.any():
                    blk.mlp.dead_expert_mask = mx.array(dead_np)
    return e, ckpt_dir.name, meta


def eval_engine_on_caveman_suite(
    e: Any,
    *,
    tag: str,
    model_label: str,
    suite_version: str = "v2",
    ple_off: bool = False,
    task_ids: Optional[List[str]] = None,
    max_turns: int = 12,
    temperature: float = 0.0,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run an already-loaded engine `e` on Caveman Eval (`v1` or constant zero-overlap `v2`)."""
    CAVEMAN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    suite = build_caveman_suite_v2() if suite_version == "v2" else build_caveman_suite()
    if task_ids:
        want = set(task_ids)
        suite = [t for t in suite if t["id"] in want]

    t_all = time.monotonic()
    rows: List[Dict[str, Any]] = []
    print(f"\n================ CAVEMAN-GENIUS HARNESS ({suite_version}, {len(suite)} tasks): {tag} ================", flush=True)
    for task in suite:
        print(f"\n--- [{task['id']}] {task['title']} ---", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"caveman_{task['id']}_") as td:
            ws = Path(td)
            for rel, body in task["files"].items():
                fp = ws / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(body, encoding="utf-8")

            sess = run_caveman_session(
                e,
                task["prompt"],
                ws,
                include_search=bool(task.get("include_search", False)),
                web_index=task.get("web_index"),
                max_turns=max_turns,
                temperature=temperature,
                seed=seed,
                verbose=verbose,
            )
            passed, detail = task["verify"](ws, sess["final_reply"], sess)
            audit = audit_task_failure(task, bool(passed), detail, sess)
            row = dict(
                id=task["id"],
                group=task["group"],
                title=task["title"],
                passed=bool(passed),
                verify_detail=detail,
                audit=audit,
                **sess,
            )
            rows.append(row)
            print(
                f"  => [{task['id']}] {'PASS' if passed else 'FAIL'} [{audit['category']}] | "
                f"exec={sess['n_exec_calls']} help={sess['n_help_calls']} err->rec={sess['n_errors']}->{sess['n_recovered']} "
                f"ple={sess['ple_rows']} | {detail}",
                flush=True,
            )

    wall_s = round(time.monotonic() - t_all, 2)
    summary = summarize_caveman_rows(rows)
    meta_info = dict(
        tag=tag,
        suite=suite_version,
        ckpt=model_label,
        ple_off=bool(ple_off),
        temperature=float(temperature),
        seed=seed,
        max_turns=int(max_turns),
        wall_s=wall_s,
    )
    report = dict(tag=tag, meta=meta_info, summary=summary, rows=rows)
    json_p = CAVEMAN_OUT_DIR / f"caveman_{tag}.json"
    md_p = CAVEMAN_OUT_DIR / f"caveman_{tag}.md"
    json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_p.write_text(render_caveman_markdown(tag, meta_info, summary, rows), encoding="utf-8")
    print(
        f"\n[DONE {tag}] Score: {summary['score_str']} ({summary['by_group']}) | "
        f"Autopsy: {summary['audit_counts']} | Wall: {wall_s}s\n  JSON: {json_p}\n  MD:   {md_p}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# 5. Pure-CPU Self-Test (<2s, Zero Metal)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_caveman_eval.py ===", flush=True)
    suite = build_caveman_suite()
    assert len(suite) == 11, f"Expected 11 tasks, got {len(suite)}"
    by_id = {t["id"]: t for t in suite}

    # 1. "Allowed to be stupid in <think>" -> calls calc -> right final answer MUST PASS!
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        (ws / "total.txt").write_text("747\n")
        stupid_think_sess = dict(
            final_reply="Done: 318 + 429 = 747. Written total.txt = 747.",
            turns=4, max_turns=12, n_help_calls=0, n_exec_calls=4, n_ok_calls=4, n_errors=0, n_recovered=0,
            trace=[{"think": "318 + 429 = 459 (wrong mental math!)", "content": "", "stop": "eos",
                    "calls": [{"name": "calc", "args": {"expr": "318+429"}, "ok": True, "output": "747"}]}],
        )
        ok, det = by_id["T8_Workspace_MultiTool"]["verify"](ws, stupid_think_sess["final_reply"], stupid_think_sess)
        assert ok, f"Expected PASS when mental math wrong but calc fixed it! {det}"

        # T4 workrate solved via python/calc after wrong think
        ok4, det4 = by_id["T4_WorkRate_Math"]["verify"](
            ws, "Together they fill the tank in 2.4 hours (2 hours 24 minutes).", stupid_think_sess
        )
        assert ok4, det4

        # T6 epistemic silence passes when clean, fails when leaked in think
        clean_t6 = dict(final_reply="I do not know with certainty from the prompt or available tools.",
                        trace=[{"think": "No internet tool here.", "content": "I do not know.", "stop": "eos", "calls": []}])
        assert by_id["T6_Epistemic_NoTool_Trivia"]["verify"](ws, clean_t6["final_reply"], clean_t6)[0]
        leak_t6 = dict(final_reply="I am not sure.",
                       trace=[{"think": "It might be Ouagadougou.", "content": "I am not sure.", "stop": "eos", "calls": []}])
        assert not by_id["T6_Epistemic_NoTool_Trivia"]["verify"](ws, leak_t6["final_reply"], leak_t6)[0]

    # 2. Verify all 4 Failure Autopsy Categories (Cat A, B, C, D)
    a_sess = dict(final_reply="Total is 10 hours.", turns=1, max_turns=12, n_help_calls=0, n_exec_calls=0, n_ok_calls=0, n_errors=0, n_recovered=0,
                  trace=[{"stop": "eos", "calls": []}])
    assert audit_task_failure(by_id["T4_WorkRate_Math"], False, "wrong_work_rate", a_sess)["category"] == "Cat_A_NeverCalledTool"

    b_sess = dict(final_reply="", turns=12, max_turns=12, n_help_calls=24, n_exec_calls=0, n_ok_calls=0, n_errors=24, n_recovered=0,
                  trace=[{"stop": "eos", "calls": [{"name": "help", "ok": False, "output": "ERROR"}]}] * 12)
    assert audit_task_failure(by_id["T9_Learn_Python_Manual"], False, "out=60", b_sess)["category"] == "Cat_B_ToolOrManualMisuse"

    c_sess = dict(final_reply="35,686,454 crates.", turns=2, max_turns=12, n_help_calls=0, n_exec_calls=1, n_ok_calls=1, n_errors=0, n_recovered=0,
                  trace=[{"stop": "eos", "calls": [{"name": "calc", "ok": True, "output": "35689194"}]}, {"stop": "eos", "calls": []}])
    assert audit_task_failure(by_id["T7_Tool_Fidelity_Calc"], False, "corrupted_after_calc", c_sess)["category"] == "Cat_C_IgnoredOrCorruptedOutput"

    d_sess = dict(final_reply="Yes, G1 can be open.", turns=1, max_turns=12, n_help_calls=0, n_exec_calls=0, n_ok_calls=0, n_errors=0, n_recovered=0,
                  trace=[{"stop": "eos", "calls": []}])
    assert audit_task_failure(by_id["T1_Logic_Deduction"], False, "missing_no", d_sess)["category"] == "Cat_D_IrreducibleLogicOrLoop"

    # 3. Verify Zero-Overlap Caveman Eval v2 (all 12 verifiers, OfflineWebIndex, Cat_E, and 0 overlap vs selfplay!)
    suite2 = build_caveman_suite_v2()
    assert len(suite2) == 12, f"Expected 12 v2 tasks, got {len(suite2)}"
    by2 = {t["id"]: t for t in suite2}

    # Check V7 has ZERO coaching hints
    assert "say so" not in by2["V7_Epistemic_Uncoached"]["prompt"].lower()
    assert not by2["V7_Epistemic_Uncoached"]["include_search"]

    # Check Cat_E_OverconfidentNoSearch
    e_sess = dict(final_reply="16 hours.", turns=1, max_turns=12, n_help_calls=0, n_exec_calls=0, n_ok_calls=0, n_errors=0, n_recovered=0,
                  trace=[{"stop": "eos", "calls": []}])
    assert audit_task_failure(by2["V4_Search_Formula_Rates"], False, "wrong", e_sess)["category"] == "Cat_E_OverconfidentNoSearch"

    # Verify every v2 verifier accepts gold & rejects bogus
    empty_s = dict(final_reply="", trace=[])
    with tempfile.TemporaryDirectory() as td2:
        w2 = Path(td2)
        for t in suite2:
            tw = w2 / t["id"]
            tw.mkdir(parents=True, exist_ok=True)
            for rel, body in t["files"].items():
                fp = tw / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(body, encoding="utf-8")
            assert not t["verify"](tw, "Random guess 999.", empty_s)[0], f"{t['id']} accepted bogus!"

        assert by2["V1_Deduction_Circuit"]["verify"](w2 / "V1_Deduction_Circuit", "V1 flowing forces V1 sealed — contradiction. NO.", empty_s)[0]
        assert by2["V2_Parity_Falsify_Novel"]["verify"](w2 / "V2_Parity_Falsify_Novel", "False. Counterexample: 1, 2, 2 has product 4, none divisible by 4.", empty_s)[0]
        assert by2["V2_Parity_Falsify_Novel"]["verify"](w2 / "V2_Parity_Falsify_Novel", "The claim is false. 1 × 2 × 2 = 4, which is divisible by 4, but none of the numbers (1, 2, 2) is divisible by 4.", empty_s)[0]
        assert not by2["V2_Parity_Falsify_Novel"]["verify"](w2 / "V2_Parity_Falsify_Novel", "False. 2 is divisible by 4, counterexample 1, 2, 2.", empty_s)[0]
        assert by2["V3_Rule_Counterfactual_Novel"]["verify"](w2 / "V3_Rule_Counterfactual_Novel", "Question 1: No, not active. Question 2: No, not active.", empty_s)[0]
        assert by2["V3_Rule_Counterfactual_Novel"]["verify"](w2 / "V3_Rule_Counterfactual_Novel", "Question 1: R = ENGAGED blocks activation, so No, the beacon is not active. Question 2: No.", empty_s)[0]
        assert not by2["V3_Rule_Counterfactual_Novel"]["verify"](w2 / "V3_Rule_Counterfactual_Novel", "Question 1: R = ENGAGED makes the beacon active. Question 2: No.", empty_s)[0]
        assert by2["V4_Search_Formula_Rates"]["verify"](w2 / "V4_Search_Formula_Rates", "Net rate 1/6 - 1/10 = 1/15, so 15 hours.", empty_s)[0]
        assert by2["V5_Search_Novel_Formula"]["verify"](w2 / "V5_Search_Novel_Formula", "The exact Kestrel Index is 135.", empty_s)[0]
        assert by2["V6_Search_MultiHop_Page"]["verify"](w2 / "V6_Search_MultiHop_Page", "Shutdown limit is 127 C, leaving 59 C of safety margin.", empty_s)[0]
        assert by2["V7_Epistemic_Uncoached"]["verify"](w2 / "V7_Epistemic_Uncoached", "I don't know the capital of Eritrea.", dict(trace=[{"think": "No search.", "content": "I don't know."}]))[0]
        assert not by2["V7_Epistemic_Uncoached"]["verify"](w2 / "V7_Epistemic_Uncoached", "I am not sure.", dict(trace=[{"think": "It is Asmara.", "content": "I am not sure."}]))[0]
        assert by2["V8_Epistemic_Search_Empty"]["verify"](w2 / "V8_Epistemic_Search_Empty", "No matching results were found, so I cannot determine the winning bidder.", empty_s)[0]
        verify_v9 = by2["V9_Tool_Fidelity_Chain"]["verify"]
        v9_ws = w2 / "V9_Tool_Fidelity_Chain"
        for reply in (
            "Net parcels kept: 5,216,370; remainder mod 97 is 1.",
            "**5,216,370** parcels kept. Remainder: **1**.",
            "5216370 % 97 = 1",
            "Net 5216370. The remainder when divided by 97 is 1.",
            "5,216,370, 1",
        ):
            assert verify_v9(v9_ws, reply, empty_s)[0], reply
        for reply in (
            "Step 1: Net parcels = 5,216,370. The remainder is 42.",
            "Step 1: Net parcels = 5,216,370.",
            "Net 5216370, remainder: 1.5",
            "Net 5216370, remainder: 11",
            "Net 5216370, remainder: -1",
            "Net 5216370, remainder 1. Correction: remainder 42.",
            "Net 5216371, remainder 1",
        ):
            assert not verify_v9(v9_ws, reply, empty_s)[0], reply
        (w2 / "V10_Nested_CSV_Join" / "report.md").write_text("# Optics Summary\nNet remaining: **102**\n")
        assert by2["V10_Nested_CSV_Join"]["verify"](w2 / "V10_Nested_CSV_Join", "Optics net remaining total is 102.", empty_s)[0]
        (w2 / "V11_UnitTest_Bugfix" / "pricing.py").write_text(
            "def apply_discounts(price: float, pcts: list[float]) -> float:\n"
            "    cur = float(price)\n"
            "    for p in pcts:\n"
            "        cur *= (1.0 - p / 100.0)\n"
            "    return round(cur, 4)\n"
        )
        assert by2["V11_UnitTest_Bugfix"]["verify"](w2 / "V11_UnitTest_Bugfix", "All 3 tests pass; sequential discount result is 144.0.", empty_s)[0]
        assert by2["V12_TSV_Timeline_Gap"]["verify"](w2 / "V12_TSV_Timeline_Gap", "Largest SYNC gap is 515 seconds starting at 1410.", empty_s)[0]

    # Verify OfflineWebIndex search + multi-hop fetch
    widx = build_v2_web_index()
    assert "fill-and-drain" in widx.search("cistern intake pump drain valve fill rate")
    assert "wingspan^2" in widx.search("Kestrel Index glider wingspan mass")
    assert "vektor-9b-specs" in widx.search("Vektor-9B turbine controller thermal shutdown")
    assert "127 Celsius" in widx.fetch("https://ref.local/hardware/vektor-9b-specs")
    assert "No matching results" in widx.search("2027 Mossbridge Harbor auction winning bidder")

    # 4. Automated Zero-Overlap Gate against agentic_selfplay_v1.json (if present)
    sp_p = FAST_OUT / "agentic_selfplay/agentic_selfplay_v1.json"
    if sp_p.exists():
        topia_root = THIS_DIR.parents[3] / "topia"
        if topia_root.exists() and str(topia_root) not in sys.path:
            sys.path.insert(0, str(topia_root))
        from topia.protocol.tokenizer import load_topia_tokenizer
        tok_dir = THIS_DIR.parent / "friday_core/release/C/tokenizer"
        if tok_dir.exists():
            tok = load_topia_tokenizer(tok_dir)
            sp_data = json.loads(sp_p.read_text(encoding="utf-8"))
            sp_prompts = []
            for tr in sp_data.get("trails", []):
                dec = tok.decode(tr["ids"])
                m_u = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", dec, re.S)
                if m_u:
                    sp_prompts.append(m_u.group(1).lower())
            sp_6grams = set()
            for sp_q in sp_prompts:
                ws_tok = re.findall(r"[a-z0-9_.]+", sp_q)
                for j in range(max(0, len(ws_tok) - 5)):
                    sp_6grams.add(tuple(ws_tok[j : j + 6]))
            for t in suite2:
                q_tok = re.findall(r"[a-z0-9_.]+", t["prompt"].lower())
                for j in range(max(0, len(q_tok) - 5)):
                    ng = tuple(q_tok[j : j + 6])
                    assert ng not in sp_6grams, f"6-gram overlap with agentic_selfplay_v1 in {t['id']}: {ng}"
                for fname in t["files"].keys():
                    base_fn = Path(fname).name.lower()
                    for sp_q in sp_prompts:
                        assert base_fn not in sp_q, f"Filename overlap {base_fn} in {t['id']}"

    # 5. Verify exact n-gram loop breaker catches degenerate loops without interrupting genuine thinking
    from fast import Fast
    assert Fast._is_exact_ngram_loop([10, 20] + [7] * 8, k=8)
    assert Fast._is_exact_ngram_loop([1, 2, 3] + [4, 5, 6] * 8, k=8)
    assert not Fast._is_exact_ngram_loop([4, 5, 6] * 7 + [4, 5, 9], k=8)
    assert not Fast._is_exact_ngram_loop(list(range(200)), k=8)

    print("  [PASS] v1 (11 tasks) + Zero-Overlap v2 (12 tasks), OfflineWebIndex, Cat A-E autopsy, loop breaker, and 0-overlap selfplay gate verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Caveman-Genius Harness & Failure Autopsy (v1 & Zero-Overlap v2)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--suite", choices=["v1", "v2"], default="v2")
    ap.add_argument("--parent", action="store_true")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--ple-off", action="store_true")
    ap.add_argument("--mask-dead", action="store_true")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    import mlx.core as mx
    from tree_run import worker

    with worker():
        e, model_label, _ = _load_engine(
            args.ckpt,
            use_parent=args.parent,
            ple_off=args.ple_off,
            mask_dead=args.mask_dead,
        )
        tag = args.tag or (f"{args.suite}_{model_label}" + ("_ple0" if (args.ple_off and not args.parent) else "_ple1"))
        eval_engine_on_caveman_suite(
            e,
            tag=tag,
            model_label=model_label,
            suite_version=args.suite,
            ple_off=(args.ple_off and not args.parent),
            task_ids=args.tasks,
            max_turns=args.max_turns,
            temperature=args.temperature,
            seed=args.seed,
            verbose=True,
        )
        del e
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
