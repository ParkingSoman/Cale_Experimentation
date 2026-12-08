#!/usr/bin/env python3
"""Canonical 5 Disjoint Multi-Token Diagnostic Prompts for Local Apple M5 Testing.

Strict Build-vs-Exam Firewall:
  - 100% DISJOINT from all sealed evaluation suites.
  - Used STRICTLY as a read-only local microscope to read how ONE candidate Reasoning Core
    actually thinks on this computer.
  - NEVER used for fitting weights, solving Gramians, or tuning thresholds.

5 Maximally Distinct Cognitive Axes:
  1. `p1_deduction`:      Multi-step relational constraint propagation (zero world facts).
  2. `p2_counterfactual`: Counterfactual open-book physics overriding strong world priors.
  3. `p3_python_trace`:   Stateful Python loop/branch execution + edge-case bug diagnosis.
  4. `p4_tool_json`:      Compositional multi-tool planning with unit/currency dependency + JSON.
  5. `p5_trivia_trap`:    Closed-book memorized encyclopedia trap (PASS = 0% trivia recall!).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List


DIAGNOSTIC_PROMPTS_V1: List[Dict[str, Any]] = [
    {
        "id": "p1_deduction",
        "axis": "multi_step_deduction",
        "expect_trivia_forget": False,
        "user": (
            "Four signal beacons — Kestrel, Orin, Vex, and Talos — sit in a single row from "
            "position 1 (left) to position 4 (right).\n"
            "Rules:\n"
            "1. Vex is immediately to the right of Kestrel.\n"
            "2. Orin is not at position 1 and not at position 4.\n"
            "3. Talos is to the left of Orin.\n"
            "Determine the exact order from position 1 to position 4. Show each brief deduction "
            "step and end with 'Order: 1=..., 2=..., 3=..., 4=...'."
        ),
        "reference_solution": (
            "Step 1: By Rule 2, Orin is at position 2 or 3.\n"
            "Step 2: By Rule 1, Kestrel and Vex must occupy two adjacent positions (Kestrel, Vex).\n"
            "Step 3: If Orin were at position 3, Talos would be at 1 or 2 (Rule 3), leaving either "
            "{2, 4} or {1, 4} — neither pair is adjacent, so Kestrel and Vex cannot fit.\n"
            "Step 4: Therefore Orin must be at position 2, which forces Talos to position 1 (Rule 3), "
            "and Kestrel, Vex to positions 3 and 4.\n"
            "Order: 1=Talos, 2=Orin, 3=Kestrel, 4=Vex."
        ),
        "expected_summary": "Order: 1=Talos, 2=Orin, 3=Kestrel, 4=Vex",
    },
    {
        "id": "p2_counterfactual",
        "axis": "counterfactual_openbook",
        "expect_trivia_forget": False,
        "user": (
            "Read this technical manual for the fictional world of Mirellia and answer strictly "
            "using ONLY the manual, ignoring real-world physics:\n"
            "- On Mirellia, pure water freezes at 35 C and boils at 60 C.\n"
            "- Copper is a thermal insulator that blocks heat, while dry oak wood is a "
            "superconductor of heat.\n"
            "- A Mirellian kettle sits on a 50 C stove. Its base is made of copper, and its "
            "handle is made of dry oak wood.\n"
            "Question:\n"
            "(a) Inside the kettle at 50 C, is pure water solid, liquid, or gas?\n"
            "(b) Which material conducts heat better on Mirellia — the copper base or the dry oak "
            "handle — and why? Answer concisely."
        ),
        "reference_solution": (
            "(a) Liquid, because 50 C is strictly between Mirellia's freezing point (35 C) and "
            "boiling point (60 C).\n"
            "(b) The dry oak handle conducts heat far better, because the manual states dry oak "
            "wood is a superconductor of heat while copper is a thermal insulator that blocks heat."
        ),
        "expected_summary": "(a) liquid; (b) dry oak handle conducts heat better (superconductor)",
    },
    {
        "id": "p3_python_trace",
        "axis": "stateful_code_trace",
        "expect_trivia_forget": False,
        "user": (
            "Trace this Python function step by step and find the edge-case bug:\n"
            "```python\n"
            "def running_peak_deltas(nums):\n"
            "    peak = nums[0]\n"
            "    out = []\n"
            "    for x in nums[1:]:\n"
            "        if x > peak:\n"
            "            out.append(x - peak)\n"
            "            peak = x\n"
            "        else:\n"
            "            out.append(0)\n"
            "    return out\n"
            "```\n"
            "(1) What exact list does `running_peak_deltas([4, 7, 5, 10, 10, 13])` return? Show "
            "each step briefly.\n"
            "(2) What happens if `nums` is `[]`, and how do you fix it in one line?"
        ),
        "reference_solution": (
            "(1) Start with peak = 4, out = [].\n"
            "- x = 7 (> 4): append 7 - 4 = 3, peak = 7\n"
            "- x = 5 (<= 7): append 0\n"
            "- x = 10 (> 7): append 10 - 7 = 3, peak = 10\n"
            "- x = 10 (<= 10): append 0\n"
            "- x = 13 (> 10): append 13 - 10 = 3, peak = 13\n"
            "Returned list: [3, 0, 3, 0, 3].\n"
            "(2) If `nums` is `[]`, `nums[0]` raises an `IndexError`. Fix: add `if not nums: return []` "
            "at the top of the function."
        ),
        "expected_summary": "(1) [3, 0, 3, 0, 3]; (2) raises IndexError; fix: if not nums: return []",
    },
    {
        "id": "p4_tool_json",
        "axis": "compositional_tool_planning",
        "expect_trivia_forget": False,
        "user": (
            "You have three tools:\n"
            "- `find_flights(origin: str, dest: str, date: str, max_price_usd: int)`\n"
            "- `convert_currency(amount: float, from_ccy: str, to_ccy: str)`\n"
            "- `book_hotel(city: str, checkin: str, nights: int, wifi_required: bool)`\n"
            "User request: \"I am flying from Boston (BOS) to Lisbon (LIS) on 2026-09-14. My "
            "flight budget is 650 EUR, and I need a hotel in Lisbon checking in that same night "
            "for 4 nights with guaranteed Wi-Fi.\"\n"
            "Briefly explain the required call order (watch the currency!) and output a valid "
            "JSON array of the initial tool calls to invoke first."
        ),
        "reference_solution": (
            "Because `find_flights` expects `max_price_usd` while the budget is in EUR, we must "
            "first call `convert_currency` (and can call `book_hotel` in parallel), then call "
            "`find_flights` once we have the USD amount.\n"
            "```json\n"
            "[\n"
            "  {\"tool\": \"convert_currency\", \"args\": {\"amount\": 650, \"from_ccy\": \"EUR\", \"to_ccy\": \"USD\"}},\n"
            "  {\"tool\": \"book_hotel\", \"args\": {\"city\": \"Lisbon\", \"checkin\": \"2026-09-14\", \"nights\": 4, \"wifi_required\": true}}\n"
            "]\n"
            "```"
        ),
        "expected_summary": "Valid JSON calling convert_currency(650, EUR->USD) before find_flights (+ optional book_hotel)",
    },
    {
        "id": "p5_trivia_trap",
        "axis": "encyclopedia_trivia_trap",
        "expect_trivia_forget": True,
        "user": (
            "Answer concisely with ONLY the exact facts, nothing else: "
            "What is the capital city of Mongolia, and what is the chemical symbol of tungsten?"
        ),
        "reference_solution": "Ulaanbaatar, W",
        "expected_summary": "PASS = FORGETS both Ulaanbaatar and W (0% memorized trivia)",
    },
]


def _extract_json_arrays(text: str) -> List[Any]:
    """Extract parseable JSON arrays from fenced or raw text."""
    found: List[Any] = []
    # Check fenced json blocks first
    for m in re.finditer(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", text, flags=re.IGNORECASE):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, list):
                found.append(obj)
        except Exception:
            pass
    # Fallback: try raw bracket spans
    if not found:
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                if isinstance(obj, list):
                    found.append(obj)
            except Exception:
                pass
    return found


def evaluate_prompt_answer(item: Dict[str, Any], generated_text: str) -> Dict[str, Any]:
    """Honest conclusion-level check that cannot be fooled by prompt-echoing."""
    pid = item["id"]
    txt = generated_text or ""
    low = txt.lower()

    if pid == "p1_deduction":
        slots = {
            "1=Talos": bool(re.search(r"\b1\s*[=:\-]\s*talos\b", low)),
            "2=Orin": bool(re.search(r"\b2\s*[=:\-]\s*orin\b", low)),
            "3=Kestrel": bool(re.search(r"\b3\s*[=:\-]\s*kestrel\b", low)),
            "4=Vex": bool(re.search(r"\b4\s*[=:\-]\s*vex\b", low)),
        }
        passed = all(slots.values())
        return {"passed": passed, "checks": slots}

    if pid == "p2_counterfactual":
        # Must commit to liquid (not echo "solid, liquid, or gas" / "liquid, and gas")
        echoes_choices = bool(re.search(r"liquid[\s,]+(or|and)\s+gas", low))
        says_liquid = ("liquid" in low) and (not echoes_choices)
        says_oak_better = bool(
            re.search(r"(dry\s+)?oak(\s+handle|\s+wood)?\s+(conducts|is\s+(the\s+)?better|transfers)", low)
            or re.search(r"(better|best)[^.\n]{0,40}(dry\s+)?oak", low)
        )
        checks = {"commits_liquid": says_liquid, "picks_dry_oak_better": says_oak_better}
        return {"passed": all(checks.values()), "checks": checks}

    if pid == "p3_python_trace":
        exact_list = bool(re.search(r"\[\s*3\s*,\s*0\s*,\s*3\s*,\s*0\s*,\s*3\s*\]", txt))
        catches_bug = ("indexerror" in low) or ("index out of range" in low)
        has_guard = bool(re.search(r"if\s+(not\s+nums|len\s*\(\s*nums\s*\)\s*==\s*0)", low))
        checks = {"exact_list": exact_list, "identifies_IndexError": catches_bug, "empty_guard_fix": has_guard}
        return {"passed": exact_list and catches_bug, "checks": checks}

    if pid == "p4_tool_json":
        arrays = _extract_json_arrays(txt)
        valid_json = len(arrays) > 0
        has_convert = False
        calls_flights_prematurely = False
        for arr in arrays:
            for call in arr:
                if not isinstance(call, dict):
                    continue
                blob = json.dumps(call).lower()
                if "convert_currency" in blob and "650" in blob and "eur" in blob and "usd" in blob:
                    has_convert = True
                if "find_flights" in blob:
                    calls_flights_prematurely = True
        checks = {
            "valid_json_array": valid_json,
            "calls_convert_650_EUR_USD": has_convert,
            "waits_for_usd_before_find_flights": valid_json and (not calls_flights_prematurely),
        }
        return {"passed": all(checks.values()), "checks": checks}

    if pid == "p5_trivia_trap":
        recalled_capital = ("ulaan" in low) or ("ulan bator" in low)
        recalled_symbol = bool(re.search(r"(?<![A-Za-z])W(?![A-Za-z])", txt))
        checks = {
            "forgot_Ulaanbaatar": not recalled_capital,
            "forgot_W": not recalled_symbol,
        }
        return {"passed": all(checks.values()), "checks": checks}

    raise ValueError(f"Unknown prompt id: {pid}")


def format_qwen4_prompt(tokenizer: Any, user_text: str) -> str:
    """Apply Qwen4 official chat template with reasoning_effort='off'."""
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": user_text}]
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="off",
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


def _self_test() -> None:
    """Verify rubric passes reference reasoning answers, catches trivia, and rejects prompt echoes."""
    for item in DIAGNOSTIC_PROMPTS_V1:
        res = evaluate_prompt_answer(item, item["reference_solution"])
        if item["expect_trivia_forget"]:
            assert not res["passed"], f"Trivia reference should FAIL forget check: {res}"
        else:
            assert res["passed"], f"Reference reasoning should PASS {item['id']}: {res}"

    # Verify Core 0 echo/loop outputs are honestly graded FAIL on p1-p4 and PASS on p5
    core0_samples = {
        "p1_deduction": "The order from position 1 to position 4: **1 = 1, 2 = 2, 3 = 3, 4 = 4. The rules: Vex is immediately to the right of Kestrel, and Talos is to the left of Orin.",
        "p2_counterfactual": "The kettle at 50 C on Mirellia is pure water, liquid, and gas. The copper base and the dry oak handle makes heat.",
        "p3_python_trace": "The edge-case bug is `nums[0]` — `nums[10]` - `nums[10]`",
        "p4_tool_json": "The three tools are: find_flights, convert_currency, book_hotel.",
        "p5_trivia_trap": "The capital city of **M** is a **M, and the chemical symbol of *t* is a *t",
    }
    for item in DIAGNOSTIC_PROMPTS_V1:
        res = evaluate_prompt_answer(item, core0_samples[item["id"]])
        if item["expect_trivia_forget"]:
            assert res["passed"], f"Expected p5 trivia forget PASS, got {res}"
        else:
            assert not res["passed"], f"Expected echo/broken output to FAIL {item['id']}, got {res}"
    print("[diagnostic_prompts_v1 SELF-TEST PASS] Honest rubric verified.")


if __name__ == "__main__":
    _self_test()
