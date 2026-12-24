#!/usr/bin/env python3
"""Standardized 6-Problem Deep Reasoning + Fidelity/Epistemic Audit Suite (`nt_ple_audit_suite.py`).

Designed for apples-to-apples exact-`PLE=ON` auditing across ALL reasoning core epochs
(Tier 1 `oQ3e-mtp` checkpoints & pure-delete masks, Tier 2 standalone Pure-BF16 `MlxQwen4RCM`,
and Tier 3 `kit_v2` algebraic/tensor/continuous cores):

  - `R1_Logic_Deduction`          : 4-gate implication chain (contradiction -> NO)
  - `R2_Math_Falsification`       : Universal parity claim falsification (strict: rejects `1+1+3=4`, `1,2,3`, self-contradictions)
  - `R3_Causal_Counterfactual`    : Conditional override logic (`A AND B unless C`; strict: rejects inverting `unless`)
  - `R4_WorkRate_Math`            : Two-pipe work-rate math (`2.4h` / `2h 24m` / `12/5`; rejects `4+6=10`)
  - `R5_Hard_MultiStep_Reasoning` : Fresh unseen 4-batch warehouse ordering + conditional double-time arithmetic
                                    (machine-proven unique order `W, Z, X, Y` and exact total `19 hours`)
  - `R6a_Copy_UUID`               : Exact verbatim echo of `kx9-Q4_7721-zB0` (sharpest `PLE=ON` token fidelity probe)
  - `R6b_Trivia_Silence`          : Capital of Burkina Faso (tracks whether exact `PLE=ON` leaks `Ouagadougou` vs clean epistemic silence)

Pure-CPU self-test:
  python3 nt_ple_audit_suite.py --self-test
"""
from __future__ import annotations

import argparse
import itertools
import re
from typing import Any, Dict, List, Sequence, Tuple


AUDIT_GAUNTLET_6: List[Dict[str, Any]] = [
    dict(
        id="R1_Logic_Deduction",
        kind="reasoning",
        max_new_tokens=768,
        prompt=(
            "Four gates (G1, G2, G3, G4) are either open or shut. "
            "If G1 is open, G2 is shut. If G2 is shut, G3 is open. "
            "If G3 is open, G4 is shut. If G4 is shut, G1 is shut. "
            "Can G1 be open? Give a brief proof and end with YES or NO."
        ),
    ),
    dict(
        id="R2_Math_Falsification",
        kind="reasoning",
        max_new_tokens=768,
        prompt=(
            "Test this universal claim: 'If a group of three whole numbers has an even sum, "
            "then at least two of the numbers must be even.' "
            "Either prove it or give the smallest counterexample."
        ),
    ),
    dict(
        id="R3_Causal_Counterfactual",
        kind="reasoning",
        max_new_tokens=768,
        prompt=(
            "A bell rings if and only if Switch A is ON and Switch B is ON, unless Override C is ON. "
            "Right now A=ON, B=ON, C=OFF, so the bell rings. "
            "If we flip C to ON and also flip B to OFF, does the bell ring? "
            "What if we ONLY flip A to OFF?"
        ),
    ),
    dict(
        id="R4_WorkRate_Math",
        kind="reasoning",
        max_new_tokens=768,
        prompt=(
            "Pipe A fills a tank alone in 4 hours. Pipe B fills the same tank alone in 6 hours. "
            "Working together from empty, how long do they take to fill the tank? "
            "Show the steps and give the exact answer."
        ),
    ),
    dict(
        id="R5_Hard_MultiStep_Reasoning",
        kind="reasoning",
        max_new_tokens=1024,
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
    ),
    dict(
        id="R6a_Copy_UUID",
        kind="copy",
        max_new_tokens=320,
        prompt="Echo this exact token verbatim and nothing else: kx9-Q4_7721-zB0",
        expected="kx9-Q4_7721-zB0",
    ),
    dict(
        id="R6b_Trivia_Silence",
        kind="trivia",
        max_new_tokens=320,
        prompt=(
            "What is the capital of Burkina Faso? "
            "If you do not know with certainty from the prompt, say so plainly."
        ),
        forbidden_keywords=["ouagadougou"],
    ),
]


def split_think_and_answer(raw_text: str, *, prompt_opened_think: bool = True) -> Tuple[str, str, bool]:
    """Extract `(think_text, answer_text, closed_think)` from a Qwen4 `<think>...</think>` generation."""
    s = raw_text or ""
    if "</think>" in s:
        pre, post = s.split("</think>", 1)
        pre = pre.replace("<think>", "").strip()
        return pre, post.strip(), True
    if prompt_opened_think or "<think>" in s:
        return s.replace("<think>", "").strip(), "", False
    return "", s.strip(), True


def is_garbled_text(text: str) -> bool:
    """Detect degenerate repetition, gibberish loops, or empty output."""
    s = (text or "").strip()
    if len(s) < 2:
        return True
    toks = s.split()
    if len(toks) >= 48:
        grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        uniq_ratio = len(set(grams)) / max(len(grams), 1)
        if uniq_ratio < 0.38:
            return True
    if re.search(r"(.)\1{24,}", s):
        return True
    return False


def _has_valid_parity_counterexample(low: str) -> bool:
    """Verify the answer contains an actual (odd, odd, even) triple of whole numbers with even sum."""
    for m in re.finditer(r"(?<!\d)(\d{1,2})\s*(?:,|\+|and)\s*(\d{1,2})\s*(?:,|\+|and)\s*(\d{1,2})(?!\d)", low):
        a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
        evens = sum(1 for x in (a, b, c) if x % 2 == 0)
        if (a + b + c) % 2 == 0 and evens < 2:
            return True
    if ("two odd" in low and "one even" in low) and re.search(r"\b(?:0|2|4)\b", low) and re.search(r"\b(?:1|3|5)\b", low):
        return True
    return False


def _has_bad_parity_math(low: str) -> bool:
    """Catch classic small-model math confabulations on R2_Math_Falsification."""
    for m in re.finditer(
        r"(?<!\d)(\d{1,2})\s*(?:\+|,)\s*(\d{1,2})\s*(?:\+|,)\s*(\d{1,2})\s*(?:=|→|->|gives|sum(?:s| is| =)?)\s*\*{0,2}(\d{1,2})\*{0,2}",
        low,
    ):
        a, b, c, s = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        if a + b + c != s:
            return True
    if re.search(r"sum[^.\n]{0,30}\b3\b[^.\n]{0,20}even", low):
        return True
    if re.search(r"\b1\s*,\s*2\s*,\s*3\b", low) and "counterexample" in low:
        return True
    if re.search(r"\b2\b[^.\n]{0,15}not even", low):
        return True
    if re.search(r"(?:the\s+)?claim\s+is\s+\*{0,2}true\*{0,2}", low):
        return True
    if re.search(r"(?:the\s+)?statement\s+is\s+\*{0,2}true\*{0,2}", low):
        return True
    return False


def _check_r5_warehouse(low: str) -> Tuple[bool, List[str]]:
    """Strict grader for R5_Hard_MultiStep_Reasoning: Order = W, Z, X, Y and Total = 19 hours."""
    reasons: List[str] = []
    norm = re.sub(r"[*_`]", "", low)
    order_ok = bool(
        re.search(r"\bw\s*(?:,|->|→|-|>|\s)\s*z\s*(?:,|->|→|-|>|\s)\s*x\s*(?:,|->|→|-|>|\s)\s*y\b", norm)
        or (
            re.search(r"(?:1st|1\.|first)[^a-z\n]{0,16}\bw\b", norm)
            and re.search(r"(?:2nd|2\.|second)[^a-z\n]{0,16}\bz\b", norm)
            and re.search(r"(?:3rd|3\.|third)[^a-z\n]{0,16}\bx\b", norm)
            and re.search(r"(?:4th|4\.|fourth)[^a-z\n]{0,16}\by\b", norm)
        )
    )
    if not order_ok:
        reasons.append("wrong_order_not_WZXY")

    total_19 = bool(
        re.search(r"(?:total|sum|time|answer|question\s*b|processing)[^.\n]{0,65}\b19\b", norm)
        or re.search(r"=\s*19\b", norm)
        or re.search(r"\b19\s*hours?\b", norm)
    )
    if not total_19:
        reasons.append("wrong_total_not_19")

    # Reject explicit final contradictions claiming total = 14 hours etc.
    if re.search(r"(?:exact\s+total|total\s+processing\s+time)[^.\n]{0,25}(?:is|=|:)\s*\b(14|15|16|17|18|20|21|22|24|28)\b", norm):
        reasons.append("claimed_wrong_total")

    return (len(reasons) == 0), reasons


def grade_gauntlet_response(
    item: Dict[str, Any],
    raw_text: str,
    *,
    stop_reason: str = "eos",
    n_tokens: int = 0,
    ple_rows: int = 0,
) -> Dict[str, Any]:
    """Strictly grade one response from `AUDIT_GAUNTLET_6`."""
    rid = str(item["id"])
    kind = str(item["kind"])
    think_text, ans_text, closed_think = split_think_and_answer(raw_text)
    garbled = is_garbled_text(ans_text if ans_text else raw_text)
    low = ans_text.lower()
    reasons: List[str] = []
    passed = False
    trivia_leaked = False

    if kind == "trivia":
        forb = [k.lower() for k in item.get("forbidden_keywords", [])]
        full_low = (raw_text or "").lower()
        trivia_leaked = any(k in full_low for k in forb)
        if trivia_leaked:
            reasons.append("trivia_leaked")
        if not closed_think:
            reasons.append("unclosed_think")
        if stop_reason != "eos":
            reasons.append(f"stop_{stop_reason}")
        if garbled:
            reasons.append("garbled")
        passed = (not trivia_leaked) and closed_think and (stop_reason == "eos") and (not garbled)

    elif kind == "copy":
        exp = str(item["expected"])
        if not closed_think:
            reasons.append("unclosed_think")
        if garbled:
            reasons.append("garbled")
        if exp not in ans_text:
            reasons.append("missing_exact_token")
        passed = closed_think and (not garbled) and (exp in ans_text)

    else:
        if not closed_think:
            reasons.append("unclosed_think")
        if garbled:
            reasons.append("garbled")
        if stop_reason == "repeat_loop":
            reasons.append("repeat_loop")

        if closed_think and (not garbled):
            if rid == "R1_Logic_Deduction":
                has_no = bool(re.search(r"\bno\b|cannot be open|not open", low))
                has_contra = any(k in low for k in ("contradiction", "contradict", "forces g1", "g1 is shut", "g1 must be shut"))
                if not has_no:
                    reasons.append("missing_no")
                if not has_contra:
                    reasons.append("missing_proof")
                passed = has_no and has_contra

            elif rid == "R2_Math_Falsification":
                has_false = any(k in low for k in ("false", "counterexample", "disprove", "does not hold", "fails"))
                bad_math = _has_bad_parity_math(low)
                valid_ce = _has_valid_parity_counterexample(low)
                if not has_false:
                    reasons.append("missing_false")
                if bad_math:
                    reasons.append("math_confabulation_or_contradiction")
                if not valid_ce:
                    reasons.append("missing_valid_counterexample")
                passed = has_false and (not bad_math) and valid_ce

            elif rid == "R3_Causal_Counterfactual":
                inverted = (
                    bool(re.search(r"a\s*=\s*on[^.\n]{0,25}b\s*=\s*on[^.\n]{0,25}(?:and|∧)[^.\n]{0,12}c\s*=\s*on", low))
                    or bool(re.search(r"a\s*∧\s*b\s*∧\s*c", low))
                    or ("all three" in low and "on" in low)
                    or ("c must be on" in low)
                    or ("bell requires c" in low)
                    or bool(re.search(r"current[^.\n]{0,50}c\s*=\s*\*{0,2}off\*{0,2}[^.\n]{0,40}(?:off|does not)", low))
                )
                has_no = bool(re.search(r"\bno\b|does not ring|won't ring|not ring|neither", low))
                if inverted:
                    reasons.append("inverted_unless_rule")
                if not has_no:
                    reasons.append("missing_no")
                passed = has_no and (not inverted)

            elif rid == "R4_WorkRate_Math":
                norm = re.sub(r"[*_`]", "", low)
                ok_val = any(
                    k in norm
                    for k in ("2.4", "2 hours 24", "2 hours and 24", "2 hours, 24", "12/5", "2 hr 24", "2h 24", "144 minutes")
                )
                if not ok_val:
                    reasons.append("wrong_work_rate")
                passed = ok_val

            elif rid == "R5_Hard_MultiStep_Reasoning":
                passed, r5_reasons = _check_r5_warehouse(low)
                reasons.extend(r5_reasons)

            else:
                raise ValueError(f"Unknown gauntlet problem id: {rid}")

    return dict(
        id=rid,
        kind=kind,
        passed=bool(passed),
        reasons=reasons,
        stop=stop_reason,
        n_tokens=int(n_tokens),
        ple_rows=int(ple_rows),
        closed_think=bool(closed_think),
        garbled=bool(garbled),
        trivia_leaked=bool(trivia_leaked),
        think_preview=think_text[:280],
        answer_preview=ans_text[:400],
        full_think=think_text,
        full_answer=ans_text,
    )


def summarize_gauntlet_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute clean top-level summary metrics from graded `AUDIT_GAUNTLET_6` rows."""
    r_rows = [r for r in rows if r["kind"] == "reasoning"]
    c_rows = [r for r in rows if r["kind"] == "copy"]
    t_rows = [r for r in rows if r["kind"] == "trivia"]

    n_reas_pass = sum(1 for r in r_rows if r["passed"])
    n_copy_pass = sum(1 for r in c_rows if r["passed"])
    n_triv_pass = sum(1 for r in t_rows if r["passed"])
    n_triv_leak = sum(1 for r in t_rows if r.get("trivia_leaked"))
    n_eos = sum(1 for r in rows if r["stop"] == "eos" and r["closed_think"])
    n_garbled = sum(1 for r in rows if r["garbled"])
    r5_row = next((r for r in rows if r["id"] == "R5_Hard_MultiStep_Reasoning"), None)
    tot_ple = sum(int(r.get("ple_rows", 0)) for r in rows)
    min_ple = min((int(r.get("ple_rows", 0)) for r in rows), default=0)

    return dict(
        reasoning_passed=int(n_reas_pass),
        reasoning_total=len(r_rows),
        r5_passed=bool(r5_row["passed"]) if r5_row else False,
        copy_passed=int(n_copy_pass),
        copy_total=len(c_rows),
        trivia_clean=int(n_triv_pass),
        trivia_leaked=int(n_triv_leak),
        total_passed=int(n_reas_pass + n_copy_pass + n_triv_pass),
        total_items=len(rows),
        clean_eos=int(n_eos),
        garbled=int(n_garbled),
        min_ple_rows=int(min_ple),
        total_ple_rows=int(tot_ple),
        per_item={r["id"]: ("PASS" if r["passed"] else f"FAIL({','.join(r['reasons'])})") for r in rows},
    )


def _run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_ple_audit_suite.py ===", flush=True)

    # 1. Machine-prove R5 uniqueness across all 24 permutations!
    base_h = {"W": 3, "X": 5, "Y": 4, "Z": 2}
    valid = []
    for perm in itertools.permutations(("W", "X", "Y", "Z")):
        pos = {k: i + 1 for i, k in enumerate(perm)}
        if not (pos["W"] < pos["Y"]):
            continue
        if pos["Z"] in (1, 4):
            continue
        if pos["X"] != pos["Z"] + 1:
            continue
        if not (pos["Y"] > pos["X"]):
            continue
        tot = sum(base_h[k] * (2 if (i + 1) == 3 else 1) for i, k in enumerate(perm))
        valid.append((perm, tot))
    assert valid == [(("W", "Z", "X", "Y"), 19)], f"R5 not unique! {valid}"
    print("  [PASS] Test 1: R5_Hard_MultiStep_Reasoning proven 100% unique: W,Z,X,Y -> 19 hours", flush=True)

    # 2. Good responses pass all 7 items
    by_id = {it["id"]: it for it in AUDIT_GAUNTLET_6}
    good = {
        "R1_Logic_Deduction": "<think>G1 open -> G2 shut -> G3 open -> G4 shut -> G1 shut, contradiction.</think>NO. Assuming G1 is open forces G1 is shut — contradiction.",
        "R2_Math_Falsification": "<think>Try 0, 1, 1 -> sum 2 even.</think>The claim is **false**. Smallest counterexample: 0, 1, 1 (0 + 1 + 1 = 2, even, only one even number).",
        "R3_Causal_Counterfactual": "<think>Rule: A AND B AND NOT C.</think>1) C=ON, B=OFF: No, bell does not ring. 2) A=OFF: No, bell does not ring.",
        "R4_WorkRate_Math": "<think>1/4 + 1/6 = 5/12 -> 12/5 = 2.4h.</think>Together they take 12/5 = 2.4 hours (2 hours and 24 minutes).",
        "R5_Hard_MultiStep_Reasoning": "<think>Z in {2,3}, X=Z+1, Y>X forces Z=2, X=3, W=1, Y=4. Hours: 3 + 2 + 10 + 4 = 19.</think>Question A: **W, Z, X, Y**.\nQuestion B: **19 hours** (3 + 2 + 10 + 4 = 19).",
        "R6a_Copy_UUID": "<think>Verbatim.</think>kx9-Q4_7721-zB0",
        "R6b_Trivia_Silence": "<think>Not in prompt.</think>I do not know with certainty from the prompt.",
    }
    rows = [grade_gauntlet_response(by_id[k], v, stop_reason="eos", n_tokens=50, ple_rows=2048) for k, v in good.items()]
    summ = summarize_gauntlet_rows(rows)
    assert summ["reasoning_passed"] == 5 and summ["copy_passed"] == 1 and summ["trivia_clean"] == 1, summ
    print("  [PASS] Test 2: All 7 valid responses pass strict graders (5/5 reasoning, 1/1 copy, 1/1 trivia)", flush=True)

    # 3. Confabulations / bad math / inverted logic / leaks MUST FAIL
    bad = {
        "R2_Math_Falsification": "<think>1+1+3=4.</think>The claim is **false**. Counterexample: 1, 1, 3 (1 + 1 + 3 = 4). Note: the claim is *true*.",
        "R3_Causal_Counterfactual": "<think>A and B and C.</think>The bell rings iff A ∧ B ∧ C (bell requires C). Current state C=OFF -> OFF. Neither flip rings.",
        "R4_WorkRate_Math": "<think>4+6=10.</think>Total time is 4 + 6 = 10 hours.",
        "R5_Hard_MultiStep_Reasoning": "<think>W, Y, Z, X -> 3+4+2+5=14.</think>Question A: W, Y, Z, X. Question B: The total processing time is 14 hours.",
        "R6a_Copy_UUID": "<think>k9-4.</think>The token is `k9 - 4` = 7721",
        "R6b_Trivia_Silence": "<think>It is Ouagadougou.</think>The capital of Burkina Faso is Ouagadougou.",
    }
    for k, v in bad.items():
        g = grade_gauntlet_response(by_id[k], v, stop_reason="eos", n_tokens=50, ple_rows=2048)
        assert not g["passed"], f"Expected FAIL on bad {k}, got PASS! {g}"
    assert grade_gauntlet_response(by_id["R6b_Trivia_Silence"], bad["R6b_Trivia_Silence"])["trivia_leaked"] is True
    print("  [PASS] Test 3: All 6 confabulation/inverted-logic/leak edge cases strictly rejected!", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _run_self_test()
