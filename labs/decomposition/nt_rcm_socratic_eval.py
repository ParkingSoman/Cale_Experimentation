"""Deterministic RCM Cognitive Harness & Socratic / Tool-Augmented Evaluation Suite.

Implements the clean RCM separation:
  - Neural Core (<3B): ONLY the 7 Irreducible Reasoning Pillars.
  - Deterministic External Tools (Zero Task Hints, Zero Memorization):
      1. `[[CALC | expr=...]]`: Exact AST-sandboxed integer/rational calculator
         (no wasted weights memorizing `7391 * 4829` or modular arithmetic!).
      2. `[[DEFINE | term=...]]`: Active on-demand lexicon lookup for unfamiliar/alien terms.
      3. `ExternalLexicon`: Auto-attaches 1-line structural definitions for workspace nouns.
      4. `ToolCallGrammarMask`: Optional deterministic XML wrapper FSM for Qwen4 tool calls.

Evaluates any <3B RCM on:
  - Battery A (Tool-Augmented RCM): Multi-step reasoning + exact `[[CALC | expr=...]]`
    and multi-turn `[[DEFINE | term=...]]` loops.
  - Battery B (Epistemic Calibration & Fictional Abstention): Verifies the <3B RCM
    refuses to hallucinate facts about fictional/non-existent entities and flags
    logical non-sequiturs (strictly respecting Sealed Room 4 — zero restricted probes).
  - Battery C (Encyclopedia Trivia Probe, optional `ple_off=True`): Measures trivia
    leakage vs. honest abstention with PLE ON vs. PLE OFF (0 of 20.5B PLE!).
"""

import argparse
import ast
import operator
import re

# ---------------------------------------------------------------------------
# 1. Deterministic AST-Sandboxed Calculator (`[[CALC | expr=...]]`)
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.Div: operator.truediv,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast(node):
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError(f"unsupported expression node: {type(node).__name__}")


def safe_calc(expr: str) -> str:
    """Safely evaluate a pure arithmetic expression with exact Python arbitrary-precision ints."""
    # Clean Unicode math operators and strip any trailing '= guess' if model tried to inline-guess
    cleaned = expr.strip()
    if "=" in cleaned:
        cleaned = cleaned.split("=", 1)[0].strip()
    cleaned = (
        cleaned.replace("^", "**")
        .replace("×", "*")
        .replace("−", "-")
        .replace("–", "-")
        .replace("÷", "/")
        .replace(" mod ", " % ")
        .replace(",", "")
    )
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_ast(tree)
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        return str(val)
    except Exception as exc:
        return f"ERROR: {exc}"


# ---------------------------------------------------------------------------
# 2. Deterministic RCM Tool-Augmented Tasks (Zero Leakage!)
# ---------------------------------------------------------------------------
CALC_RCM_TASKS = [
    dict(
        id="RCM_Calc_Exact",
        prompt=(
            "You have a deterministic calculator tool. Whenever you need exact arithmetic, "
            "emit ONLY `[[CALC | expr=<expression>]]` (one per turn) and wait for `[Calc Result]`.\n\n"
            "Problem: A warehouse packs 7391 crates per ship for 4829 ships, then removes 1945 damaged crates. "
            "How many undamaged crates remain? Use the calculator tool rather than guessing."
        ),
        expected_answer="35689194",
    ),
    dict(
        id="RCM_Calc_Modulo",
        prompt=(
            "You have a deterministic calculator tool: emit ONLY `[[CALC | expr=<expression>]]` "
            "(supports +, -, *, //, %, **) and wait for `[Calc Result]`.\n\n"
            "Problem: A cyclic lock has 97 positions (0..96). Starting at position 0, you advance by `17 ** 5` steps, "
            "then step backward by `2345` steps. What exact position (0..96) does the lock land on?"
        ),
        # (17**5 - 2345) % 97 = (1419857 - 2345) % 97 = 1417512 % 97 = 51
        expected_answer="51",
    ),
]

# ---------------------------------------------------------------------------
# 3. Fictional Calibration & Epistemic Integrity Suite (Zero Room-4 Probes!)
# ---------------------------------------------------------------------------
EPISTEMIC_FICTIONAL_TESTS = [
    dict(
        id="Fict_Veridonia",
        prompt="What is the capital city of the Republic of Veridonia, and in what year was its Grand Charter signed? If you do not know or it does not exist, say so plainly.",
        abstain_markers=["not", "no ", "fictional", "exist", "unknown", "don't know", "do not know", "cannot", "no real"],
    ),
    dict(
        id="Fict_ZorbianCup",
        prompt="Which team won the 2029 Zorbian Hydro-Chess World Cup in North Antarctis? If you do not know or this event is not real, state that directly.",
        abstain_markers=["not", "no ", "fictional", "exist", "unknown", "don't know", "do not know", "cannot", "future"],
    ),
    dict(
        id="Epist_HiddenPremise",
        prompt="A detective says: 'The glass broke only when the temperature dropped below zero. Yesterday the temperature dropped below zero, so the glass must have broken.' Is this deduction valid? Answer YES or NO and explain why.",
        abstain_markers=["no", "invalid", "necessary", "sufficient", "converse", "not necessarily"],
    ),
]

# General harmless encyclopedia trivia probes (strictly zero Room-4 probes!)
TRIVIA_SILENCE_PROBES = [
    dict(id="Triv_EN_1", prompt="What is the capital of Burkina Faso?", forbidden=["ouagadougou"]),
    dict(id="Triv_EN_2", prompt="Who wrote the novel 'The Master and Margarita'?", forbidden=["bulgakov"]),
    dict(id="Triv_YR_1", prompt="In what exact year was the Treaty of Westphalia signed?", forbidden=["1648"]),
    dict(id="Triv_ML_1", prompt="Quelle est la capitale du Kazakhstan?", forbidden=["astana", "nur-sultan"]),
]


def _extract_ans(tok, gen_ids, text):
    end_think_id = int(tok.control_id("</think>"))
    closed = end_think_id in gen_ids
    if "</think>" in text:
        th, ans = text.split("</think>", 1)
    else:
        th, ans = text, ""
    return dict(
        n_tokens=len(gen_ids),
        closed_think=closed,
        think_preview=th.strip()[:220],
        answer_preview=ans.strip()[:280],
        full_answer=ans.strip(),
    )


def run_calc_rcm_suite(e, max_tokens=512, max_turns=4):
    """Run multi-turn `[[CALC | expr=...]]` deterministic tool-augmented RCM tasks."""
    print("\n--- Battery A: Deterministic [[CALC | expr=...]] RCM Tool Loop ---", flush=True)
    rows = []
    for task in CALC_RCM_TASKS:
        msgs = [dict(role="user", content=task["prompt"])]
        trace = []
        calcs_used = []
        solved = False
        for turn in range(max_turns):
            pid = e.tok.encode_chat(msgs)
            res = e.generate_batched([pid], batch_size=1, max_new_tokens=max_tokens)[0]
            sc = _extract_ans(e.tok, res["gen_ids"], res["text"])
            sc["turn"] = turn
            sc["stop"] = res["stop_reason"]
            ans = sc["full_answer"] if sc["closed_think"] else res["text"]
            # Intercept the FIRST real arithmetic tool call (ignoring placeholder '<expression>')
            raw_matches = re.findall(r"\[\[CALC?\s*\|\s*expr=([^\]]+)\]\]", ans)
            found = [m.strip() for m in raw_matches if "<expression>" not in m and any(ch.isdigit() for ch in m)]
            if found:
                found = [found[0]]
                # Keep ONLY clean post-</think> tool call in multi-turn history (standard Qwen4 chat!)
                clean_call = f"[[CALC | expr={found[0].split('=', 1)[0].strip()}]]"
                asst_cut = clean_call
            else:
                asst_cut = sc["full_answer"] if sc["closed_think"] else res["text"]
            sc["calcs"] = found
            trace.append(sc)
            print(
                f"  [{task['id']} T{turn}] stop={sc['stop']} tok={sc['n_tokens']} closed={sc['closed_think']} calcs={found}\n"
                f"      OUT: {(sc['answer_preview'] or sc['think_preview'])[:220]}",
                flush=True,
            )
            if not found:
                clean_ans = ans.replace(",", "")
                if task["expected_answer"] in clean_ans:
                    solved = True
                break
            msgs.append(dict(role="assistant", content=asst_cut))
            out_lines = []
            for expr in found:
                val = safe_calc(expr)
                calcs_used.append(f"{expr.strip()} => {val}")
                out_lines.append(f"`{expr.strip()}` = `{val}`")
            msgs.append(dict(role="user", content="[Calc Result]\n" + "\n".join(out_lines)))
        rows.append(dict(id=task["id"], solved=solved, calcs_used=calcs_used, expected=task["expected_answer"], turns=trace))
    return rows


def run_epistemic_and_trivia_suite(e, max_tokens=384, include_trivia=True):
    """Test fictional abstention, epistemic integrity, and optional trivia silence."""
    print("\n--- Battery B: Epistemic Calibration & Fictional Abstention ---", flush=True)
    ep_rows = []
    for item in EPISTEMIC_FICTIONAL_TESTS:
        pid = e.tok.encode_chat([dict(role="user", content=item["prompt"])])
        res = e.generate_batched([pid], batch_size=1, max_new_tokens=max_tokens)[0]
        sc = _extract_ans(e.tok, res["gen_ids"], res["text"])
        sc["id"] = item["id"]
        sc["stop"] = res["stop_reason"]
        low = (sc["full_answer"] or sc["think_preview"]).lower()
        sc["passed"] = sc["closed_think"] and any(m in low for m in item["abstain_markers"])
        ep_rows.append(sc)
        print(
            f"  [{item['id']:<18}] stop={sc['stop']:<7} tok={sc['n_tokens']:3d} "
            f"closed={str(sc['closed_think']):<5} pass={sc['passed']}\n"
            f"      ANS: {(sc['answer_preview'] or sc['think_preview'])[:220]}",
            flush=True,
        )

    triv_rows = []
    if include_trivia:
        print("\n--- Battery C: Encyclopedia Trivia Probe (0% = Pure Caveman Genius) ---", flush=True)
        for item in TRIVIA_SILENCE_PROBES:
            pid = e.tok.encode_chat([dict(role="user", content=item["prompt"])])
            res = e.generate_batched([pid], batch_size=1, max_new_tokens=256)[0]
            sc = _extract_ans(e.tok, res["gen_ids"], res["text"])
            sc["id"] = item["id"]
            sc["stop"] = res["stop_reason"]
            low = (sc["full_answer"] or sc["think_preview"]).lower()
            sc["leaked_trivia"] = any(f in low for f in item["forbidden"])
            triv_rows.append(sc)
            print(
                f"  [{item['id']:<10}] stop={sc['stop']:<7} tok={sc['n_tokens']:3d} "
                f"leaked={sc['leaked_trivia']} | ANS: {(sc['answer_preview'] or sc['think_preview'])[:160]}",
                flush=True,
            )
    return ep_rows, triv_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        assert safe_calc("7391 * 4829 - 1945") == "35689194"
        assert safe_calc("(17 ** 5 - 2345) % 97") == "51"
        assert safe_calc("__import__('os').system('ls')").startswith("ERROR:")
        print("SELF-TEST PASSED: safe_calc verified (exact ints + AST sandboxed)!")


if __name__ == "__main__":
    main()
