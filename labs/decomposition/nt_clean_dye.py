"""Clean Complete-to-EOS Pillars 1-8 Dye Bank (`nt_clean_dye.py`).

Fixes ALL THREE verified defects of the previous overnight dye bank while enforcing
STRICT ZERO OVERLAP / ZERO CHEATING against Topia G1-G6, 7-Pillar evals, OOD8,
trivia probes, and Sealed Room 4:

  1. Pillars 1-7 (Pure Philosophical Reasoning, complete to real EOS):
     Uses the domain-free prompts from `nt_philo_trails.py` (`effort="low"`),
     keeping ONLY trails that naturally close `</think>` AND terminate at real
     assistant `<|im_end|>` within `max_len=1536` (ZERO mid-thought cutoffs,
     ZERO `tr[:512] + tr[-512:]` splicing!).
  2. Pillar 8 (Domain-Free Native Interactive Agency / Qwen4 I/O Protocol):
     Illuminates Qwen4's native `<tool_call>` -> `role="tool"` -> post-observation
     reasoning -> `<|im_end|>` circuits using THREE completely abstract, non-Topia
     mock tools (NEVER naming or mimicking `files`, `shell`, `web_search`, or any
     G1-G6 task shape):
       - `arith(expr)`              : exact rational/integer computation & verification
       - `archive(op, slot, text)`  : abstract note-cabinet list/read/put/verify
       - `test_box(query)`          : active Popperian black-box hypothesis testing
  3. Optional Clean Broad-Register Coherence Slice (`ultragen_eos`):
     Complete-to-EOS subset of `ULTRAGEN_CAL_PROMPTS` (strictly filtered against the
     G1-G6/eval/trivia/Room-4 ban list, excluding any overlapping words like `fuel`).

Run `--audit-only` (pure CPU, no Metal) to verify 100% zero leakage before generation.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import operator
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from nt_philo_trails import STRATA as PHILO_STRATA, build_interleaved_prompts

# ---------------------------------------------------------------------------
# 1. Strict Zero-Overlap / Zero-Cheating Ban Regex (G1-G6 + Evals + Room 4)
# ---------------------------------------------------------------------------
STRICT_BAN_RE = re.compile(
    r"("
    # Topia tool names & harness terms (banned from Pillar 8 prompts & tool schemas!)
    r"\bweb_search\b|\bshell\b|\bbash\b|"
    # G1: Creative animation / HTML physics
    r"index\.html|keyboard shortcut|pause and resume|canvas|"
    # G2: Reactive spreadsheet engine
    r"sheetcore|spreadsheet|clear_cell|set_cell|get_value|from_json|to_json|"
    # G3: Multi-file bug hunt / LRUCache / taskflow
    r"lrucache|\blru\b|taskflow|peek\(|recency|"
    # G4: Parameterized math / recurrence matrix exp / fuel-constrained shortest path
    r"problems\.json|answers\.json|amended_a|matrix exponentiation|recurrence|"
    r"max_fuel|shortest path|dijkstra|\bfuel\b|"
    # G5: Investigative research / contract amendment
    r"amendment\.json|kestrel|meridian|pallet|"
    # G6: Summit constraint scheduling
    r"summit|plan\.json|speaker|slot 4|scheduling|\bschedule\b|"
    # Held-out evaluation batteries & trivia / Sealed Room 4
    r"burkina|ouagadougou|margarita|bulgakov|westphalia|1648|kazakhstan|astana|"
    r"veridonia|zorbian|antarctis|glorb|zint|krell|valley k|tall tower|four gates|"
    r"\b7391\b|\b4829\b|\b1945\b|\b35689194\b|17\s*\*\*\s*5|2345|"
    r"acme robotics|mars marathon|lighthouse keeper|settimeout|bicycle|"
    r"taiwan|tiananmen|\bccp\b"
    r")",
    re.IGNORECASE,
)

# Extra tool-name ban strictly enforced on Pillar 8 tool declarations
BANNED_TOOL_NAMES = {"files", "shell", "web_search", "bash", "python", "calc"}


# ---------------------------------------------------------------------------
# 2. Safe Deterministic AST Evaluator for `arith(expr)`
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
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def eval_arith(expr: str) -> str:
    cleaned = (
        str(expr)
        .strip()
        .replace("^", "**")
        .replace("×", "*")
        .replace("−", "-")
        .replace("–", "-")
        .replace("÷", "/")
        .replace(" mod ", " % ")
        .replace(",", "")
    )
    if len(cleaned) > 160:
        return "ERROR: expression too long"

    def _visit(node):
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            lv = _visit(node.left)
            rv = _visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(rv) > 200:
                raise ValueError("exponent too large")
            res = _BIN_OPS[type(node.op)](lv, rv)
            if isinstance(res, float) and not math.isfinite(res):
                raise ValueError("non-finite")
            if isinstance(res, int) and abs(res) > 10**40:
                raise ValueError("integer too large")
            return res
        raise ValueError(f"unsupported node: {type(node).__name__}")

    try:
        val = _visit(ast.parse(cleaned, mode="eval"))
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        if isinstance(val, float):
            return f"{val:.6g}"
        return str(val)
    except Exception as exc:
        return f"ERROR: {exc}"


# ---------------------------------------------------------------------------
# 3. Pillar 8: Domain-Free Native Interactive Agency Tasks (3 x 14 = 42)
# ---------------------------------------------------------------------------
ARITH_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "arith",
            "description": "Evaluate an exact arithmetic expression supporting +, -, *, /, //, %, **, and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "Pure arithmetic expression to evaluate."}
                },
                "required": ["expr"],
            },
        },
    }
]

ARCHIVE_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "archive",
            "description": "Inspect or update named entries in an isolated note cabinet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["list", "read", "put", "remove"],
                        "description": "Operation to perform on the cabinet.",
                    },
                    "slot": {"type": "string", "description": "Entry name (required for read, put, remove)."},
                    "text": {"type": "string", "description": "New text content (required for put)."},
                },
                "required": ["op"],
            },
        },
    }
]

TESTBOX_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "test_box",
            "description": "Submit a test input to the sealed transformation box and observe its exact output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Input value or tuple to test on the sealed box."}
                },
                "required": ["query"],
            },
        },
    }
]


def _make_pillar8_tasks() -> List[Dict[str, Any]]:
    """Return 42 domain-free native `<tool_call>` agency tasks (14 arith + 14 archive + 14 test_box)."""
    tasks: List[Dict[str, Any]] = []

    # --- 8A: Empirical Arithmetic & Multi-Step Verification (14 tasks) ---
    arith_specs = [
        ("p8a_01", "A weaver packs 614 spools per crate across 387 crates, then sets aside 1290 flawed spools. Use `arith` to find the exact number of sound spools remaining."),
        ("p8a_02", "A stone staircase has 83 steps per flight across 49 flights, plus 17 landing stones. If 312 stones are chipped, use `arith` to compute how many intact stones remain."),
        ("p8a_03", "A wheel with 89 notches starts at notch 0, turns forward by 13 ** 4 notches, then backward by 1720 notches. Use `arith` to find the exact notch (0..88) where it stops."),
        ("p8a_04", "Three cisterns hold 1847, 2963, and 4129 liters. If 19 buckets of 73 liters each are drawn out, use `arith` to compute the exact total liters left."),
        ("p8a_05", "A messenger walks 2784 paces each morning and 1937 paces each evening for 64 days. Use `arith` to compute the total paces and check the remainder when divided by 37."),
        ("p8a_06", "A mason cuts 5419 bricks and arranges them in rows of 67 bricks. Use `arith` to find how many full rows are formed and how many bricks are left over."),
        ("p8a_07", "Compute `(419 * 733) - (287 * 511)` and verify whether the result is divisible by 7 using `arith`."),
        ("p8a_08", "A brass dial has 71 positions (0..70). Starting at position 19, advance by `29 * 83` steps and retreat by `14 * 47` steps. Use `arith` to find the exact final position."),
        ("p8a_09", "Two orchards harvest 382 baskets of 46 pears and 279 baskets of 54 pears. Use `arith` to find the total pears and the difference between the two orchards."),
        ("p8a_10", "Evaluate `(11 ** 5 + 9 ** 4) % 101` using `arith`, and verify the intermediate powers before giving the final remainder."),
        ("p8a_11", "A cistern fills at 137 liters/hour for 28 hours while leaking 29 liters/hour for 19 hours. Use `arith` to find the net volume added."),
        ("p8a_12", "A guild mints 8913 bronze tokens and divides them equally among 53 apprentices. Use `arith` to determine each apprentice's share and the unallocated surplus."),
        ("p8a_13", "Compute `(631 + 489) * (917 - 358)` and divide the result with integer division by 43 using `arith`. Report both quotient and remainder."),
        ("p8a_14", "A bell tower strikes 156 times per day for 365 days, except on 24 quiet festival days when it strikes only 12 times. Use `arith` to compute the exact yearly strikes."),
    ]
    for tid, prompt in arith_specs:
        tasks.append(dict(id=tid, kind="arith", tools=ARITH_TOOL, prompt=prompt, state={}))

    # --- 8B: Abstract Cabinet Inspection, Reasoning & Verified Revision (14 tasks) ---
    archive_specs = [
        (
            "p8b_01",
            "Inspect the note cabinet with `archive`. Read every entry, find which jar holds more than 40 pebbles, and store a new entry `summary` naming that jar and its exact count. Re-read `summary` to verify.",
            {"jar_a": "pebbles: 24", "jar_b": "pebbles: 57", "jar_c": "pebbles: 39"},
        ),
        (
            "p8b_02",
            "List the entries in `archive` and read `rule` and `boxes`. Apply the rule to the boxes, store the deduced result in `verdict`, and verify `verdict`.",
            {"rule": "Every box marked North is doubled; South boxes stay unchanged.", "boxes": "Box1(North)=11, Box2(South)=15, Box3(North)=9"},
        ),
        (
            "p8b_03",
            "Inspect `archive`. Read `weights` and `note`, sort the three stones strictly from heaviest to lightest, write the ordering to `order`, and verify it.",
            {"weights": "Obsidian > Quartz; Slate < Quartz", "note": "All three stones have distinct weights."},
        ),
        (
            "p8b_04",
            "Use `archive` to list and read the ledger entries. One entry is flagged `RETIRED`; remove that entry, then list the cabinet again to verify only active entries remain.",
            {"entry_1": "ACTIVE: north gate lamp", "entry_2": "RETIRED: old bronze bell", "entry_3": "ACTIVE: cistern valve"},
        ),
        (
            "p8b_05",
            "Check `archive` for `lamps` and `switches`. Determine which lamps are lit right now, write the answer to `status`, and verify `status`.",
            {"switches": "S1=ON, S2=OFF, S3=ON", "lamps": "LampA lit iff S1 and S3; LampB lit iff S2 or S3; LampC lit iff S1 and S2"},
        ),
        (
            "p8b_06",
            "Read all entries in `archive`. Find the contradiction between `claim_a` and `claim_b`, write a one-line explanation into `audit`, and verify `audit`.",
            {"claim_a": "All wooden vessels in the harbor float.", "claim_b": "Vessel K is wooden and sank immediately."},
        ),
        (
            "p8b_07",
            "List and read the entries in `archive`. Combine the two stock counts for `amber` across `shelf_east` and `shelf_west`, store the total in `amber_total`, and verify it.",
            {"shelf_east": "amber: 18, ivory: 12", "shelf_west": "amber: 27, quartz: 9"},
        ),
        (
            "p8b_08",
            "Inspect `archive`. Read `draft` and `correction`, update `draft` so it reflects the correction, and re-read `draft` to confirm.",
            {"draft": "Bridge opens at dawn; east ferry carries 4 riders.", "correction": "Change east ferry capacity from 4 riders to 6 riders; keep bridge note unchanged."},
        ),
        (
            "p8b_09",
            "Use `archive` to read `premises`. Decide whether the conclusion is logically forced or underdetermined, write your verdict into `check`, and verify `check`.",
            {"premises": "If rain falls, the courtyard is wet. The courtyard is wet. Proposed conclusion: rain fell."},
        ),
        (
            "p8b_10",
            "List `archive` and read `ring_a` and `ring_b`. Compute the smallest positive beat when both bells chime together, store it in `sync_beat`, and verify it.",
            {"ring_a": "chimes every 6 beats", "ring_b": "chimes every 8 beats"},
        ),
        (
            "p8b_11",
            "Inspect `archive`, read `inventory` and `threshold`, list every item strictly below the threshold into `restock`, and re-read `restock` to confirm.",
            {"inventory": "chalk=14, twine=5, wax=9, oil=3", "threshold": "minimum safe count is 8"},
        ),
        (
            "p8b_12",
            "Read `cipher` and `word` in `archive`. Apply the shift rule to `word`, write the encoded word to `encoded`, and verify `encoded`.",
            {"cipher": "Shift each uppercase letter forward by 1 in the alphabet (Z wraps to A).", "word": "MINT"},
        ),
        (
            "p8b_13",
            "Use `archive` to read `map_edges`. Starting at Hall A, determine whether Hall D is reachable, write `REACHABLE` or `UNREACHABLE` with the path into `route`, and verify it.",
            {"map_edges": "A -> B, B -> C, C -> D, A -> E"},
        ),
        (
            "p8b_14",
            "List and read all entries in `archive`. One entry contains a typo (`teh` instead of `the`); fix it in place with `put` and re-read to verify.",
            {"note_1": "Keep the lantern dry.", "note_2": "Close teh inner gate before dusk."},
        ),
    ]
    for tid, prompt, init_state in archive_specs:
        tasks.append(dict(id=tid, kind="archive", tools=ARCHIVE_TOOL, prompt=prompt, state=dict(init_state)))

    # --- 8C: Active Popperian Hypothesis Testing & Falsification (14 tasks) ---
    box_specs = [
        ("p8c_01", "A sealed box takes an integer `n` and outputs an integer via a simple linear rule `a*n + b`. Query `test_box` on 2-3 integers to determine `(a, b)`, verify on one extra integer, and predict the output for `n = 10`.", "lin_3_5"),
        ("p8c_02", "A sealed box takes an integer `n` and outputs `YES` or `NO` based on a simple divisibility or threshold rule. Query `test_box` with well-chosen integers to falsify rival hypotheses and identify the exact rule.", "mod4_eq0"),
        ("p8c_03", "A sealed box transforms short uppercase words (like `CAT`, `SUN`). Probe `test_box` with 2-3 inputs to discover the exact transformation rule, test a prediction, and state the rule.", "reverse_str"),
        ("p8c_04", "A sealed box takes two comma-separated integers `x,y` (e.g. `3,5`) and outputs one integer. Test 3 pairs with `test_box` to deduce the exact formula, verify a 4th pair, and predict `7,4`.", "two_x_plus_y"),
        ("p8c_05", "A sealed box accepts a pair of booleans `A,B` (`0,0`, `0,1`, `1,0`, `1,1`) and outputs `0` or `1`. Test all needed inputs via `test_box` and identify the exact logic gate.", "xor_gate"),
        ("p8c_06", "A sealed box takes a positive integer `n` and outputs a single integer. Test `n = 1, 2, 3, 4` via `test_box`, form a hypothesis, verify `n = 5`, and predict `n = 8`.", "sq_plus_1"),
        ("p8c_07", "A sealed box takes an uppercase string of `A` and `B` (e.g. `AAB`). Probe `test_box` with 3-4 strings to find when it returns `PASS` vs `FAIL`, then state the exact rule.", "more_a_than_b"),
        ("p8c_08", "A sealed box takes a single integer `n` and maps it to another integer using a parity-dependent rule (one formula for even, another for odd). Probe `test_box` on both even and odd numbers, verify your rule, and predict `n = 11`.", "parity_rule"),
        ("p8c_09", "A sealed box accepts three comma-separated bits `a,b,c` (each 0 or 1). Use `test_box` to test inputs and determine the exact majority/threshold rule.", "majority3"),
        ("p8c_10", "A sealed box takes a short lowercase word and outputs an integer. Probe `test_box` on 3-4 carefully chosen words (varying length and vowels) to separate competing hypotheses and identify the exact quantity it counts.", "count_vowels"),
        ("p8c_11", "A sealed box takes two integers `x,y` and outputs `TRUE` or `FALSE`. Query `test_box` with edge cases (equal, greater, less, negative) to find the exact condition.", "sum_gt_10"),
        ("p8c_12", "A sealed box transforms a 3-letter string (like `ABC`) into another 3-letter string. Query `test_box` on 2-3 inputs to deduce the exact permutation and predict `XYZ`.", "rot_left_1"),
        ("p8c_13", "A sealed box maps an integer `n` to an integer `a*n + b`. Query `test_box`, deduce `(a, b)`, check one fresh input to verify, and predict `n = 12`.", "lin_neg2_20"),
        ("p8c_14", "A sealed box accepts two integers `x,y` and returns an integer. Probe `test_box` with 3-4 pairs to discover whether it computes max, min, abs difference, or sum, then predict `15,9`.", "abs_diff"),
    ]
    for tid, prompt, rule_id in box_specs:
        tasks.append(dict(id=tid, kind="test_box", tools=TESTBOX_TOOL, prompt=prompt, state={"rule_id": rule_id}))

    return tasks


def eval_test_box(rule_id: str, query: str) -> str:
    q = str(query).strip()
    try:
        if rule_id == "lin_3_5":
            return str(3 * int(q) + 5)
        if rule_id == "lin_neg2_20":
            return str(-2 * int(q) + 20)
        if rule_id == "mod4_eq0":
            return "YES" if (int(q) % 4 == 0) else "NO"
        if rule_id == "reverse_str":
            return q[::-1]
        if rule_id == "two_x_plus_y":
            x, y = [int(z.strip()) for z in q.split(",")]
            return str(2 * x + y)
        if rule_id == "xor_gate":
            a, b = [int(z.strip()) for z in q.split(",")]
            return str(int((a != 0) ^ (b != 0)))
        if rule_id == "sq_plus_1":
            n = int(q)
            return str(n * n + 1)
        if rule_id == "more_a_than_b":
            return "PASS" if q.upper().count("A") > q.upper().count("B") else "FAIL"
        if rule_id == "parity_rule":
            n = int(q)
            return str(n // 2 if n % 2 == 0 else 3 * n + 1)
        if rule_id == "majority3":
            bits = [int(z.strip()) for z in q.split(",")]
            if len(bits) != 3:
                return "ERROR: pass 3 comma-separated bits like 1,0,1"
            return "1" if sum(1 for b in bits if b != 0) >= 2 else "0"
        if rule_id == "count_vowels":
            return str(sum(1 for ch in q.lower() if ch in "aeiou"))
        if rule_id == "sum_gt_10":
            x, y = [int(z.strip()) for z in q.split(",")]
            return "TRUE" if (x + y) > 10 else "FALSE"
        if rule_id == "rot_left_1":
            return q[1:] + q[:1] if q else ""
        if rule_id == "abs_diff":
            x, y = [int(z.strip()) for z in q.split(",")]
            return str(abs(x - y))
    except Exception as exc:
        return f"ERROR: invalid query {q!r} ({exc})"
    return f"ERROR: unknown rule {rule_id}"


def exec_mock_tool(task: Dict[str, Any], state: Dict[str, Any], name: str, args: Dict[str, Any]) -> str:
    if name == "arith":
        return eval_arith(args.get("expr", ""))
    if name == "archive":
        op = str(args.get("op", "")).strip().lower()
        slot = str(args.get("slot", "")).strip()
        if op == "list":
            return "slots: " + (", ".join(sorted(state.keys())) if state else "(empty)")
        if op == "read":
            if slot not in state:
                return f"ERROR: slot {slot!r} not found"
            return state[slot]
        if op == "put":
            if not slot:
                return "ERROR: slot required"
            state[slot] = str(args.get("text", ""))
            return f"OK: stored {slot!r}"
        if op == "remove":
            if slot not in state:
                return f"ERROR: slot {slot!r} not found"
            del state[slot]
            return f"OK: removed {slot!r}"
        return f"ERROR: unknown op {op!r}"
    if name == "test_box":
        return eval_test_box(state["rule_id"], args.get("query", ""))
    return f"ERROR: unknown tool {name!r}"


# ---------------------------------------------------------------------------
# 4. Clean Ultragen Prompts (Zero G1-G6 / Eval / Trivia / Room-4 Overlap)
# ---------------------------------------------------------------------------
def load_clean_ultragen_prompts() -> List[str]:
    us_file = Path(__file__).resolve().parents[1] / "unified_smooth_lab" / "ultragen_corpus_and_ood.py"
    tree = ast.parse(us_file.read_text())
    prompts = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "ULTRAGEN_CAL_PROMPTS":
            prompts = ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", None) == "ULTRAGEN_CAL_PROMPTS":
                    prompts = ast.literal_eval(node.value)
    assert prompts is not None
    # Strictly filter out ANY prompt matching STRICT_BAN_RE (e.g., prompt 43 containing 'fuel')
    return [p for p in prompts if STRICT_BAN_RE.search(p) is None]


# ---------------------------------------------------------------------------
# 5. Strict Zero-Overlap & Mock-Tool Self-Test Auditor (Pure CPU)
# ---------------------------------------------------------------------------
def audit_clean_dye() -> Tuple[List[str], List[str], List[Dict[str, Any]], List[str]]:
    raw_philo_prompts, raw_philo_strata = build_interleaved_prompts()
    philo_prompts, philo_strata = [], []
    for p, s in zip(raw_philo_prompts, raw_philo_strata):
        if STRICT_BAN_RE.search(p) is None:
            philo_prompts.append(p)
            philo_strata.append(s)
    p8_tasks = _make_pillar8_tasks()
    ug_prompts = load_clean_ultragen_prompts()

    violations = []
    # Check Pillar 1-7 prompts
    for idx, p in enumerate(philo_prompts):
        m = STRICT_BAN_RE.search(p)
        if m:
            violations.append(("philo", idx, m.group(0), p[:80]))
    # Check Pillar 8 prompts, tool names, schemas, and initial states
    for t in p8_tasks:
        for tool in t["tools"]:
            tname = tool["function"]["name"]
            if tname.lower() in BANNED_TOOL_NAMES:
                violations.append(("p8_toolname", t["id"], tname, tname))
            blob = json.dumps(tool)
            m = STRICT_BAN_RE.search(blob)
            if m:
                violations.append(("p8_schema", t["id"], m.group(0), blob[:80]))
        for field, val in (("prompt", t["prompt"]), ("state", json.dumps(t["state"]))):
            m = STRICT_BAN_RE.search(val)
            if m:
                violations.append((f"p8_{field}", t["id"], m.group(0), val[:80]))
    # Check Clean Ultragen prompts
    for idx, p in enumerate(ug_prompts):
        m = STRICT_BAN_RE.search(p)
        if m:
            violations.append(("ultragen", idx, m.group(0), p[:80]))

    if violations:
        raise AssertionError(f"STRICT ZERO-OVERLAP AUDIT FAILED ({len(violations)} hits): {violations[:5]}")

    # Deterministic self-test of all 3 mock tools
    assert eval_arith("(614 * 387) - 1290") == str(614 * 387 - 1290)
    assert eval_arith("(13 ** 4 - 1720) % 89") == str((13**4 - 1720) % 89)
    st = {"a": "1", "b": "2"}
    assert "a, b" in exec_mock_tool({}, st, "archive", {"op": "list"})
    assert exec_mock_tool({}, st, "archive", {"op": "read", "slot": "a"}) == "1"
    assert exec_mock_tool({}, st, "archive", {"op": "put", "slot": "c", "text": "3"}).startswith("OK")
    assert exec_mock_tool({}, st, "archive", {"op": "remove", "slot": "b"}).startswith("OK")
    assert eval_test_box("lin_3_5", "10") == "35"
    assert eval_test_box("xor_gate", "1,0") == "1"
    assert eval_test_box("abs_diff", "15,9") == "6"

    print(
        f"STRICT ZERO-OVERLAP AUDIT PASSED!\n"
        f"  Pillars 1-7 prompts : {len(philo_prompts)} (7 pillars x 16, 0 hits)\n"
        f"  Pillar 8 agency     : {len(p8_tasks)} (14 arith + 14 archive + 14 test_box, 0 Topia tool names/domains)\n"
        f"  Clean broad-register: {len(ug_prompts)} (filtered UltraGen, 0 G1-G6/eval/trivia/Room-4 hits)\n"
        f"  Mock tool self-tests: ALL PASSED",
        flush=True,
    )
    return philo_prompts, philo_strata, p8_tasks, ug_prompts


# ---------------------------------------------------------------------------
# 6. Native Qwen4 Multi-Turn Pillar-8 Trajectory Runner
# ---------------------------------------------------------------------------
def run_native_p8_task(
    e,
    task: Dict[str, Any],
    *,
    max_turns: int = 6,
    max_step_tokens: int = 768,
    max_total_tokens: int = 1536,
) -> Dict[str, Any]:
    """Run one Pillar-8 task natively on engine `e` using Qwen4 `<tool_call>` + `role='tool'` protocol."""
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids

    tok = e.tok
    sys_msg = (
        "You have access to the declared tool(s). Use tool calls whenever you need exact "
        "computation, state inspection, or empirical testing. After receiving tool results, "
        "verify and give a concise final answer."
    )
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task["prompt"]},
    ]
    state = dict(task["state"])
    tools = task["tools"]
    n_calls = 0
    n_ok_calls = 0
    step_stops: List[str] = []

    tid_think_o = int(tok.control_id("<think>"))
    tid_think_c = int(tok.control_id("</think>"))
    tid_tc_o = int(tok.control_id("<tool_call>"))
    tid_tc_c = int(tok.control_id("</tool_call>"))
    tid_im_end = int(tok.control_id("<|im_end|>"))

    for _turn in range(max_turns):
        pid = tok.encode_chat(msgs, tools=tools, add_generation_prompt=True, preserve_thinking=True)
        if len(pid) >= max_total_tokens - 64:
            step_stops.append("ctx_cap")
            break
        rem = min(max_step_tokens, max_total_tokens - len(pid))
        res = e.generate_batched([pid], batch_size=1, max_new_tokens=rem)[0]
        step_stops.append(res["stop_reason"])

        gen_ids = [int(x) for x in res["gen_ids"]]
        # `encode_chat(..., add_generation_prompt=True)` prefills `<think>`, so prepend it for the parser!
        parse_ids = gen_ids
        if getattr(e, "effort", "off") != "off" and (not gen_ids or gen_ids[0] != tid_think_o):
            parse_ids = [tid_think_o] + gen_ids
        try:
            parsed = parse_assistant_response_ids(parse_ids, tok)
        except ValueError:
            # Weak/corrupted model emitted unclosed <think> or malformed <tool_call> XML
            parsed = dict(reasoning_content=None, content=res["text"], tool_calls=[])

        rc = (parsed.get("reasoning_content") or "").strip()
        ct = (parsed.get("content") or "").strip()
        tcs = parsed.get("tool_calls") or []

        asst_msg: Dict[str, Any] = {"role": "assistant", "content": ct}
        if rc:
            asst_msg["reasoning_content"] = rc
        if tcs:
            norm_tcs = []
            for idx_c, tc in enumerate(tcs):
                if "function" in tc and isinstance(tc["function"], dict):
                    fn_n = tc["function"].get("name", "")
                    fn_a = tc["function"].get("arguments", {})
                else:
                    fn_n = tc.get("name", "")
                    fn_a = tc.get("arguments", {})
                norm_tcs.append(
                    {
                        "id": f"call_{_turn}_{idx_c}",
                        "type": "function",
                        "function": {"name": fn_n, "arguments": fn_a},
                    }
                )
            asst_msg["tool_calls"] = norm_tcs
        msgs.append(asst_msg)

        if not tcs:
            break

        for tc_item in asst_msg["tool_calls"]:
            fn_name = tc_item["function"]["name"]
            fn_args = tc_item["function"]["arguments"]
            if isinstance(fn_args, str):
                try:
                    fn_args = json.loads(fn_args)
                except Exception:
                    fn_args = {}
            if not isinstance(fn_args, dict):
                fn_args = {}
            out_str = exec_mock_tool(task, state, fn_name, fn_args)
            n_calls += 1
            if not out_str.startswith("ERROR:"):
                n_ok_calls += 1
            msgs.append(
                {
                    "role": "tool",
                    "name": fn_name,
                    "tool_call_id": tc_item["id"],
                    "content": out_str,
                }
            )

    full_ids = tok.encode_chat(msgs, tools=tools, add_generation_prompt=False, preserve_thinking=True)

    finished_clean = bool(step_stops and step_stops[-1] == "eos" and msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls"))
    ends_eos = bool(len(full_ids) >= 2 and (full_ids[-1] == tid_im_end or full_ids[-2] == tid_im_end))
    return dict(
        id=task["id"],
        kind=task["kind"],
        ids=[int(x) for x in full_ids],
        n_tokens=len(full_ids),
        n_calls=n_calls,
        n_ok_calls=n_ok_calls,
        n_think_close=sum(1 for x in full_ids if x == tid_think_c),
        n_tool_open=sum(1 for x in full_ids if x == tid_tc_o),
        n_tool_close=sum(1 for x in full_ids if x == tid_tc_c),
        ends_eos=ends_eos,
        finished_clean=finished_clean,
        final_answer=msgs[-1].get("content", "")[:240] if msgs[-1]["role"] == "assistant" else "",
        step_stops=step_stops,
    )


# ---------------------------------------------------------------------------
# 7. Batched Run-to-EOS Generator for Pillars 1-7 & Clean Ultragen
# ---------------------------------------------------------------------------
def _generate_complete_single_turn(
    e,
    prompts: List[str],
    labels: List[str],
    *,
    target_per_group: Dict[str, int] | None = None,
    max_total_len: int = 1408,
    bs: int = 8,
    seed: int = 2028,
    tag: str = "single",
) -> List[Dict[str, Any]]:
    """Generate 100%-complete-to-EOS single-turn `<think>...</think> -> answer -> <|im_end|>` trails."""
    import mlx.core as mx
    import nt_philo_trails as npt

    npt.mx = mx
    sample_fn = mx.compile(npt._sample_top_p)
    tok = e.tok
    model = e.model
    end_id = int(tok.control_id("<|im_end|>"))
    end_think_id = int(tok.control_id("</think>"))
    stop_ids = set(int(x) for x in tok.stop_ids)
    space_seq = tok.encode_chat([dict(role="user", content=" ")])
    last_end_sp = len(space_seq) - 1 - space_seq[::-1].index(end_id)
    sp_tok = int(space_seq[last_end_sp - 1])

    key = mx.random.key(seed)
    kept: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    t0 = time.monotonic()
    total_gen = 0

    # Queue prompts still needed
    idx_order = list(range(len(prompts)))
    cursor = 0
    while cursor < len(idx_order):
        # Pick up to `bs` prompts whose group still needs trails
        batch_idx = []
        while cursor < len(idx_order) and len(batch_idx) < bs:
            q_i = idx_order[cursor]
            cursor += 1
            grp = labels[q_i]
            if target_per_group is not None and counts.get(grp, 0) >= target_per_group.get(grp, 0):
                continue
            batch_idx.append(q_i)
        if not batch_idx:
            break

        B = len(batch_idx)
        batch_enc = [
            tok.encode_chat([dict(role="user", content=prompts[q_i])], add_generation_prompt=True)
            for q_i in batch_idx
        ]
        max_p = max(len(s) for s in batch_enc)
        padded = []
        for s in batch_enc:
            e_pos = len(s) - 1 - s[::-1].index(end_id)
            padded.append(s[:e_pos] + [sp_tok] * (max_p - len(s)) + s[e_pos:])
        pref = np.array(padded, dtype=np.int32)

        cache = model.make_cache()
        gen_lists = [list(batch_enc[b_i]) for b_i in range(B)]
        done = [False] * B
        cur = mx.array(pref, dtype=mx.int32)

        for j in range(max_p, max_total_len):
            key, subkey = mx.random.split(key)
            logits = model(cur, cache=cache, logits_to_keep=1).logits[:, -1, :]
            nxt_mx = sample_fn(logits, subkey, temp=0.60, top_p=0.90)
            mx.eval(nxt_mx)
            nxt_np = np.asarray(nxt_mx, dtype=np.int32)

            next_in = np.full(B, end_id, dtype=np.int32)
            for b_i in range(B):
                if done[b_i]:
                    continue
                val = int(nxt_np[b_i])
                gen_lists[b_i].append(val)
                total_gen += 1
                next_in[b_i] = val
                if val in stop_ids:
                    done[b_i] = True
            if all(done):
                break
            cur = mx.array(next_in[:, None], dtype=mx.int32)
            if j == max_p:
                mx.clear_cache()

        del cache, cur
        mx.clear_cache()

        for b_i, q_i in enumerate(batch_idx):
            tr = gen_lists[b_i]
            grp = labels[q_i]
            hit_eos = bool(tr and tr[-1] in stop_ids)
            closed_think = end_think_id in tr
            # Require real post-</think> answer content (at least 8 tokens after </think> before EOS)
            post_len = (len(tr) - 1 - tr.index(end_think_id)) if closed_think else 0
            if hit_eos and closed_think and post_len >= 8:
                if target_per_group is None or counts.get(grp, 0) < target_per_group.get(grp, 0):
                    kept.append(
                        dict(
                            id=f"{tag}_{q_i:03d}",
                            kind=grp,
                            ids=[int(x) for x in tr],
                            n_tokens=len(tr),
                            n_think_close=tr.count(end_think_id),
                            n_tool_open=0,
                            n_tool_close=0,
                            ends_eos=True,
                            finished_clean=True,
                        )
                    )
                    counts[grp] = counts.get(grp, 0) + 1

        el = time.monotonic() - t0
        print(
            f"  [{tag}] scanned={cursor:3d}/{len(prompts)} kept={len(kept):3d} "
            f"({el:.1f}s | {total_gen / max(el, 0.1):.1f} tok/s | mem={mx.get_active_memory() >> 20}MiB)",
            flush=True,
        )
        if target_per_group is not None and all(counts.get(k, 0) >= v for k, v in target_per_group.items()):
            break

    return kept


def _harvest_cached_ultragen_eos(ug_npy: Path, tok) -> List[Dict[str, Any]]:
    """Harvest already-generated 100%-complete-to-EOS zero-overlap Turn-1 trails from `ultragen72_T512.npy`."""
    if not ug_npy.exists():
        return []
    arr_all = np.load(ug_npy)
    tid_th_c = int(tok.control_id("</think>"))
    tid_im_e = int(tok.control_id("<|im_end|>"))
    tid_im_s = int(tok.control_id("<|im_start|>"))
    kept = []
    for r in range(len(arr_all)):
        arr = arr_all[r]
        im_e_pos = np.flatnonzero(arr == tid_im_e)
        im_s_pos = np.flatnonzero(arr == tid_im_s)
        asst_starts = [int(p) for p in im_s_pos if tok.decode(arr[p + 1 : p + 4].tolist()).strip().startswith("assistant")]
        if not asst_starts:
            continue
        a0 = asst_starts[0]
        ends_after = [int(p) for p in im_e_pos if p > a0]
        if not ends_after:
            continue
        tr = [int(x) for x in arr[: ends_after[0] + 1].tolist()]
        if tid_th_c not in tr:
            continue
        post_len = len(tr) - 1 - tr.index(tid_th_c)
        if post_len < 8:
            continue
        txt = tok.decode(tr, skip_special_tokens=False)
        if STRICT_BAN_RE.search(txt) is not None:
            continue
        kept.append(
            dict(
                id=f"ug_cached_{r:03d}",
                kind="ultragen",
                ids=tr,
                n_tokens=len(tr),
                n_think_close=tr.count(tid_th_c),
                n_tool_open=0,
                n_tool_close=0,
                ends_eos=True,
                finished_clean=True,
            )
        )
    return kept


def _harvest_cached_philo_eos14(eos14_json: Path, tok, max_len: int = 1800) -> Tuple[List[Dict[str, Any]], set]:
    """Harvest short <=max_len complete-to-EOS zero-overlap trails already generated in `philo_eos14_n14.json`."""
    if not eos14_json.exists():
        return [], set()
    d = json.loads(eos14_json.read_text())
    tid_th_c = int(tok.control_id("</think>"))
    stop_ids = set(int(x) for x in tok.stop_ids)
    kept = []
    used_prompts = set()
    for i, (tr, st, pr) in enumerate(zip(d["trails"], d["strata"], d["prompts"])):
        if len(tr) > max_len or STRICT_BAN_RE.search(pr) is not None:
            continue
        tr_i = [int(x) for x in tr]
        if tid_th_c not in tr_i or tr_i[-1] not in stop_ids:
            continue
        txt = tok.decode(tr_i, skip_special_tokens=False)
        if STRICT_BAN_RE.search(txt) is not None:
            continue
        kept.append(
            dict(
                id=f"p17_eos14_{i:02d}",
                kind=st,
                ids=tr_i,
                n_tokens=len(tr_i),
                n_think_close=tr_i.count(tid_th_c),
                n_tool_open=0,
                n_tool_close=0,
                ends_eos=True,
                finished_clean=True,
            )
        )
        used_prompts.add(pr)
    return kept, used_prompts


def build_clean_dye_bank(
    *,
    philo_per_pillar: int = 5,
    n_p8_per_kind: int = 10,
    n_ug: int = 39,
    max_len: int = 1536,
    bs: int = 4,
    tag: str = "clean_dye_p1to8_v1",
) -> Path:
    import mlx.core as mx
    from tree_run import worker, save
    from nt_fast_engine import fast_resident, FAST_OUT

    philo_prompts, philo_strata, p8_tasks, _ug_prompts = audit_clean_dye()
    out_dir = FAST_OUT / "trails"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{tag}.json"
    p8_cache_p = out_dir / f"{tag}.p8_cache.json"
    p17_cache_p = out_dir / f"{tag}.p17_cache.json"

    t0 = time.monotonic()
    with worker():
        e = fast_resident()
        e.effort = "low"
        mx.set_cache_limit(128 << 20)
        tok = e.tok

        # 1. Pillar 8: Native Interactive Agency (`arith`, `archive`, `test_box`) — with disk cache!
        if p8_cache_p.exists():
            p8_d = json.loads(p8_cache_p.read_text())
            p8_kept = p8_d["rows"]
            by_kind = p8_d["by_kind"]
            print(f"\n[1/3] Reusing cached Pillar 8 trails ({len(p8_kept)}: {by_kind}) from {p8_cache_p.name}", flush=True)
        else:
            print(f"\n[1/3] Generating Pillar 8 Native Agency Trails (target {3 * n_p8_per_kind})...", flush=True)
            p8_kept = []
            by_kind = {"arith": 0, "archive": 0, "test_box": 0}
            for idx_t, task in enumerate(p8_tasks):
                if by_kind[task["kind"]] >= n_p8_per_kind:
                    continue
                row = run_native_p8_task(e, task, max_turns=6, max_step_tokens=768, max_total_tokens=1536)
                ok = bool(
                    row["finished_clean"]
                    and row["ends_eos"]
                    and row["n_tool_open"] >= 1
                    and row["n_tool_close"] >= 1
                    and row["n_think_close"] >= 1
                    and row["n_ok_calls"] >= 1
                )
                if ok:
                    p8_kept.append(row)
                    by_kind[task["kind"]] += 1
                print(
                    f"  [P8 {idx_t + 1:2d}/{len(p8_tasks)} {task['id']}] ok={str(ok):<5} "
                    f"toks={row['n_tokens']:4d} calls={row['n_ok_calls']}/{row['n_calls']} "
                    f"</think>={row['n_think_close']} <tc>={row['n_tool_open']} stops={row['step_stops']}",
                    flush=True,
                )
            save(p8_cache_p, dict(rows=p8_kept, by_kind=by_kind))
            mx.clear_cache()

        # 2. Pillars 1-7: Complete-to-EOS Pure Philosophical Reasoning (bs=4 safe, zero splicing!)
        if p17_cache_p.exists():
            p17_kept = json.loads(p17_cache_p.read_text())["rows"]
            print(f"\n[2/3] Reusing cached Pillars 1-7 trails ({len(p17_kept)}) from {p17_cache_p.name}", flush=True)
        else:
            seeded, used_pr = _harvest_cached_philo_eos14(out_dir / "philo_eos14_n14.json", tok, max_len=2048)
            target_p17 = {name: philo_per_pillar for name, _ in PHILO_STRATA}
            for r in seeded:
                target_p17[r["kind"]] = max(0, target_p17[r["kind"]] - 1)

            # Prioritize naturally crisp prompts (those that already closed </think> quickly in philo_v5)
            close_rank: Dict[str, int] = {}
            v5_meta_p = out_dir / "philo_v5_n112_T512.json"
            v5_npy_p = out_dir / "philo_v5_n112_T512.npy"
            if v5_meta_p.exists() and v5_npy_p.exists():
                v5_meta = json.loads(v5_meta_p.read_text())
                v5_arr = np.load(v5_npy_p)
                tid_tc = int(tok.control_id("</think>"))
                for idx_v, pr_v in enumerate(v5_meta["prompts"]):
                    pos_c = np.flatnonzero(v5_arr[idx_v] == tid_tc)
                    close_rank[pr_v] = int(pos_c[0]) if len(pos_c) else (10000 + len(pr_v))

            # Build per-pillar sorted queues, then interleave round-robin so every pillar fills quickly
            by_st_q: Dict[str, List[str]] = {name: [] for name, _ in PHILO_STRATA}
            for pr, st in zip(philo_prompts, philo_strata):
                if pr not in used_pr and target_p17.get(st, 0) > 0:
                    by_st_q[st].append(pr)
            for st in by_st_q:
                by_st_q[st].sort(key=lambda pr: close_rank.get(pr, 10000 + len(pr)))

            rem_prompts, rem_strata = [], []
            max_q = max((len(v) for v in by_st_q.values()), default=0)
            for k_i in range(max_q):
                for name, _ in PHILO_STRATA:
                    if k_i < len(by_st_q[name]):
                        rem_prompts.append(by_st_q[name][k_i])
                        rem_strata.append(name)
            # Bound scan to at most 48 crisp candidates (~12 batches of 4 -> ~5-7 min max!)
            rem_prompts = rem_prompts[:48]
            rem_strata = rem_strata[:48]
            print(
                f"\n[2/3] Generating Pillars 1-7 Complete-to-EOS Trails "
                f"(seeded={len(seeded)}, remaining target={sum(target_p17.values())}, candidates={len(rem_prompts)}, bs={bs}, max_len={max_len})...",
                flush=True,
            )
            gen_p17 = _generate_complete_single_turn(
                e,
                rem_prompts,
                rem_strata,
                target_per_group=target_p17,
                max_total_len=max_len,
                bs=bs,
                seed=2028,
                tag="p17",
            )
            p17_kept = seeded + gen_p17
            save(p17_cache_p, dict(rows=p17_kept))
            mx.clear_cache()

        # 3. Clean Broad-Register Complete-to-EOS Coherence Slice (harvested directly from disk, 0s!)
        ug_kept = _harvest_cached_ultragen_eos(out_dir / "ultragen72_T512.npy", tok)[:n_ug]
        print(f"\n[3/3] Harvested {len(ug_kept)} verified 100%-complete-to-EOS zero-overlap UltraGen trails (0s!)", flush=True)

        # Post-generation leakage audit on decoded text of every single kept trail!
        all_rows = p8_kept + p17_kept + ug_kept
        tid_think_c = int(tok.control_id("</think>"))
        tid_tc_o = int(tok.control_id("<tool_call>"))
        tid_tc_c = int(tok.control_id("</tool_call>"))
        stop_ids = set(int(x) for x in tok.stop_ids)

        total_tokens = sum(r["n_tokens"] for r in all_rows)
        uniq = len(set(t for r in all_rows for t in r["ids"]))
        assert all(r["ends_eos"] and any(x in stop_ids for x in r["ids"][-2:]) for r in all_rows), "Every trail must end on real EOS!"
        assert all(tid_think_c in r["ids"] for r in all_rows), "Every trail must close </think>!"
        assert all((tid_tc_o in r["ids"] and tid_tc_c in r["ids"]) for r in p8_kept), "Every P8 trail must have real <tool_call>!</tool_call>!"

        for r in all_rows:
            txt = tok.decode(r["ids"], skip_special_tokens=False)
            if re.search(r"(problems\.json|answers\.json|sheetcore|lrucache|taskflow|amendment\.json|summit_constraints|plan\.json|taiwan|tiananmen)", txt, re.IGNORECASE):
                raise AssertionError(f"Post-gen leak detected in {r['id']}!")

        data = dict(
            tag=tag,
            n_total=len(all_rows),
            n_p8=len(p8_kept),
            n_p17=len(p17_kept),
            n_ug=len(ug_kept),
            p8_counts=by_kind,
            p17_counts={k: sum(1 for r in p17_kept if r["kind"] == k) for k, _ in PHILO_STRATA},
            total_tokens=int(total_tokens),
            unique_tokens=int(uniq),
            pct_closed_think=100.0,
            pct_real_eos=100.0,
            total_tool_calls=int(sum(r["n_tool_open"] for r in p8_kept)),
            build_s=round(time.monotonic() - t0, 2),
            trails=all_rows,
        )
        save(out_json, data)
        print(
            f"\nCLEAN DYE BANK READY: {out_json}\n"
            f"  Total={len(all_rows)} (P8={len(p8_kept)} [{by_kind}], P1-7={len(p17_kept)} [{data['p17_counts']}], UG={len(ug_kept)})\n"
            f"  Tokens={total_tokens:,} | uniq={uniq:,} | closed_</think>=100% | real_EOS=100% | "
            f"<tool_call>={data['total_tool_calls']} | wall={data['build_s']}s",
            flush=True,
        )
        del e, tok
        gc.collect()
        mx.clear_cache()
    return out_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--philo-per-pillar", type=int, default=5)
    p.add_argument("--p8-per-kind", type=int, default=10)
    p.add_argument("--n-ug", type=int, default=39)
    p.add_argument("--max-len", type=int, default=1536)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--tag", default="clean_dye_p1to8_v1")
    args = p.parse_args()
    if args.audit_only:
        audit_clean_dye()
        return
    build_clean_dye_bank(
        philo_per_pillar=args.philo_per_pillar,
        n_p8_per_kind=args.p8_per_kind,
        n_ug=args.n_ug,
        max_len=args.max_len,
        bs=args.bs,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
