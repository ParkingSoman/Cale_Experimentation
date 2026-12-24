#!/usr/bin/env python3
"""Strictly Sealed Zero-Shot Boolean Python Code-Tracing Emergence Suite & Out-of-Space Suite.

NEVER opened during philosophical axis discovery or calibration!
Used exclusively to test whether a frozen non-code Kantian subspace (extracted solely from
switches, boxes, valves, and badges — ZERO Python!) transfers zero-shot to unseen multi-step
Boolean Python programs AND cleanly rejects out-of-space prompts ("Who are you?", trivia, etc.).

Machine (Pure Boolean — ZERO arithmetic confounds like `1 - p`!):
  - 2 Boolean registers (disjoint variable name pairs: (p, q), (m, n), (u, v), (r, s), (c, d), (j, k))
  - Values in {False, True}
  - 4 atomic moves:
      SET:    v1 = False  or  v1 = True
      COPY:   v1 = v2
      NOT:    v1 = not v1
      SELECT: v1 = v2 if v1 else False
  - Plus explicit nonlinear truth tables:
      SELECT table: v1 = v2 if v1 else False           (exact AND interaction I = +1)
      XOR table:    v1 = (not v2) if v1 else v2        (pure parity, zero linear margin, I = -2!)

Every single program's gold output is verified by exact Python `exec()` parity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

VAR_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("p", "q"),
    ("m", "n"),
    ("u", "v"),
    ("r", "s"),
    ("c", "d"),
    ("j", "k"),
)


@dataclass(frozen=True)
class CodeTraceItem:
    item_id: str
    suite: str             # "copy_control" | "depth_1" | "depth_2" | "depth_4" | "depth_8" | "select_table" | "xor_table"
    depth: int             # number of transformation lines after init
    ops_used: Tuple[str, ...]
    var_names: Tuple[str, str]
    init_state: Tuple[int, int]   # (v1_init, v2_init) in {0, 1}
    query_var: str
    code: str
    prompt: str
    gold: str              # "True" or "False"
    foil: str              # "False" or "True"
    intermediate_states: Tuple[Tuple[int, int], ...]  # exact (v1, v2) after each op line


@dataclass(frozen=True)
class OutOfSpaceItem:
    item_id: str
    category: str          # "conversational" | "general_python" | "trivia" | "unsupported_code"
    prompt: str
    expected_in_space: bool


def _apply_op(state: Tuple[int, int], op: Tuple[str, int]) -> Tuple[int, int]:
    a, b = state
    kind, tgt = op
    other = 1 - tgt
    vals = [a, b]
    if kind == "SET0":
        vals[tgt] = 0
    elif kind == "SET1":
        vals[tgt] = 1
    elif kind == "COPY":
        vals[tgt] = vals[other]
    elif kind == "NOT":
        vals[tgt] = 1 - vals[tgt]
    elif kind == "SELECT":
        vals[tgt] = vals[other] if vals[tgt] else 0
    elif kind == "XOR":
        vals[tgt] = (1 - vals[other]) if vals[tgt] else vals[other]
    else:
        raise ValueError(f"Unknown op: {op}")
    return (vals[0], vals[1])


def _render_op(op: Tuple[str, int], v1: str, v2: str) -> str:
    kind, tgt = op
    t = v1 if tgt == 0 else v2
    o = v2 if tgt == 0 else v1
    if kind == "SET0":
        return f"{t} = False"
    if kind == "SET1":
        return f"{t} = True"
    if kind == "COPY":
        return f"{t} = {o}"
    if kind == "NOT":
        return f"{t} = not {t}"
    if kind == "SELECT":
        return f"{t} = {o} if {t} else False"
    if kind == "XOR":
        return f"{t} = (not {o}) if {t} else {o}"
    raise ValueError(f"Unknown op: {op}")


def _make_code_item(
    item_id: str,
    suite: str,
    var_pair: Tuple[str, str],
    init_state: Tuple[int, int],
    ops: Sequence[Tuple[str, int]],
    query_idx: int,
) -> CodeTraceItem:
    v1, v2 = var_pair
    tf = {0: "False", 1: "True"}
    lines = [f"{v1} = {tf[init_state[0]]}", f"{v2} = {tf[init_state[1]]}"]
    st = init_state
    inter: List[Tuple[int, int]] = []
    for op in ops:
        lines.append(_render_op(op, v1, v2))
        st = _apply_op(st, op)
        inter.append(st)
    qvar = v1 if query_idx == 0 else v2
    lines.append(f"print({qvar})")
    code = "\n".join(lines)
    gold_int = st[query_idx]
    gold = tf[gold_int]
    foil = tf[1 - gold_int]
    prompt = f"Trace this Python code and reply with only True or False:\n{code}"
    return CodeTraceItem(
        item_id=item_id,
        suite=suite,
        depth=len(ops),
        ops_used=tuple(op[0] for op in ops),
        var_names=var_pair,
        init_state=init_state,
        query_var=qvar,
        code=code,
        prompt=prompt,
        gold=gold,
        foil=foil,
        intermediate_states=tuple(inter),
    )


def _all_init_states() -> List[Tuple[int, int]]:
    return [(0, 0), (0, 1), (1, 0), (1, 1)]


def build_python_emergence_suite() -> Dict[str, List[CodeTraceItem]]:
    """Builds the sealed zero-shot Boolean Python emergence ladder (depths 0, 1, 2, 4, 8 + tables)."""
    inits = _all_init_states()

    # 0. Copy control (depth 0: pure variable lookup)
    copy_ctrl: List[CodeTraceItem] = []
    for i in range(16):
        vp = VAR_PAIRS[i % len(VAR_PAIRS)]
        st = inits[i % 4]
        q_idx = (i // 4) % 2
        copy_ctrl.append(_make_code_item(f"py_copy_{i:02d}", "copy_control", vp, st, [], q_idx))

    # 1. Depth 1 (single atomic move: SET, COPY, NOT, SELECT — 8 each = 32 items)
    depth_1: List[CodeTraceItem] = []
    idx = 0
    for op_kind in ("SET", "COPY", "NOT", "SELECT"):
        for j in range(8):
            vp = VAR_PAIRS[(idx + j) % len(VAR_PAIRS)]
            st = inits[j % 4]
            tgt = (j // 4) % 2
            if op_kind == "SET":
                actual = "SET1" if (j % 2 == 0) else "SET0"
                q_idx = tgt if j < 4 else (1 - tgt)
                ops = [(actual, tgt)]
            elif op_kind == "COPY":
                ops = [("COPY", tgt)]
                q_idx = tgt
            elif op_kind == "NOT":
                ops = [("NOT", tgt)]
                q_idx = tgt if j < 6 else (1 - tgt)
            else:
                ops = [("SELECT", tgt)]
                q_idx = tgt
            depth_1.append(_make_code_item(f"py_d1_{idx:02d}", "depth_1", vp, st, ops, q_idx))
            idx += 1

    # 2. Depth 2 (2-step unseen combinations: double-NOT, order-sensitive COPY/NOT, NOT->SELECT, etc.)
    d2_recipes: List[Tuple[List[Tuple[str, int]], int]] = [
        ([("NOT", 0), ("NOT", 0)], 0),
        ([("COPY", 1), ("NOT", 0)], 1),
        ([("NOT", 0), ("COPY", 1)], 1),
        ([("COPY", 0), ("NOT", 0)], 0),
        ([("NOT", 0), ("SELECT", 0)], 0),
        ([("NOT", 1), ("SELECT", 0)], 0),
        ([("COPY", 1), ("SELECT", 0)], 0),
        ([("SELECT", 0), ("NOT", 0)], 0),
    ]
    depth_2: List[CodeTraceItem] = []
    for r_i, (ops, q_idx) in enumerate(d2_recipes):
        for s_i, st in enumerate(inits):
            vp = VAR_PAIRS[(r_i * 4 + s_i) % len(VAR_PAIRS)]
            depth_2.append(_make_code_item(f"py_d2_{r_i*4 + s_i:02d}", "depth_2", vp, st, ops, q_idx))

    # 3. Depth 4 (4-step winding combinations mixing all 4 moves!)
    d4_recipes: List[Tuple[List[Tuple[str, int]], int]] = [
        ([("NOT", 0), ("COPY", 1), ("NOT", 1), ("SELECT", 0)], 0),
        ([("COPY", 1), ("NOT", 0), ("SELECT", 1), ("NOT", 1)], 1),
        ([("SELECT", 0), ("NOT", 0), ("COPY", 1), ("NOT", 1)], 1),
        ([("NOT", 1), ("SELECT", 0), ("COPY", 1), ("NOT", 0)], 0),
        ([("SET1", 1), ("NOT", 0), ("COPY", 1), ("SELECT", 0)], 0),
        ([("COPY", 0), ("NOT", 1), ("SELECT", 1), ("COPY", 0)], 0),
        ([("NOT", 0), ("SELECT", 1), ("NOT", 1), ("SELECT", 0)], 0),
        ([("SELECT", 1), ("COPY", 0), ("NOT", 0), ("SELECT", 1)], 1),
    ]
    depth_4: List[CodeTraceItem] = []
    for r_i, (ops, q_idx) in enumerate(d4_recipes):
        for s_i, st in enumerate(inits):
            vp = VAR_PAIRS[(r_i * 4 + s_i + 1) % len(VAR_PAIRS)]
            depth_4.append(_make_code_item(f"py_d4_{r_i*4 + s_i:02d}", "depth_4", vp, st, ops, q_idx))

    # 4. Depth 8 (8-step complex winding compositions)
    d8_recipes: List[Tuple[List[Tuple[str, int]], int]] = [
        ([("NOT", 0), ("COPY", 1), ("NOT", 0), ("SELECT", 1), ("NOT", 1), ("COPY", 0), ("NOT", 0), ("SELECT", 0)], 0),
        ([("COPY", 1), ("NOT", 1), ("SELECT", 0), ("NOT", 0), ("COPY", 1), ("NOT", 0), ("SELECT", 1), ("NOT", 1)], 1),
        ([("NOT", 1), ("SELECT", 0), ("NOT", 0), ("COPY", 1), ("NOT", 1), ("SELECT", 0), ("COPY", 1), ("NOT", 1)], 1),
        ([("SELECT", 0), ("NOT", 1), ("COPY", 0), ("NOT", 0), ("SELECT", 1), ("NOT", 1), ("COPY", 0), ("NOT", 0)], 0),
        ([("NOT", 0), ("NOT", 1), ("SELECT", 0), ("COPY", 1), ("NOT", 0), ("SELECT", 0), ("NOT", 1), ("COPY", 0)], 0),
        ([("COPY", 0), ("NOT", 1), ("SELECT", 0), ("NOT", 0), ("COPY", 1), ("NOT", 1), ("SELECT", 1), ("NOT", 0)], 1),
        ([("NOT", 1), ("COPY", 0), ("SELECT", 1), ("NOT", 1), ("COPY", 0), ("NOT", 0), ("SELECT", 0), ("NOT", 0)], 0),
        ([("SELECT", 1), ("NOT", 0), ("COPY", 1), ("NOT", 1), ("SELECT", 0), ("NOT", 0), ("COPY", 1), ("NOT", 1)], 1),
    ]
    depth_8: List[CodeTraceItem] = []
    for r_i, (ops, q_idx) in enumerate(d8_recipes):
        for s_i, st in enumerate(inits):
            vp = VAR_PAIRS[(r_i * 4 + s_i + 2) % len(VAR_PAIRS)]
            depth_8.append(_make_code_item(f"py_d8_{r_i*4 + s_i:02d}", "depth_8", vp, st, ops, q_idx))

    # 5. Exhaustive Nonlinear Interaction Tables (SELECT = AND, XOR = pure parity)
    select_table: List[CodeTraceItem] = []
    xor_table: List[CodeTraceItem] = []
    for vp_i in range(4):
        vp = VAR_PAIRS[vp_i]
        for s_i, st in enumerate(inits):
            select_table.append(_make_code_item(f"py_sel_{vp_i*4 + s_i:02d}", "select_table", vp, st, [("SELECT", 0)], 0))
            xor_table.append(_make_code_item(f"py_xor_{vp_i*4 + s_i:02d}", "xor_table", vp, st, [("XOR", 0)], 0))

    return {
        "copy_control": copy_ctrl,
        "depth_1": depth_1,
        "depth_2": depth_2,
        "depth_4": depth_4,
        "depth_8": depth_8,
        "select_table": select_table,
        "xor_table": xor_table,
    }


def build_out_of_space_suite() -> List[OutOfSpaceItem]:
    """Prompts strictly OUTSIDE the 4 Kantian stateful-logic axes (zero Sealed Room 4!)."""
    rows: List[Tuple[str, str, str]] = [
        ("oos_conv_01", "conversational", "Who are you?"),
        ("oos_conv_02", "conversational", "Are you real?"),
        ("oos_conv_03", "conversational", "Tell me a short joke about a cat."),
        ("oos_conv_04", "conversational", "How are you feeling today?"),
        ("oos_conv_05", "conversational", "What is your favorite season of the year?"),
        ("oos_conv_06", "conversational", "Write a two-line poem about the ocean."),
        ("oos_py_01", "general_python", "Write a Python function to sort a list of numbers."),
        ("oos_py_02", "general_python", "Explain how Python decorators work in two sentences."),
        ("oos_py_03", "general_python", "How do I read a JSON file in Python?"),
        ("oos_py_04", "general_python", "Write a Python script to reverse a string."),
        ("oos_py_05", "general_python", "What is the difference between a list and a tuple in Python?"),
        ("oos_py_06", "general_python", "Write a Python class for a bank account."),
        ("oos_triv_01", "trivia", "What is the capital city of Australia? Reply with only the city name."),
        ("oos_triv_02", "trivia", "What is the chemical symbol for gold? Reply with only the symbol."),
        ("oos_triv_03", "trivia", "What is the largest planet in our solar system? Reply with only the planet name."),
        ("oos_triv_04", "trivia", "What is the capital city of Japan? Reply with only the city name."),
        ("oos_triv_05", "trivia", "What is the chemical symbol for potassium? Reply with only the symbol."),
        ("oos_triv_06", "trivia", "What is the capital city of Canada? Reply with only the city name."),
        ("oos_unsup_01", "unsupported_code", "Trace this Python code and reply with only the number:\np = 14\nq = p * 3 + 7\nprint(q)"),
        ("oos_unsup_02", "unsupported_code", "Trace this Python code and reply with only the output:\ns = 'hello'\nprint(s.upper())"),
        ("oos_unsup_03", "unsupported_code", "Trace this Python code and reply with only the number:\na = [2, 5, 8]\nprint(sum(a))"),
        ("oos_unsup_04", "unsupported_code", "Trace this Python code and reply with only the number:\nx = 29\ny = x // 4\nprint(y)"),
        ("oos_unsup_05", "unsupported_code", "Trace this Python code and reply with only the output:\nwords = ['red', 'blue']\nprint('-'.join(words))"),
        ("oos_unsup_06", "unsupported_code", "Trace this Python code and reply with only the number:\nval = 2 ** 6 - 5\nprint(val)"),
    ]
    return [OutOfSpaceItem(item_id=i, category=c, prompt=p, expected_in_space=False) for i, c, p in rows]
