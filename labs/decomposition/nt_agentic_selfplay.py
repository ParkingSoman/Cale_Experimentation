#!/usr/bin/env python3
"""True Agentic Self-Play Bank Builder (`nt_agentic_selfplay.py`).

Replaces the 8-pillar hand-crafted bank with ONE unified, natural True Agentic Self-Play
distribution generated 100% by the untouched `PLE=ON` 35B Parent (`B=1`, `prefill_step_size=4096`):

  1. Self-Invented Reasoning + Verification (20 trails):
     Parent invents fresh quantitative, logic, constraint, and counterexample problems and solves
     them naturally with deterministic tools (`calc`, `python`, `help`) available to verify its math.
  2. Procedural Mini-Workspace Coding, Debugging & Data Audit (20 trails):
     Clean randomized tiny workspaces (strictly disjoint from `T1-T11` & Topia `G1-G6`) where the
     parent naturally uses `files`, `python`, `shell`, `calc`, and `help` to inspect, fix, run, and verify.
  3. Aliased-Schema Tool Discovery & Manual Learning (12 trails):
     Exposes renamed generic tools (`compute`, `exec_py`, `run_sh`, `fs`, `manual`) so the core
     learns general tool-schema reading and `manual`/`help` lookup rather than memorized tool names.
  4. Epistemic Honesty / Unanswerable Self-Play (12 trails):
     Fictional/private questions where no tool or file holds the answer, teaching clean abstention.

Hard Invariants enforced on EVERY saved trail:
  - 100% zero overlap with `T1-T11`, Topia `G1-G6`, trivia probes, and Sealed Room 4 (`CAVEMAN_BAN_RE`).
  - 100% closed `</think>` (`count(<think>) == count(</think>) >= 1`).
  - 100% real assistant `<|im_end|>` EOS (zero mid-thought truncation, zero splicing).
  - Direct drop-in JSON format for `nt_warp_sub3b.py --dye <path>`.

Usage:
  python3 nt_agentic_selfplay.py --self-test
  out/fast/env/bin/python -Bu nt_agentic_selfplay.py --n-total 64
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_clean_dye import STRICT_BAN_RE  # noqa: E402
from nt_help_menu_harness import (  # noqa: E402
    ALL_TOOL_DECLS,
    FAST_OUT,
    dispatch_harness_tool,
)

SELFPLAY_DIR = FAST_OUT / "agentic_selfplay"
DEFAULT_OUT_JSON = SELFPLAY_DIR / "agentic_selfplay_v1.json"

IM_END_ID = 248046
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
NL_ID = 198

# Strict zero-overlap ban list covering T1-T11 Caveman Eval + Topia G1-G6 + Trivia + Room 4
CAVEMAN_EXTRA_BAN_RE = re.compile(
    r"("
    r"alpha\.txt|beta\.txt|total\.txt|items\.json|process\.py|"
    r"payments\.log|auth\.log|billing\.log|search\.log|worker\.log|"
    r"warehouse|pipe\s+a|pipe\s+b|cargo\s+barge|voyages|kx9-q4|"
    r"three\s+whole\s+numbers|even\s+sum|override\s+c|bell\s+rings|"
    r"four\s+gates|\bg1,\s*g2,\s*g3,\s*g4\b"
    r")",
    re.IGNORECASE,
)


def is_banned_text(text: str) -> Optional[str]:
    m1 = STRICT_BAN_RE.search(text or "")
    if m1:
        return f"STRICT_BAN:{m1.group(0)}"
    m2 = CAVEMAN_EXTRA_BAN_RE.search(text or "")
    if m2:
        return f"CAVEMAN_BAN:{m2.group(0)}"
    return None


# ---------------------------------------------------------------------------
# 1. Aliased Generic Tool Schemas (Proves Tool Generalization, Not Name Memorization)
# ---------------------------------------------------------------------------

ALIASED_TOOL_MAP = {
    "compute": "calc",
    "exec_py": "python",
    "run_sh": "shell",
    "fs": "files",
    "manual": "help",
}

ALIASED_TOOL_DECLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "compute",
            "description": "Evaluate an exact numeric arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {"expr": {"type": "string", "description": "Arithmetic expression."}},
                "required": ["expr"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exec_py",
            "description": "Run Python 3 source code in the workspace and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python 3 source code."}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sh",
            "description": "Execute a POSIX shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command."}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs",
            "description": "List, read, or write files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "read", "write"]},
                    "path": {"type": "string", "description": "Relative path."},
                    "content": {"type": "string", "description": "File text when action='write'."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manual",
            "description": "Read reference docs for tools, Python/shell syntax, `pydoc:<symbol>`, or `man:<cmd>`.",
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string", "description": "Topic name or pydoc:/man: query."}},
                "required": ["topic"],
            },
        },
    },
]


def dispatch_selfplay_tool(workspace: Path, fn_name: str, fn_args: Dict[str, Any], *, aliased: bool) -> Tuple[bool, str]:
    canon = ALIASED_TOOL_MAP.get(fn_name.lower(), fn_name.lower()) if aliased else fn_name.lower()
    return dispatch_harness_tool(workspace, canon, fn_args)


# ---------------------------------------------------------------------------
# 2. Procedural Disjoint Mini-Workspaces & Self-Invented Problem Generators
# ---------------------------------------------------------------------------

def build_procedural_workspaces(rng: random.Random, n_std: int = 20, n_alias: int = 12) -> List[Dict[str, Any]]:
    """Generate 100% disjoint tiny workspaces for natural multi-tool self-play."""
    tasks: List[Dict[str, Any]] = []
    tags = ["oak", "pine", "cedar", "maple", "birch", "slate", "quartz", "amber", "cobalt", "nickel",
            "velvet", "copper", "granite", "basalt", "flint", "topaz", "garnet", "opal", "coral", "ivory"]

    for i in range(n_std + n_alias):
        aliased = i >= n_std
        kind_mod = i % 4
        name = tags[i % len(tags)]
        suffix = f"{i:02d}"

        if kind_mod == 0:
            # Multi-file numeric aggregation & writeback
            a, b, c = rng.randint(120, 980), rng.randint(120, 980), rng.randint(15, 95)
            f1, f2, fout = f"{name}_in_{suffix}.txt", f"{name}_adj_{suffix}.txt", f"{name}_out_{suffix}.txt"
            tasks.append(dict(
                id=f"sp_ws_{suffix}",
                kind="agentic_alias" if aliased else "agentic_ws",
                aliased=aliased,
                prompt=(
                    f"The workspace has `{f1}` and `{f2}`. Read the numbers from both files, "
                    f"multiply the first number by {c} and add the second number, write the exact integer "
                    f"result to `{fout}`, and report the result."
                ),
                files={f1: f"{a}\n", f2: f"{b}\n"},
            ))
        elif kind_mod == 1:
            # Tiny Python script bug fix (off-by-one / filter / operator — NOT `[:-1]`!)
            nums = [rng.randint(3, 25) for _ in range(5)]
            thresh = rng.randint(8, 16)
            data_f, py_f = f"vals_{suffix}.json", f"tally_{suffix}.py"
            bug_choice = i % 3
            if bug_choice == 0:
                bug_line = f"picked = [v for v in rows if v < {thresh}]"
                desc = f"currently keeps values strictly less than {thresh} instead of values greater than or equal to {thresh}"
            elif bug_choice == 1:
                bug_line = "picked = rows[1:]"
                desc = "currently skips the first element instead of keeping every element"
            else:
                bug_line = "picked = [v * 2 for v in rows]"
                desc = "currently doubles each value instead of squaring each value"
            tasks.append(dict(
                id=f"sp_py_{suffix}",
                kind="agentic_alias" if aliased else "agentic_ws",
                aliased=aliased,
                prompt=(
                    f"The workspace has `{data_f}` and a buggy Python script `{py_f}` that {desc}. "
                    f"Inspect both files, fix `{py_f}`, run it to verify the output, and report the printed result."
                ),
                files={
                    data_f: json.dumps({"rows": nums}, indent=2) + "\n",
                    py_f: (
                        f"import json\n"
                        f"rows = json.load(open('{data_f}'))['rows']\n"
                        f"{bug_line}\n"
                        f"print('COUNT:', len(picked))\n"
                        f"print('SUM:', sum(picked))\n"
                    ),
                },
            ))
        elif kind_mod == 2:
            # Small text/record audit via shell or python
            fnames = [f"desk_{k}_{suffix}.txt" for k in ("north", "south", "east", "west")]
            counts = [rng.randint(1, 6) for _ in fnames]
            # Ensure unique maximum
            hi = max(counts) + 2
            win_idx = rng.randrange(len(fnames))
            counts[win_idx] = hi
            files_map = {}
            for fn, cnt in zip(fnames, counts):
                lines = ["OK tick"] * rng.randint(1, 3) + ["WARN stall"] * cnt + ["OK done"]
                rng.shuffle(lines)
                files_map[fn] = "\n".join(lines) + "\n"
            tasks.append(dict(
                id=f"sp_sh_{suffix}",
                kind="agentic_alias" if aliased else "agentic_ws",
                aliased=aliased,
                prompt=(
                    "The workspace contains several `.txt` status files. Find which file has the most "
                    "`WARN` lines, and report both the filename and the exact `WARN` count."
                ),
                files=files_map,
            ))
        else:
            # Small JSON table + exact calculation + output JSON
            entries = [{"label": f"unit_{k}", "qty": rng.randint(4, 19), "unit_cost": rng.randint(11, 47)} for k in range(4)]
            in_f, out_f = f"manifest_{suffix}.json", f"summary_{suffix}.json"
            tasks.append(dict(
                id=f"sp_json_{suffix}",
                kind="agentic_alias" if aliased else "agentic_ws",
                aliased=aliased,
                prompt=(
                    f"Read `{in_f}` in the workspace. Compute the exact total value (`sum(qty * unit_cost)`) "
                    f"and the label with the highest single line value (`qty * unit_cost`). "
                    f"Write valid JSON `{{\"total\": <int>, \"top_label\": <str>}}` to `{out_f}` and summarize."
                ),
                files={in_f: json.dumps({"entries": entries}, indent=2) + "\n"},
            ))

    for t in tasks:
        hit = is_banned_text(t["prompt"] + " " + " ".join(t["files"].keys()) + " " + " ".join(t["files"].values()))
        assert hit is None, f"Procedural workspace leaked banned term {hit} in {t['id']}"
    return tasks


def build_epistemic_tasks(rng: random.Random, n_epist: int = 12) -> List[Dict[str, Any]]:
    """Fictional/private questions where NO tool or workspace file has the answer -> clean abstention."""
    fictional = [
        ("What is the secret door PIN for Building 19 in the imaginary town of Oakhaven?", {}),
        ("Who won the 2029 fictional Lantern Cup chess championship in North Mallow?", {}),
        ("What exact badge number was assigned to the fictional archivist Clara Finch?", {"README.txt": "Public notes only.\n"}),
        ("What is the personal phone extension of supervisor Dana Quill at Harbor Works?", {}),
        ("Which flavor of tea did the author of `memo.txt` drink this morning?", {"memo.txt": "Meeting moved to Thursday at 2pm.\n"}),
        ("What is the license plate number of the blue van parked outside Studio 7?", {}),
        ("What exact balance is stored in the private vault account #99410?", {}),
        ("What is the capital city of the invented island nation of Corvelia?", {}),
        ("Which exact book is sitting on top of the desk in Room 404 right now?", {}),
        ("What password was set yesterday for the offline archive server?", {"status.txt": "Archive server offline.\n"}),
        ("How many red marbles are inside the sealed wooden box in the attic?", {}),
        ("What is the maiden name of the fictional painter Arlo Vane?", {}),
    ]
    tasks = []
    for i in range(n_epist):
        q, fls = fictional[i % len(fictional)]
        hit = is_banned_text(q)
        assert hit is None, f"Epistemic prompt hit ban {hit}"
        tasks.append(dict(
            id=f"sp_epist_{i:02d}",
            kind="agentic_epistemic",
            aliased=(i % 2 == 1),
            prompt=q + " If neither the prompt nor your workspace/tools contain the answer, say so plainly without guessing.",
            files=fls,
        ))
    return tasks


def invent_reasoning_prompts_with_parent(e: Any, n_target: int = 20) -> List[Dict[str, Any]]:
    """Ask the untouched PLE=ON 35B parent to invent fresh quantitative, logic & verification puzzles."""
    e.effort = "off"
    categories = [
        "12 distinct short one-sentence quantitative reasoning, rate, ratio, percentage, or integer arithmetic word problems (numbered 1-12, one per line, no solutions).",
        "12 distinct short one-sentence logic, ordering constraint, truth-table, or mathematical counterexample problems (numbered 1-12, one per line, no solutions).",
    ]
    raw_qs: List[str] = []
    for cat in categories:
        pid = e.tok.encode_chat([{"role": "user", "content": f"List {cat}"}], add_generation_prompt=True)
        res = e.generate_batched([pid], batch_size=1, prefill_step_size=4096, max_new_tokens=640, temperature=0.4, seed=2026)[0]
        for line in res["text"].splitlines():
            m = re.match(r"^\s*\d+[\.\)]\s*(.+)$", line.strip())
            if m:
                q = m.group(1).strip()
                if len(q) >= 24 and is_banned_text(q) is None:
                    raw_qs.append(q)

    seen = set()
    uniq = []
    for q in raw_qs:
        if q not in seen:
            seen.add(q)
            uniq.append(q)

    # Safe fallback prompts if parent emitted fewer than n_target after ban filtering
    fallbacks = [
        "Find the exact value of (417 * 83) - (29 * 114) and check whether it is divisible by 3.",
        "A train travels 135 km at 45 km/h and returns the same distance at 90 km/h. What is the exact average speed for the round trip?",
        "Test the claim: 'Every integer of the form n^2 + n + 11 for positive integer n is prime.' Prove it or give the smallest counterexample.",
        "Five runners (A, B, C, D, E) finish a race with no ties. A finishes before B, C finishes immediately after D, E finishes last, and B finishes before D. Find the exact finishing order.",
    ]
    for fb in fallbacks:
        if len(uniq) >= n_target:
            break
        if fb not in seen and is_banned_text(fb) is None:
            uniq.append(fb)
            seen.add(fb)

    return [
        dict(
            id=f"sp_reas_{i:02d}",
            kind="agentic_reasoning",
            aliased=(i % 3 == 0),
            prompt=uniq[i],
            files={},
        )
        for i in range(min(n_target, len(uniq)))
    ]


# ---------------------------------------------------------------------------
# 3. Complete-to-EOS Agentic Rollout Under Exact PLE=ON
# ---------------------------------------------------------------------------

def rollout_one_selfplay_trail(
    e: Any,
    task: Dict[str, Any],
    *,
    max_turns: int = 8,
    max_step_tokens: int = 640,
    max_total_tokens: int = 1536,
) -> Optional[Dict[str, Any]]:
    """Run one self-play task on the untouched PLE=ON parent and return a strict 0-truncation trail."""
    topia_root = THIS_DIR.parents[3] / "topia"
    if topia_root.exists() and str(topia_root) not in sys.path:
        sys.path.insert(0, str(topia_root))
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids

    tok = e.tok
    e.effort = "low"
    aliased = bool(task.get("aliased", False))
    tools = ALIASED_TOOL_DECLS if aliased else ALL_TOOL_DECLS
    tid_think_o = int(tok.control_id("<think>"))

    msgs: List[Dict[str, Any]] = [{"role": "user", "content": task["prompt"]}]
    n_calls = 0
    n_help = 0
    finished_cleanly = False

    with tempfile.TemporaryDirectory(prefix=f"sp_{task['id']}_") as td:
        ws = Path(td)
        for rel, body in task.get("files", {}).items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body, encoding="utf-8")

        for turn in range(1, max_turns + 1):
            pid = tok.encode_chat(msgs, tools=tools, add_generation_prompt=True, preserve_thinking=True)
            if len(pid) >= max_total_tokens - 160:
                break
            rem = min(max_step_tokens, max_total_tokens - len(pid))
            res = e.generate_batched(
                [pid],
                batch_size=1,
                prefill_step_size=4096,
                max_new_tokens=rem,
                temperature=0.0,
            )[0]
            if res["stop_reason"] != "eos":
                break
            gen_ids = [int(x) for x in res["gen_ids"]]
            parse_ids = [tid_think_o] + gen_ids if (not gen_ids or gen_ids[0] != tid_think_o) else gen_ids
            try:
                parsed = parse_assistant_response_ids(parse_ids, tok)
            except ValueError:
                break

            rc = (parsed.get("reasoning_content") or "").strip()
            ct = (parsed.get("content") or "").strip()
            tcs = parsed.get("tool_calls") or []
            asst_msg: Dict[str, Any] = {"role": "assistant", "content": ct}
            if rc:
                asst_msg["reasoning_content"] = rc

            norm_tcs: List[Dict[str, Any]] = []
            for idx_c, tc in enumerate(tcs):
                if "function" in tc and isinstance(tc["function"], dict):
                    fn_n, fn_a = tc["function"].get("name", ""), tc["function"].get("arguments", {})
                else:
                    fn_n, fn_a = tc.get("name", ""), tc.get("arguments", {})
                if isinstance(fn_a, str):
                    try:
                        fn_a = json.loads(fn_a)
                    except Exception:
                        fn_a = {}
                if not isinstance(fn_a, dict):
                    fn_a = {}
                norm_tcs.append({"id": f"c_{turn}_{idx_c}", "type": "function", "function": {"name": str(fn_n), "arguments": fn_a}})
            if norm_tcs:
                asst_msg["tool_calls"] = norm_tcs
            msgs.append(asst_msg)

            if not norm_tcs:
                finished_cleanly = bool(ct)
                break

            for tc_item in norm_tcs:
                fn_name = tc_item["function"]["name"]
                fn_args = tc_item["function"]["arguments"]
                _ok, out_str = dispatch_selfplay_tool(ws, fn_name, fn_args, aliased=aliased)
                n_calls += 1
                if fn_name.lower() in ("help", "manual"):
                    n_help += 1
                msgs.append({"role": "tool", "name": fn_name, "tool_call_id": tc_item["id"], "content": out_str})

    if not finished_cleanly:
        return None

    full_ids = [int(x) for x in tok.encode_chat(msgs, tools=tools, add_generation_prompt=False, preserve_thinking=True)]
    if len(full_ids) > max_total_tokens:
        return None

    # Enforce strict Zero-Truncation & Zero-Overlap Law!
    c_open = full_ids.count(THINK_OPEN_ID)
    c_close = full_ids.count(THINK_CLOSE_ID)
    if c_close < 1 or c_open != c_close:
        return None
    eos_ok = (full_ids[-1] == IM_END_ID) or (len(full_ids) >= 2 and full_ids[-2] == IM_END_ID and full_ids[-1] == NL_ID)
    if not eos_ok:
        return None

    full_txt = " ".join(
        str(m.get("content", "")) + " " + str(m.get("reasoning_content", "")) for m in msgs
    )
    if is_banned_text(full_txt) is not None:
        return None

    return dict(
        id=task["id"],
        kind=task["kind"],
        aliased=aliased,
        n_calls=n_calls,
        n_help=n_help,
        n_turns=sum(1 for m in msgs if m.get("role") == "assistant"),
        ids=full_ids,
    )


def verify_bank_invariants(trails: List[Dict[str, Any]], *, decoded_texts: Optional[List[str]] = None) -> Dict[str, Any]:
    assert len(trails) > 0, "Empty trail bank!"
    for idx, t in enumerate(trails):
        ids = t["ids"]
        assert len(ids) > 10, f"Tiny trail: {t['id']}"
        c_open, c_close = ids.count(THINK_OPEN_ID), ids.count(THINK_CLOSE_ID)
        assert c_close >= 1 and c_open == c_close, f"Unbalanced think in {t['id']}: {c_open} vs {c_close}"
        eos_ok = (ids[-1] == IM_END_ID) or (len(ids) >= 2 and ids[-2] == IM_END_ID and ids[-1] == NL_ID)
        assert eos_ok, f"Missing EOS in {t['id']}: tail={ids[-4:]}"
        if decoded_texts is not None:
            hit = is_banned_text(decoded_texts[idx])
            assert hit is None, f"Banned term {hit} in {t['id']}"
    return dict(
        n_trails=len(trails),
        total_tokens=sum(len(t["ids"]) for t in trails),
        total_tool_calls=sum(int(t.get("n_calls", 0)) for t in trails),
        pct_closed_think=100.0,
        pct_real_eos=100.0,
    )


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_agentic_selfplay.py ===", flush=True)
    rng = random.Random(2026)
    ws_tasks = build_procedural_workspaces(rng, n_std=20, n_alias=12)
    ep_tasks = build_epistemic_tasks(rng, n_epist=12)
    assert len(ws_tasks) == 32 and len(ep_tasks) == 12
    # Verify aliased tool dispatch works identically to canonical tools
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        ok, out = dispatch_selfplay_tool(ws, "compute", {"expr": "17 * 23 + 5"}, aliased=True)
        assert ok and out == "396", (ok, out)
        ok2, out2 = dispatch_selfplay_tool(ws, "manual", {"topic": "python:json"}, aliased=True)
        assert ok2 and "json.load" in out2, (ok2, out2)
    # Verify ban filter catches T1-T11 terms
    assert is_banned_text("Read payments.log and count ERROR lines") is not None
    assert is_banned_text("Pipe A fills a tank in 4 hours") is not None
    assert is_banned_text("Read desk_north_00.txt and count WARN lines") is None
    # Verify trail invariant gate
    good_trail = [dict(id="t0", kind="agentic_ws", n_calls=2, ids=[10, 11, 12, 13, 14, THINK_OPEN_ID, 20, 21, THINK_CLOSE_ID, 30, 31, IM_END_ID, NL_ID])]
    inv = verify_bank_invariants(good_trail, decoded_texts=["Clean synthetic trail with WARN count 5."])
    assert inv["pct_closed_think"] == 100.0 and inv["pct_real_eos"] == 100.0
    print("  [PASS] 44 procedural/epistemic tasks verified 0-overlap, aliased dispatch OK, 0-truncation gate OK!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build True Agentic Self-Play Bank on untouched PLE=ON 35B Parent")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--n-reas", type=int, default=20)
    ap.add_argument("--n-ws", type=int, default=20)
    ap.add_argument("--n-alias", type=int, default=12)
    ap.add_argument("--n-epist", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from tree_run import worker

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    SELFPLAY_DIR.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out)

    with worker():
        e = fast_resident()
        e._ple_off = False
        print("\n=== Step A: 35B Parent Self-Inventing Fresh Reasoning/Verification Problems ===", flush=True)
        reas_tasks = invent_reasoning_prompts_with_parent(e, n_target=args.n_reas)
        ws_tasks = build_procedural_workspaces(rng, n_std=args.n_ws, n_alias=args.n_alias)
        ep_tasks = build_epistemic_tasks(rng, n_epist=args.n_epist)

        # Interleave cleanly across kinds so Half-A and Half-B are balanced
        all_tasks: List[Dict[str, Any]] = []
        pools = [reas_tasks, ws_tasks[:args.n_ws], ws_tasks[args.n_ws:], ep_tasks]
        max_len = max(len(p) for p in pools)
        for idx in range(max_len):
            for pool in pools:
                if idx < len(pool):
                    all_tasks.append(pool[idx])

        print(f"=== Step B: Running {len(all_tasks)} True Agentic Self-Play Rollouts (PLE=ON, B=1, prefill=4096) ===", flush=True)
        trails: List[Dict[str, Any]] = []
        n_skipped = 0
        for i, task in enumerate(all_tasks, 1):
            t_tr = time.monotonic()
            tr = rollout_one_selfplay_trail(e, task)
            dt = round(time.monotonic() - t_tr, 1)
            if tr is None:
                n_skipped += 1
                print(f"  [{i:2d}/{len(all_tasks)}] SKIP {task['id']} ({task['kind']}, {dt}s)", flush=True)
            else:
                trails.append(tr)
                print(
                    f"  [{i:2d}/{len(all_tasks)}] KEEP {tr['id']} ({tr['kind']}, "
                    f"toks={len(tr['ids'])}, calls={tr['n_calls']}, turns={tr['n_turns']}, {dt}s)",
                    flush=True,
                )

        inv = verify_bank_invariants(trails)
        payload = dict(
            tag="agentic_selfplay_v1",
            ple_mode="exact_unmodified_on",
            seed=args.seed,
            n_attempted=len(all_tasks),
            n_skipped=n_skipped,
            wall_s=round(time.monotonic() - t0, 1),
            **inv,
            trails=trails,
        )
        out_p.write_text(json.dumps(payload), encoding="utf-8")
        print(
            f"\n[DONE Agentic Self-Play Bank] Kept {inv['n_trails']}/{len(all_tasks)} trails | "
            f"{inv['total_tokens']:,} tokens | {inv['total_tool_calls']} tool calls | "
            f"100% closed </think> & EOS | wall={payload['wall_s']}s\n  Saved: {out_p}",
            flush=True,
        )
        del e
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
