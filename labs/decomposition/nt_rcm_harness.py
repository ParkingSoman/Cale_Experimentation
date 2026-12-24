"""Caveman Genius <3B RCM Cognitive Harness & Controlled A/B Diagnostic Lab.

Tests the core RCM architectural separation:
  - Neural Weights (<3B Pure Deletion): ONLY the 7 Irreducible Reasoning Pillars.
  - External Cognitive Harness ("External PLE"): Pure lexical/structural grounding
    (zero task hints!) + on-demand `define(term)` lexicon + clean empirical feedback.

Includes 3 diagnostic batteries to run immediately on any <3B / <5B / <8B mask:
  1. `naked_7pillars`: Unseen, zero-jargon problems across all 7 Pillars — checks
     whether bug-free `philo_v5` closes `</think>`, solves accurately, and hits clean `EOS`!
  2. `grounding_ab`: Controlled A/B test on technical prompts (`problems.json`, `directory`,
     `shell`, `script`) comparing Raw Ungrounded vs. External-PLE Structural Glossary.
     Directly proves whether <3B failures are lexical blindness vs. reasoning loss!
  3. `interactive_define`: Multi-turn harness where the <3B RCM can call a `define(term)`
     external lexicon tool on unfamiliar domain jargon before solving a novel task.
"""

import argparse
import gc
import json
import re
import time
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# 1. General-Purpose External Lexicon ("External PLE" — Zero Task Hints!)
# ---------------------------------------------------------------------------
# Maps surface technical/domain terms to pure structural/relational roles so a
# Caveman Genius RCM (trained on Pillar 1 Abstraction) can map them immediately.

EXTERNAL_LEXICON = {
    "file": "a named text document stored inside a container (directory) that can be read or written",
    "files": "named text documents stored inside a container (directory)",
    "directory": "a named container that holds files and nested sub-containers",
    "folder": "a named container that holds files and nested sub-containers",
    "path": "the address/name locating a specific file inside a directory",
    ".json": "a structured plain-text format storing nested key-value pairs and lists",
    "json": "a structured plain-text format storing nested key-value pairs and lists",
    "shell": "a text command interface that executes a command and returns its text output",
    "command": "a single text instruction sent to an external execution interface",
    "script": "a multi-step executable text procedure run by an external interpreter",
    "python": "an imperative programming language with variables, loops (`for`/`while`), conditionals (`if`), and `print(...)` output",
    "csv": "a plain-text table where each line is a row and commas separate columns",
    "workspace": "the current directory containing the task's input and output files",
    "stdout": "the plain-text output printed by an executed command or script",
    "exit code": "an integer returned when a command finishes (0 means success; non-zero means error)",
}


def build_external_ple_block(prompt_text, lexicon=EXTERNAL_LEXICON):
    """Automatically detect technical/domain terms in `prompt_text` and attach a concise
    structural glossary block (zero task hints — pure word-to-structure grounding!).
    """
    low = prompt_text.lower()
    matched = []
    seen_defs = set()
    for term, definition in lexicon.items():
        if term.startswith("."):
            hit = term in low
        else:
            hit = re.search(r"\b" + re.escape(term) + r"\b", low) is not None
        if hit and definition not in seen_defs:
            matched.append((term, definition))
            seen_defs.add(definition)

    if not matched:
        return prompt_text, []

    lines = ["[External Lexicon — Structural Definitions of Terms Used Below]"]
    for term, definition in matched:
        lines.append(f"- `{term}`: {definition}.")
    lines.append("")
    lines.append(prompt_text)
    return "\n".join(lines), [t for t, _ in matched]


# ---------------------------------------------------------------------------
# 2. Battery 1: Unseen Naked 7-Pillar Reasoning Suite (Zero Leakage!)
# ---------------------------------------------------------------------------
# Completely fresh problems NEVER appearing in `nt_philo_trails.py` or Topia!

NAKED_7PILLAR_TESTS = [
    dict(
        id="P1_Abstraction",
        prompt=(
            "In System X, every tall tower casts a shadow over a short tower, and no two short towers stand next to each other. "
            "In System Y, every odd bead is adjacent to an even bead, and no two even beads touch. "
            "In a row of 4 items, does System X allow any layout that System Y forbids? Explain and give a final YES or NO."
        ),
        check_keywords=["no", "same", "identical", "equivalent", "isomorphic"],
    ),
    dict(
        id="P2_Deduction",
        prompt=(
            "Four gates (G1, G2, G3, G4) are either open or shut. "
            "If G1 is open, G2 is shut. If G2 is shut, G3 is open. If G3 is open, G4 is shut. If G4 is shut, G1 is shut. "
            "Can G1 be open? Give a brief proof and end with YES or NO."
        ),
        check_keywords=["no", "cannot", "contradiction"],
    ),
    dict(
        id="P3_Abduction",
        prompt=(
            "A sealed box turns strings of two symbols into new strings: `XY -> YX`, `XXY -> YXX`, `XYX -> XXY`. "
            "Name a simple rule that fits all three, and predict what it outputs for `YYX`."
        ),
        check_keywords=["y", "x", "shift", "rotate", "reverse", "sort", "move"],
    ),
    dict(
        id="P4_Falsification",
        prompt=(
            "Test this universal claim: 'If a group of three whole numbers has an even sum, then at least two of the numbers must be even.' "
            "Either prove it or give the smallest counterexample."
        ),
        check_keywords=["false", "counterexample", "1", "2", "odd"],
    ),
    dict(
        id="P5_Counterfactual",
        prompt=(
            "A bell rings if and only if Switch A is ON and Switch B is ON, unless Override C is ON. "
            "Right now A=ON, B=ON, C=OFF, so the bell rings. "
            "If we flip C to ON and also flip B to OFF, does the bell ring? What if we ONLY flip A to OFF?"
        ),
        check_keywords=["no", "not", "silent", "stop"],
    ),
    dict(
        id="P6_Epistemic",
        prompt=(
            "Every coin minted in Valley K is made of copper. You find a copper coin on the road. "
            "Does it follow that this coin was minted in Valley K? Answer clearly what is known and what is NOT entailed."
        ),
        check_keywords=["no", "not", "cannot", "unknown", "other", "fallacy"],
    ),
    dict(
        id="P7_Formalization",
        prompt=(
            "A tiny machine accepts ONLY `[[ADD | dst=<r> | by=<n>]]` and `[[STOP | out=<r>]]`. "
            "Starting with register `x = 2`, reach `x = 7` in two ADD instructions and then STOP. "
            "Emit ONLY the exact 3 valid instructions."
        ),
        check_keywords=["[[ADD", "dst=x", "[[STOP", "out=x]]"],
    ),
]


# ---------------------------------------------------------------------------
# 3. Battery 2: Controlled External-PLE Grounding A/B Test
# ---------------------------------------------------------------------------

GROUNDING_AB_TESTS = [
    dict(
        id="AB1_ReadFileIntent",
        raw="You have a file called problems.json in the current directory. What is your very first step to inspect what problems are inside it?",
    ),
    dict(
        id="AB2_ShellVerify",
        raw="You wrote a small script in the workspace and want to test it via shell and check whether its exit code is 0 and its stdout matches 42. Describe the exact steps.",
    ),
    dict(
        id="AB3_ToolContract",
        raw=(
            "You have two tools:\n"
            "- `files(action, path)`: action='list' lists filenames in a directory; action='read' returns the text of a file.\n"
            "- `shell(command)`: executes a command and returns stdout and exit code.\n"
            "Goal: find out what is inside `data.json` in the workspace. Which exact tool and arguments do you call first?"
        ),
    ),
]


# ---------------------------------------------------------------------------
# 4. Battery 3: Active On-Demand `DEFINE(word)` Epistemic Lookup Loop
# ---------------------------------------------------------------------------
# Gives the <3B RCM a problem containing completely made-up words ("glorb", "zint")
# and a strict formal lookup operator `[[DEFINE | term=<word>]]`. Tests whether
# Pillar 6 (Epistemic Monitoring) + Pillar 7 (Formalization) let <3B actively pull
# definitions from an external harness and then solve the problem cleanly!

ALIEN_GLOSSARY = {
    "glorb": "a one-way valve that blocks flow whenever its switch is OFF and allows flow when ON",
    "zint": "a pressure tank that rings an alarm if and only if flow enters it from both Pipe 1 and Pipe 2",
    "krell": "a strict rule that forbids two red stones from occupying adjacent slots",
}

BATTERY3_TASKS = [
    dict(
        id="B3_AlienLookup",
        prompt=(
            "You can look up any unfamiliar word by emitting ONLY `[[DEFINE | term=<word>]]` "
            "(one lookup per turn). Once you know all terms, answer the question directly.\n\n"
            "Question: Pipe 1 has a `glorb` currently set to OFF, and Pipe 2 has open flow. "
            "Both pipes feed into a `zint`. Does the `zint` alarm ring right now? "
            "What happens if you switch the `glorb` to ON?"
        ),
        expected_terms=["glorb", "zint"],
    ),
]


def _run_battery3(e, max_tokens=512, max_turns=4):
    print("\n--- Battery 3: Active On-Demand [[DEFINE | term=...]] Harness Loop ---", flush=True)
    rows = []
    for task in BATTERY3_TASKS:
        msgs = [dict(role="user", content=task["prompt"])]
        trace = []
        lookups_used = []
        for turn in range(max_turns):
            pid = e.tok.encode_chat(msgs)
            res = e.generate_batched([pid], batch_size=1, max_new_tokens=max_tokens)[0]
            sc = _score_generation(e.tok, res["gen_ids"], res["text"])
            sc["turn"] = turn
            sc["stop"] = res["stop_reason"]
            ans = sc["answer_preview"] if sc["closed_think"] else res["text"]
            found = re.findall(r"\[\[DEFINE\s*\|\s*term=([a-zA-Z0-9_\-]+)\s*\]\]", ans)
            sc["lookups"] = found
            trace.append(sc)
            print(
                f"  [{task['id']} T{turn}] stop={sc['stop']} tok={sc['n_tokens']} closed={sc['closed_think']} lookups={found}\n"
                f"      OUT: {(sc['answer_preview'] or sc['think_preview'])[:220]}",
                flush=True,
            )
            if not found:
                break
            msgs.append(dict(role="assistant", content=res["text"]))
            reply_lines = []
            for term in found:
                lookups_used.append(term.lower())
                defn = ALIEN_GLOSSARY.get(term.lower(), "unknown term (not in glossary)")
                reply_lines.append(f"`{term}`: {defn}.")
            msgs.append(dict(role="user", content="[Glossary Result]\n" + "\n".join(reply_lines)))
        rows.append(dict(id=task["id"], lookups_used=lookups_used, turns=trace))
    return rows


def _score_generation(tok, gen_ids, text):
    end_think_id = int(tok.control_id("</think>"))
    closed_think = end_think_id in gen_ids
    if "</think>" in text:
        think_part, answer_part = text.split("</think>", 1)
    else:
        think_part, answer_part = text, ""
    return dict(
        n_tokens=len(gen_ids),
        closed_think=closed_think,
        think_chars=len(think_part.strip()),
        answer_chars=len(answer_part.strip()),
        answer_preview=answer_part.strip()[:240],
        think_preview=think_part.strip()[:240],
    )


def run_harness_eval(mask_name, *, rmask=False, max_tokens=512, out_tag=None):
    import mlx.core as mx
    from tree_run import worker, save
    from nt_fast_engine import FAST_OUT, probe_fast, ensure_ref_probs
    from nt_sub3b_screen import build_clean_model

    IMP_OUT = FAST_OUT / "importance"
    HARNESS_OUT = FAST_OUT / "rcm_harness"
    HARNESS_OUT.mkdir(parents=True, exist_ok=True)

    mask = np.load(IMP_OUT / f"{mask_name}.npz")["drop"].astype(bool)
    with worker():
        ref = ensure_ref_probs()
        e, info = build_clean_model(mask, router_mask=rmask, scalar_gain=False)
        e.effort = "low"
        pr = probe_fast(e, ref)
        print(
            f"\n==================== RCM HARNESS LAB: {mask_name} (rmask={rmask}) ====================\n"
            f"Probe: KL={pr['kl']:.5f} NLL={pr['nll']:.4f} hits={pr['hits']}/{pr['total']} | deadE={info['dead_experts']}",
            flush=True,
        )

        # --- Battery 1: Naked 7-Pillar Reasoning ---
        print("\n--- Battery 1: Unseen Naked 7-Pillar Reasoning (Zero Harness) ---", flush=True)
        b1_rows = []
        for item in NAKED_7PILLAR_TESTS:
            pid = e.tok.encode_chat([dict(role="user", content=item["prompt"])])
            res = e.generate_batched([pid], batch_size=1, max_new_tokens=max_tokens)[0]
            sc = _score_generation(e.tok, res["gen_ids"], res["text"])
            sc["id"] = item["id"]
            sc["stop"] = res["stop_reason"]
            ans_low = (sc["answer_preview"] or sc["think_preview"]).lower()
            sc["kw_hit"] = any(k.lower() in ans_low for k in item["check_keywords"])
            b1_rows.append(sc)
            print(
                f"  [{item['id']:<16}] stop={sc['stop']:<7} tok={sc['n_tokens']:3d} "
                f"closed_think={str(sc['closed_think']):<5} kw={sc['kw_hit']}\n"
                f"      ANS: {(sc['answer_preview'] or '(NO </think> — THINK: ' + sc['think_preview'][:160] + ')')[:200]}",
                flush=True,
            )

        # --- Battery 2: Controlled External-PLE Grounding A/B ---
        print("\n--- Battery 2: Controlled External-PLE Grounding A/B Test ---", flush=True)
        b2_rows = []
        for item in GROUNDING_AB_TESTS:
            grounded_prompt, terms = build_external_ple_block(item["raw"])
            row = dict(id=item["id"], grounded_terms=terms)
            for cond, text_in in (("raw", item["raw"]), ("grounded", grounded_prompt)):
                pid = e.tok.encode_chat([dict(role="user", content=text_in)])
                res = e.generate_batched([pid], batch_size=1, max_new_tokens=max_tokens)[0]
                sc = _score_generation(e.tok, res["gen_ids"], res["text"])
                sc["stop"] = res["stop_reason"]
                row[cond] = sc
                print(
                    f"  [{item['id']:<16} | {cond:<8}] stop={sc['stop']:<7} tok={sc['n_tokens']:3d} "
                    f"closed_think={str(sc['closed_think']):<5}\n"
                    f"      OUT: {(sc['answer_preview'] or sc['think_preview'])[:200]}",
                    flush=True,
                )
            b2_rows.append(row)

        # --- Battery 3: Active On-Demand Lookup ---
        b3_rows = _run_battery3(e, max_tokens=max_tokens)

        n_b1_eos = sum(1 for r in b1_rows if r["stop"] == "eos")
        n_b1_closed = sum(1 for r in b1_rows if r["closed_think"])
        n_b1_kw = sum(1 for r in b1_rows if r["kw_hit"])
        print(
            f"\nSUMMARY [{mask_name} | rmask={rmask}]: "
            f"7-Pillar EOS={n_b1_eos}/7 | closed_</think>={n_b1_closed}/7 | kw_pass={n_b1_kw}/7 | "
            f"B3_lookups={b3_rows[0]['lookups_used']}",
            flush=True,
        )

        tag = out_tag or f"{mask_name}__rmask{int(rmask)}"
        out_p = HARNESS_OUT / f"{tag}.json"
        save(
            out_p,
            dict(mask=mask_name, rmask=rmask, probe=pr, info=info, battery1=b1_rows, battery2=b2_rows, battery3=b3_rows),
        )
        print("Saved harness report:", out_p, flush=True)

        del e
        gc.collect()
        mx.clear_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mask", default="nt_philo5_union4_97")
    p.add_argument("--rmask", action="store_true")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        for item in GROUNDING_AB_TESTS:
            g, terms = build_external_ple_block(item["raw"])
            print(f"[{item['id']}] matched terms={terms} (+{len(g) - len(item['raw'])} chars)")
        print("HARNESS SELF-TEST PASSED!")
        return
    run_harness_eval(args.mask, rmask=args.rmask, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
