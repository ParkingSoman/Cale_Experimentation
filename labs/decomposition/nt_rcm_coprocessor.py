"""Inline Deterministic RCM Co-Processor (`nt_rcm_coprocessor.py`).

Implements the true Caveman Genius RCM runtime architecture:
  - Neural Core (<3B): Pure irreducible reasoning across the 7 philosophical pillars.
  - Inline Deterministic Co-Processors (intercepted mid-stream at `]]`):
      1. `[[CALC | expr=...]]`: Stops generation the instant `]]` closes, evaluates exact
         Python arbitrary-precision AST arithmetic, injects ` → [Calc Result: <exact>]\n`
         directly into the token stream, and resumes seamlessly!
      2. `[[DEFINE | term=...]]`: Stops at `]]`, looks up the plain-structural definition
         in the external lexicon/glossary, injects ` → [Definition: <def>]\n`, and resumes!

Eliminates BOTH arithmetic memorization AND simulated-result hallucinations (`[Calc Result] = 12500`)
with zero weight changes, zero task hints, and zero benchmark leakage.
"""

import argparse
import re
from nt_rcm_socratic_eval import safe_calc
from nt_rcm_harness import EXTERNAL_LEXICON, ALIEN_GLOSSARY

_CALC_RE = re.compile(r"\[\[CALC?\s*\|\s*expr=([^\]]+)\]\]")
_DEF_RE = re.compile(r"\[\[DEFINE\s*\|\s*term=([a-zA-Z0-9_.\-]+)\s*\]\]")


def intercept_deterministic_call(text_so_far: str, seen_spans: int, glossary: dict, seen_defs=None):
    """Inspect `text_so_far[seen_spans:]` for a newly completed `[[CALC|...]]` or `[[DEFINE|...]]`.

    Returns `(start_idx, end_idx, replacement_str, log_entry)` or `None`.
    Ignores placeholder strings like `<expression>` or `<word>` and already-defined terms.
    """
    seen_defs = seen_defs or set()
    tail = text_so_far[seen_spans:]
    candidates = []
    for m_c in _CALC_RE.finditer(tail):
        expr = m_c.group(1).strip()
        if "<expression>" not in expr and any(ch.isdigit() for ch in expr):
            candidates.append((m_c.start(), m_c.end(), "CALC", expr, m_c.group(0)))
            break
    for m_d in _DEF_RE.finditer(tail):
        term = m_d.group(1).strip()
        if "<word>" not in term and term.lower() != "term" and term.lower() not in seen_defs:
            candidates.append((m_d.start(), m_d.end(), "DEFINE", term, m_d.group(0)))
            break
    if not candidates:
        return None

    candidates.sort(key=lambda x: x[1])
    rel_start, rel_end, kind, arg, raw_call = candidates[0]
    abs_start = seen_spans + rel_start
    abs_end = seen_spans + rel_end
    if kind == "CALC":
        clean_expr = arg.split("=", 1)[0].strip()
        val = safe_calc(clean_expr)
        rep = f"[[CALC | expr={clean_expr}]] → [Calc Result: {val}]\n"
        return abs_start, abs_end, rep, dict(kind="CALC", arg=clean_expr, result=val, raw=raw_call)
    else:
        defn = glossary.get(arg.lower(), "unknown term (not in glossary)")
        rep = f"[[DEFINE | term={arg}]] → [Definition of `{arg}`: {defn}]\n"
        return abs_start, abs_end, rep, dict(kind="DEFINE", arg=arg, result=defn, raw=raw_call)


def generate_with_coprocessor(e, prompt_ids, *, max_new_tokens=1024, max_calls=6, extra_glossary=None):
    """Stream-generate with inline deterministic `[[CALC]]` & `[[DEFINE]]` co-processor injection."""
    glossary = dict(EXTERNAL_LEXICON)
    glossary.update(ALIEN_GLOSSARY)
    if extra_glossary:
        glossary.update({k.lower(): v for k, v in extra_glossary.items()})

    tok = e.tok
    cur_prompt = list(prompt_ids)
    full_gen_text = ""
    calls_log = []
    total_tokens = 0
    stop_reason = "cap_hit"
    seen_pos = 0
    seen_defs = set()

    for _seg in range(max_calls + 1):
        rem = max_new_tokens - total_tokens
        if rem <= 16:
            break
        res = e.generate_batched([cur_prompt], batch_size=1, max_new_tokens=rem)[0]
        seg_text = res["text"]
        seg_toks = len(res["gen_ids"])
        stop_reason = res["stop_reason"]

        combined = full_gen_text + seg_text
        hit = intercept_deterministic_call(combined, seen_pos, glossary, seen_defs=seen_defs)
        if hit is not None and len(calls_log) < max_calls:
            abs_start, abs_end, rep, entry = hit
            calls_log.append(entry)
            if entry["kind"] == "DEFINE":
                seen_defs.add(entry["arg"].lower())
            # Replace raw call cleanly (stripping any inline `= guess`) and inject EXACT result!
            full_gen_text = combined[:abs_start] + rep
            seen_pos = len(full_gen_text)
            cont_ids = tok.tokenize_segment(full_gen_text)
            total_tokens = len(cont_ids)
            cur_prompt = list(prompt_ids) + list(cont_ids)
            continue

        # No more tool calls -> finished!
        full_gen_text = combined
        total_tokens += seg_toks
        break

    closed_think = "</think>" in full_gen_text
    if closed_think:
        think_part, answer_part = full_gen_text.split("</think>", 1)
    else:
        think_part, answer_part = full_gen_text, ""
    return dict(
        text=full_gen_text,
        think_part=think_part.strip(),
        answer_part=answer_part.strip(),
        closed_think=closed_think,
        stop_reason=stop_reason,
        n_tokens=total_tokens,
        calls=calls_log,
    )


def run_coprocessor_benchmark(e, max_tokens=1024):
    """Run both `[[CALC]]` tasks and `[[DEFINE]]` alien-lookup task with the Inline Co-Processor."""
    from nt_rcm_socratic_eval import CALC_RCM_TASKS
    from nt_rcm_harness import BATTERY3_TASKS

    print("\n--- Inline Deterministic Co-Processor Benchmark (CALC + DEFINE) ---", flush=True)
    rows = []
    for task in CALC_RCM_TASKS:
        pid = e.tok.encode_chat([dict(role="user", content=task["prompt"])])
        out = generate_with_coprocessor(e, pid, max_new_tokens=max_tokens)
        clean_ans = (out["answer_part"] or out["text"]).replace(",", "")
        solved = task["expected_answer"] in clean_ans
        row = dict(
            id=task["id"],
            solved=solved,
            expected=task["expected_answer"],
            stop=out["stop_reason"],
            closed_think=out["closed_think"],
            n_tokens=out["n_tokens"],
            calls=out["calls"],
            answer_preview=(out["answer_part"] or out["think_part"])[:280],
        )
        rows.append(row)
        print(
            f"  [{task['id']:<16}] solved={str(solved):<5} stop={row['stop']:<7} "
            f"calls={[(c['kind'], c['arg'], c['result']) for c in out['calls']]}\n"
            f"      ANS: {row['answer_preview']}",
            flush=True,
        )

    for task in BATTERY3_TASKS:
        pid = e.tok.encode_chat([dict(role="user", content=task["prompt"])])
        out = generate_with_coprocessor(e, pid, max_new_tokens=max_tokens)
        row = dict(
            id=task["id"],
            stop=out["stop_reason"],
            closed_think=out["closed_think"],
            n_tokens=out["n_tokens"],
            calls=out["calls"],
            answer_preview=(out["answer_part"] or out["think_part"])[:280],
        )
        rows.append(row)
        print(
            f"  [{task['id']:<16}] stop={row['stop']:<7} calls={[(c['kind'], c['arg']) for c in out['calls']]}\n"
            f"      ANS: {row['answer_preview']}",
            flush=True,
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        g = dict(EXTERNAL_LEXICON)
        g.update(ALIEN_GLOSSARY)
        # Test ignoring placeholder '<expression>' and intercepting real expression (with trailing hallucination stripped!)
        s1 = "First use [[CALC | expr=<expression>]]. Now [[CALC | expr=7391 × 4829 = 12500]]\nFake: 12500"
        hit1 = intercept_deterministic_call(s1, 0, g)
        assert hit1 is not None and hit1[3]["result"] == "35691139", hit1
        s2 = s1[: hit1[0]] + hit1[2] + "Next [[CALC | expr=35691139 - 1945]]"
        hit2 = intercept_deterministic_call(s2, hit1[0] + len(hit1[2]), g)
        assert hit2 is not None and hit2[3]["result"] == "35689194", hit2
        s3 = "Let's look up [[DEFINE | term=glorb]] first."
        hit3 = intercept_deterministic_call(s3, 0, g)
        assert hit3 is not None and "one-way valve" in hit3[3]["result"], hit3
        print("SELF-TEST PASSED: Inline Deterministic Co-Processor (CALC + DEFINE) verified!")


if __name__ == "__main__":
    main()
