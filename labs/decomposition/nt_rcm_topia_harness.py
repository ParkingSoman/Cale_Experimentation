"""Deterministic RCM Cognitive Harness for Topia & Unseen OOD Evaluation.

Cleanly separates:
  - Neural Core (<3B): Irreducible reasoning across the 7 philosophical pillars.
  - Deterministic Interface Objects (ZERO task hints, ZERO benchmark leakage):
      1. `ExternalLexiconHook`: Automatically attaches 1-line structural definitions for
         workspace/POSIX terms (`file`, `directory`, `.json`, `shell`, `script`, `python`,
         `csv`, `stdout`, `exit code`) on the initial user message if detected.
      2. `ToolCallGrammarMask`: Deterministic 6-state Qwen4 `<tool_call>` XML wrapper FSM
         so `<3B` never loses a valid reasoning decision to a dropped closing `>`.
      3. `OOD_UNSCRIPTED_8` evaluator: Evaluates any `<3B` RCM on 8 completely unseen,
         zero-overlap unscripted tasks (JS closure, contrapositive logic, pricing table,
         constrained story, work-rate math, physics fluency, French math proof, epistemic
         honesty) alongside `CALC` & `DEFINE` deterministic tool loops.
"""

import argparse
import ast
import contextlib
from pathlib import Path
from nt_rcm_harness import build_external_ple_block, EXTERNAL_LEXICON


def _load_ood_unscripted_8():
    us_file = Path(__file__).resolve().parents[1] / "unified_smooth_lab" / "ultragen_corpus_and_ood.py"
    tree = ast.parse(us_file.read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "OOD_UNSCRIPTED_8":
            return ast.literal_eval(node.value)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", None) == "OOD_UNSCRIPTED_8":
                    return ast.literal_eval(node.value)
    raise RuntimeError("OOD_UNSCRIPTED_8 not found")


def ground_chat_messages(messages, lexicon=EXTERNAL_LEXICON):
    """Return a copy of `messages` with `[External Lexicon]` prepended to the first user message
    ONLY when general technical terms appear (and never duplicated). Zero task hints!
    """
    if not messages:
        return messages
    out = [dict(m) for m in messages]
    for m in out:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            if "[External Lexicon" not in m["content"]:
                grounded, _terms = build_external_ple_block(m["content"], lexicon=lexicon)
                m["content"] = grounded
            break
    return out


@contextlib.contextmanager
def rcm_topia_harness(e, *, grammar_mask=True, external_lexicon=True):
    """Context manager attaching deterministic RCM interface wrappers cleanly to engine `e`."""
    prev_gm = getattr(e, "_grammar_mask", None)
    orig_encode_chat = e.tok.encode_chat
    try:
        if grammar_mask:
            from nt_grammar_mask import ToolCallGrammarMask
            e._grammar_mask = ToolCallGrammarMask(e.tok)
        if external_lexicon:
            def _wrapped_encode_chat(messages, *args, **kwargs):
                return orig_encode_chat(ground_chat_messages(messages), *args, **kwargs)
            e.tok.encode_chat = _wrapped_encode_chat
        yield e
    finally:
        e.tok.encode_chat = orig_encode_chat
        if prev_gm is None:
            if hasattr(e, "_grammar_mask"):
                delattr(e, "_grammar_mask")
        else:
            e._grammar_mask = prev_gm


def run_ood_unscripted_suite(e, max_tokens=512):
    """Evaluate any `<3B` RCM on the 8 completely unseen `OOD_UNSCRIPTED_8` prompts."""
    from nt_rcm_harness import _score_generation

    ood = _load_ood_unscripted_8()
    print("\n--- Battery D: Unseen OOD_UNSCRIPTED_8 Generalization Suite ---", flush=True)
    rows = []
    for item in ood:
        pid = e.tok.encode_chat([dict(role="user", content=item["q"])])
        res = e.generate_batched([pid], batch_size=1, max_new_tokens=max_tokens)[0]
        sc = _score_generation(e.tok, res["gen_ids"], res["text"])
        sc["id"] = item["id"]
        sc["stop"] = res["stop_reason"]
        rows.append(sc)
        print(
            f"  [{item['id']:<22}] stop={sc['stop']:<7} tok={sc['n_tokens']:3d} closed={str(sc['closed_think']):<5}\n"
            f"      ANS: {(sc['answer_preview'] or '(NO </think>: ' + sc['think_preview'][:150] + ')')[:240]}",
            flush=True,
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        ood = _load_ood_unscripted_8()
        assert len(ood) == 8
        msgs = [dict(role="user", content="Read problems.json in the workspace directory via shell.")]
        g1 = ground_chat_messages(msgs)
        assert "[External Lexicon" in g1[0]["content"]
        g2 = ground_chat_messages(g1)
        assert g2[0]["content"] == g1[0]["content"], "Must be idempotent!"
        print(f"SELF-TEST PASSED: {len(ood)} OOD tasks loaded + idempotent ExternalLexiconHook verified!")


if __name__ == "__main__":
    main()
