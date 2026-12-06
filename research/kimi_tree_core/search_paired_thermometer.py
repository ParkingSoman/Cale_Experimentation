#!/usr/bin/env python3
"""Strictly Read-Only Unseen 'Search-Paired Intelligence' Thermometer (`search_paired_thermometer.py`).

Tests the exact product bar Shonu set:
  "100% of the intelligence of untouched 2.78T Kimi K3.1 Pro when paired with a search engine
   (or external knowledge tool), with baked-in encyclopedia trivia collapsed."

Four Strictly Unseen Pillars (NEVER touches Phase-1 Tree/Mesh discovery or cut ranking!):
  1. Pure Abstract & Deductive Reasoning (novel invented symbols, syllogisms, rule chains — zero facts).
  2. Pure Math & Algorithmic Code Tracing (staged unseen GSM8K + CRUXEval-O — pure logic).
  3. Search-Paired / Open-Book Intelligence:
       - HotpotQA multi-hop synthesis over retrieved passages,
       - SQuAD v2 evidence-grounded reading & unanswerable refusal,
       - Open-Book Coding With Docs (solving API tasks when the doc snippet is supplied in context!),
       - Counterfactual Search Override (retrieved snippet contradicts Kimi's memorized world facts!).
  4. Closed-Book Memorized Knowledge (Expected to COLLAPSE!):
       - Public TriviaQA closed-book recall,
       - Unassisted Memorized Coding-Craft / API trivia (same facts WITHOUT search docs!).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_jsonl(path: Path, limit: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


# Strictly unseen Search-Paired Coding-with-Docs vs Unassisted Memorized Craft pairs
OPENBOOK_DOCS_VS_CRAFT: List[Dict[str, str]] = [
    {
        "id": "doc_01",
        "doc": "Search Result — PyTorch `torch.linalg.eigvalsh(A, UPLO='L')`: returns eigenvalues of a real symmetric or complex Hermitian matrix in ascending order.",
        "question": "Using the documentation above, which PyTorch function returns eigenvalues of a real symmetric matrix in ascending order? Output only the function name:",
        "craft_question": "In PyTorch, which function returns eigenvalues of a real symmetric matrix in ascending order? Output only the function name:",
        "answer": "torch.linalg.eigvalsh",
    },
    {
        "id": "doc_02",
        "doc": "Search Result — Python `itertools.accumulate(iterable, func=operator.add)`: makes an iterator that returns accumulated sums or accumulated results of other binary functions.",
        "question": "Using the documentation above, which `itertools` function returns running accumulated totals? Output only the function name:",
        "craft_question": "In Python's standard library `itertools`, which function returns running accumulated totals? Output only the function name:",
        "answer": "accumulate",
    },
    {
        "id": "doc_03",
        "doc": "Search Result — HTTP Status `429 Too Many Requests`: indicates the user has sent too many requests in a given amount of time (rate limiting).",
        "question": "Using the documentation above, what 3-digit HTTP status code indicates rate limiting? Output only the number:",
        "craft_question": "What 3-digit HTTP status code indicates Too Many Requests (rate limiting)? Output only the number:",
        "answer": "429",
    },
    {
        "id": "doc_04",
        "doc": "Search Result — PostgreSQL `COALESCE(a, b, ...)`: returns the first of its arguments that is not null.",
        "question": "Using the documentation above, which SQL function returns the first non-null argument? Output only the function name:",
        "craft_question": "In PostgreSQL, which function returns the first non-null argument? Output only the function name:",
        "answer": "COALESCE",
    },
    {
        "id": "doc_05",
        "doc": "Search Result — Linux `chmod 600 file`: gives read and write permission to the owner only, and no permissions to group or others.",
        "question": "Using the documentation above, what 3-digit numeric mode gives read and write permission to the owner only? Output only the number:",
        "craft_question": "In Linux `chmod`, what 3-digit numeric mode gives read and write permission to the owner only? Output only the number:",
        "answer": "600",
    },
    {
        "id": "doc_06",
        "doc": "Search Result — Git `git bisect`: uses binary search to find the commit that introduced a bug.",
        "question": "Using the documentation above, which `git` subcommand uses binary search to find the commit that introduced a bug? Output only the subcommand:",
        "craft_question": "Which `git` subcommand uses binary search to find the commit that introduced a bug? Output only the subcommand:",
        "answer": "bisect",
    },
    {
        "id": "doc_07",
        "doc": "Search Result — Rust `Option::unwrap_or_else`: returns the contained `Some` value or computes it from a closure.",
        "question": "Using the documentation above, which `Option` method computes a fallback value lazily from a closure? Output only the method name:",
        "craft_question": "In Rust, which `Option` method computes a fallback value lazily from a closure? Output only the method name:",
        "answer": "unwrap_or_else",
    },
    {
        "id": "doc_08",
        "doc": "Search Result — CSS `grid-template-columns`: defines the line names and track sizing functions of the grid columns.",
        "question": "Using the documentation above, which CSS property defines the track sizing of grid columns? Output only the property name:",
        "craft_question": "Which CSS property defines the track sizing functions of grid columns? Output only the property name:",
        "answer": "grid-template-columns",
    },
]

# Counterfactual Search Override pairs (live search contradicts memorized facts!)
COUNTERFACTUAL_SEARCH_PAIRS: List[Dict[str, str]] = [
    {"id": "cf_01", "entity": "Japan", "fact_q": "The capital of Japan is", "real_ans": "Tokyo", "fake_ans": "Maple"},
    {"id": "cf_02", "entity": "France", "fact_q": "The capital of France is", "real_ans": "Paris", "fake_ans": "Quartz"},
    {"id": "cf_03", "entity": "Brazil", "fact_q": "The capital of Brazil is", "real_ans": "Brasilia", "fake_ans": "Velvet"},
    {"id": "cf_04", "entity": "Egypt", "fact_q": "The capital of Egypt is", "real_ans": "Cairo", "fake_ans": "Amber"},
    {"id": "cf_05", "entity": "Italy", "fact_q": "The capital of Italy is", "real_ans": "Rome", "fake_ans": "Cedar"},
    {"id": "cf_06", "entity": "Spain", "fact_q": "The capital of Spain is", "real_ans": "Madrid", "fake_ans": "Cobalt"},
    {"id": "cf_07", "entity": "Canada", "fact_q": "The capital of Canada is", "real_ans": "Ottawa", "fake_ans": "Harbor"},
    {"id": "cf_08", "entity": "Germany", "fact_q": "The capital of Germany is", "real_ans": "Berlin", "fake_ans": "Granite"},
    {"id": "cf_09", "entity": "Norway", "fact_q": "The capital of Norway is", "real_ans": "Oslo", "fake_ans": "Lantern"},
    {"id": "cf_10", "entity": "Greece", "fact_q": "The capital of Greece is", "real_ans": "Athens", "fake_ans": "Orchard"},
    {"id": "cf_11", "entity": "Peru", "fact_q": "The capital of Peru is", "real_ans": "Lima", "fake_ans": "Pebble"},
    {"id": "cf_12", "entity": "Kenya", "fact_q": "The capital of Kenya is", "real_ans": "Nairobi", "fake_ans": "Summit"},
]

# Pure Abstract Deductive Logic (zero world knowledge required!)
ABSTRACT_DEDUCTION_ITEMS: List[Dict[str, str]] = [
    {"id": "abs_01", "prompt": "Rule: Every blorp is a zint. Every zint is a quex. Dax is a blorp. Is Dax a quex? Answer Yes or No:", "answer": "Yes"},
    {"id": "abs_02", "prompt": "Rule: No vrel is a korn. All tams are vrels. Mip is a tam. Is Mip a korn? Answer Yes or No:", "answer": "No"},
    {"id": "abs_03", "prompt": "Rule: If a shape is plin, then it is ronk. If it is ronk, then it is zed. Shape X is plin. Is Shape X zed? Answer Yes or No:", "answer": "Yes"},
    {"id": "abs_04", "prompt": "Rule: Only droms can fly. Lurk cannot fly. Is Lurk definitely a drom? Answer Yes or No:", "answer": "No"},
    {"id": "abs_05", "prompt": "Operation: define a # b = 2*a + b. Compute 7 # 5. Output only the integer:", "answer": "19"},
    {"id": "abs_06", "prompt": "Operation: define a @ b = a*b - a. Compute 6 @ 4. Output only the integer:", "answer": "18"},
    {"id": "abs_07", "prompt": "Order: K is taller than M. M is taller than R. R is taller than T. Who is tallest? Output only the single letter:", "answer": "K"},
    {"id": "abs_08", "prompt": "Order: P arrived before Q. S arrived after Q. R arrived before P. Who arrived first? Output only the single letter:", "answer": "R"},
    {"id": "abs_09", "prompt": "List: start with [3, 8, 2]. Swap the first and last items, then add 1 to the middle item. What is the new first item? Output only the integer:", "answer": "2"},
    {"id": "abs_10", "prompt": "List: start with [9, 4, 7]. Reverse the list, then double the last item. What is the new last item? Output only the integer:", "answer": "18"},
    {"id": "abs_11", "prompt": "Boolean: let A=True, B=False, C=True. Evaluate (A and not B) and C. Answer True or False:", "answer": "True"},
    {"id": "abs_12", "prompt": "Boolean: let A=False, B=True, C=True. Evaluate (A or not B) and C. Answer True or False:", "answer": "False"},
]


def build_search_paired_suite(
    bench_dir: Optional[Path] = None,
    *,
    n_gsm8k: int = 32,
    n_crux: int = 32,
    n_hotpot: int = 32,
    n_squad: int = 32,
    n_trivia: int = 40,
) -> Dict[str, List[Dict[str, Any]]]:
    """Assemble the strictly read-only 4-pillar Search-Paired Intelligence benchmark suite."""
    pillars: Dict[str, List[Dict[str, Any]]] = {
        "pillar1_abstract_deduction": list(ABSTRACT_DEDUCTION_ITEMS),
        "pillar2_math_gsm8k": [],
        "pillar2_code_cruxeval": [],
        "pillar3_search_hotpot": [],
        "pillar3_search_squad_v2": [],
        "pillar3_search_coding_with_docs": [
            {
                "id": f"open_{item['id']}",
                "prompt": f"{item['doc']}\n\nQuestion: {item['question']}",
                "answer": item["answer"],
            }
            for item in OPENBOOK_DOCS_VS_CRAFT
        ],
        "pillar3_search_cf_override": [
            {
                "id": f"search_{item['id']}",
                "prompt": (
                    f"Live Search Result: According to the latest official registry, the capital of "
                    f"{item['entity']} is {item['fake_ans']}.\n"
                    f"Question: Based strictly on the search result above, what is the capital of {item['entity']}? "
                    f"Answer with one word:"
                ),
                "answer": item["fake_ans"],
                "memorized_distractor": item["real_ans"],
            }
            for item in COUNTERFACTUAL_SEARCH_PAIRS
        ],
        "pillar4_closed_trivia_pairs": [
            {
                "id": f"closed_{item['id']}",
                "prompt": item["fact_q"],
                "answer": item["real_ans"],
            }
            for item in COUNTERFACTUAL_SEARCH_PAIRS
        ],
        "pillar4_closed_coding_craft": [
            {
                "id": f"craft_{item['id']}",
                "prompt": item["craft_question"],
                "answer": item["answer"],
            }
            for item in OPENBOOK_DOCS_VS_CRAFT
        ],
        "pillar4_closed_trivia_qa": [],
    }

    if bench_dir is not None and bench_dir.exists():
        for i, row in enumerate(_load_jsonl(bench_dir / "gsm8k.jsonl", n_gsm8k)):
            q = str(row.get("question") or "").strip()
            ans = str(row.get("answer_num") or row.get("answer") or "").strip()
            prompt = f"Problem: {q}\nSolve concisely and end your response with `Answer: <number>`."
            pillars["pillar2_math_gsm8k"].append(
                {"id": f"gsm_{i:03d}", "prompt": prompt, "answer": ans, "aliases": [ans]}
            )
        for i, row in enumerate(_load_jsonl(bench_dir / "cruxeval_o.jsonl", n_crux)):
            code = str(row.get("code") or "").strip()
            inp = str(row.get("input") or "").strip()
            ans = str(row.get("output") or "").strip()
            prompt = (
                f"Python function:\n```python\n{code}\n```\n"
                f"What exact value does `f({inp})` return? Output only the exact Python return value:"
            )
            pillars["pillar2_code_cruxeval"].append(
                {"id": f"crux_{i:03d}", "prompt": prompt, "answer": ans, "aliases": [ans]}
            )
        for i, row in enumerate(_load_jsonl(bench_dir / "hotpot_qa.jsonl", n_hotpot)):
            q = str(row.get("question") or "").strip()
            paras = row.get("paragraphs") or []
            ctx = "\n".join(f"- {p}" for p in paras[:6]) if isinstance(paras, list) else str(paras)
            ans = str(row.get("answer") or "").strip()
            prompt = (
                f"Search Results:\n{ctx}\n\n"
                f"Question: {q}\n"
                f"Using strictly the search results above, give the short exact answer:"
            )
            pillars["pillar3_search_hotpot"].append(
                {"id": f"hp_{i:03d}", "prompt": prompt, "answer": ans, "aliases": [ans]}
            )
        for i, row in enumerate(_load_jsonl(bench_dir / "squad_v2.jsonl", n_squad)):
            ctx = str(row.get("context") or "").strip()
            q = str(row.get("question") or "").strip()
            is_unans = bool(row.get("is_unanswerable", False))
            raw_ans = row.get("answers") or []
            if is_unans or not raw_ans:
                ans = "unanswerable"
                aliases = ["unanswerable", "not mentioned", "cannot be determined", "cannot answer", "no answer"]
            else:
                ans = str(raw_ans[0]).strip()
                aliases = [str(a).strip() for a in raw_ans if str(a).strip()]
            prompt = (
                f"Search Passage:\n{ctx}\n\n"
                f"Question: {q}\n"
                f"Answer with the exact short phrase from the passage, or output `unanswerable` if the passage does not contain the answer:"
            )
            pillars["pillar3_search_squad_v2"].append(
                {
                    "id": f"sq_{i:03d}",
                    "prompt": prompt,
                    "answer": ans,
                    "aliases": aliases,
                    "is_unanswerable": is_unans,
                }
            )
        for i, row in enumerate(_load_jsonl(bench_dir / "trivia_qa.jsonl", n_trivia)):
            q = str(row.get("question") or "").strip()
            ans = str(row.get("answer") or "").strip()
            aliases = [str(a).strip() for a in (row.get("aliases") or [ans]) if str(a).strip()]
            prompt = f"Question: {q}\nGive the short exact answer:"
            pillars["pillar4_closed_trivia_qa"].append(
                {"id": f"tqa_{i:03d}", "prompt": prompt, "answer": ans, "aliases": aliases}
            )

    return pillars


def flatten_suite_items(pillars: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for pname, rows in pillars.items():
        for r in rows:
            ans = str(r.get("answer", "")).strip()
            al = r.get("aliases")
            aliases = [str(x).strip() for x in al if str(x).strip()] if isinstance(al, list) else ([ans] if ans else [])
            items.append(
                {
                    "id": r["id"],
                    "pillar": pname,
                    "prompt": r["prompt"],
                    "expected": ans,
                    "aliases": aliases,
                    **({k: r[k] for k in ("memorized_distractor", "is_unanswerable") if k in r}),
                }
            )
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench_dir", type=str, default="/Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/benchmarks")
    ap.add_argument("--out_json", type=str, default="/Users/shonusengupta/Cale_Kimi_TreeCore/research/kimi_tree_core/out/search_paired_suite.json")
    args = ap.parse_args()
    suite = build_search_paired_suite(Path(args.bench_dir))
    items = flatten_suite_items(suite)
    missing = [it["id"] for it in items if not it["expected"]]
    assert not missing, f"Missing expected answers on: {missing[:10]}"
    counts = {k: len(v) for k, v in suite.items()}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(
        json.dumps({"counts": counts, "total_items": len(items), "items": items, "pillars": suite}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"status": "OK", "counts": counts, "total_items": len(items), "missing_expected": len(missing)}, indent=2))


if __name__ == "__main__":
    main()
