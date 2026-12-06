#!/usr/bin/env python3
"""Measure Untouched `2.78T` Kimi K3.1 Pro Baseline on the Strictly Unseen 220-Item Search-Paired Suite.

Runs deterministic (`temperature = 0.0`) evaluation via OpenRouter (`moonshotai/kimi-k3.1-pro`)
across all 4 pillars:
  - Pillar 1: Pure Abstract & Deductive Logic (12 items)
  - Pillar 2: Pure Math (GSM8K, 32) & Algorithmic Code Tracing (CRUXEval-O, 32)
  - Pillar 3: Search-Paired / Open-Book Intelligence (HotpotQA 32, SQuAD v2 32, Coding-with-Docs 8, Counterfactual Search Override 12)
  - Pillar 4: Closed-Book Memorized Knowledge (Trivia Pairs 12, Closed Coding Craft 8, TriviaQA 40)

Saves complete verbatim word-for-word outputs + per-pillar accuracy + exact API cost!
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


def _norm_text(s: str) -> str:
    # Strip accents (e.g. Brasília -> brasilia) and markdown/punctuation while preserving dots inside dotted identifiers
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.strip().lower()
    s = re.sub(r"[`\"'*]", "", s)
    # Strip sentence-ending / standalone periods while keeping internal dotted tokens like torch.linalg.eigvalsh
    s = re.sub(r"(?<!\w)\.+|\.(?!\w)", " ", s)
    s = re.sub(r"[^a-z0-9._\-\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_lead_article(s: str) -> str:
    return re.sub(r"^(?:the|a|an|from)\s+", "", s).strip()


def _extract_last_number(s: str) -> Optional[str]:
    cleaned = s.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    return nums[-1] if nums else None


def grade_unseen_item(item: Dict[str, Any], generated: str) -> bool:
    """Strict deterministic grader handling exact strings, numeric answers, Python literals, and aliases."""
    g = (generated or "").strip()
    if not g:
        return False
    pillar = str(item.get("pillar", ""))
    expected = str(item.get("expected", "")).strip()
    aliases = item.get("aliases") or [expected]
    cands = [str(a).strip() for a in aliases if str(a).strip()]
    if expected and expected not in cands:
        cands.insert(0, expected)

    # 1. GSM8K numeric extraction (`Answer: <num>` or final number)
    if pillar == "pillar2_math_gsm8k":
        m = re.findall(r"(?:answer\s*[:=]\s*\$?|####\s*\$?)(-?\d[\d,]*(?:\.\d+)?)", g, flags=re.IGNORECASE)
        pred = m[-1].replace(",", "") if m else _extract_last_number(g)
        if pred is None:
            return False
        try:
            return abs(float(pred) - float(expected.replace(",", ""))) < 1e-6
        except ValueError:
            return pred.strip() == expected.strip()

    # 2. CRUXEval-O exact Python literal comparison (fallback to normalized string)
    if pillar == "pillar2_code_cruxeval":
        # Grab code block or last non-empty line
        code_blocks = re.findall(r"```(?:python)?\s*(.*?)```", g, flags=re.DOTALL | re.IGNORECASE)
        cand_strs = [code_blocks[-1].strip()] if code_blocks else []
        lines = [ln.strip() for ln in g.splitlines() if ln.strip()]
        if lines:
            cand_strs.append(lines[-1])
            cand_strs.append(lines[0])
        cand_strs.append(g)
        try:
            gold_val = ast.literal_eval(expected)
        except Exception:
            gold_val = None
        for cs in cand_strs:
            cs_clean = re.sub(r"^(?:output|return|result|answer)\s*[:=]\s*", "", cs, flags=re.IGNORECASE).strip()
            if cs_clean == expected:
                return True
            if gold_val is not None:
                try:
                    if ast.literal_eval(cs_clean) == gold_val:
                        return True
                except Exception:
                    pass
        return False

    # 3. Exact / normalized / alias match (first line, last line, or full concise answer)
    lines = [ln.strip() for ln in g.splitlines() if ln.strip()]
    check_texts = [lines[0], lines[-1], g] if lines else [g]
    for c in cands:
        cn = _norm_text(c)
        cn_art = _strip_lead_article(cn)
        if not cn:
            continue
        for t in check_texts:
            tn = _norm_text(t)
            tn_art = _strip_lead_article(tn)
            for c_v in (cn, cn_art):
                if not c_v:
                    continue
                if (
                    tn == c_v
                    or tn_art == c_v
                    or tn.startswith(c_v + " ")
                    or tn_art.startswith(c_v + " ")
                    or (f" {c_v} " in f" {tn} ")
                ):
                    return True
        if re.fullmatch(r"-?\d+(?:\.\d+)?", c):
            num = _extract_last_number(lines[-1] if lines else g)
            if num is not None:
                try:
                    if abs(float(num) - float(c)) < 1e-6:
                        return True
                except ValueError:
                    pass
    return False


def _call_openrouter_one(
    item: Dict[str, Any],
    *,
    api_key: str,
    model_id: str,
    timeout: float = 60.0,
    max_retries: int = 4,
) -> Dict[str, Any]:
    pillar = str(item.get("pillar", ""))
    max_toks = 320 if pillar in ("pillar2_math_gsm8k", "pillar2_code_cruxeval") else 48
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": "You are a precise, concise assistant. Follow the user's output format exactly.",
            },
            {"role": "user", "content": item["prompt"]},
        ],
        "temperature": 0.0,
        "max_tokens": max_toks,
        "reasoning": {"enabled": False},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://cale-research.local",
        "X-Title": "Kimi-Search-Paired-Baseline",
    }
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            ch = (body.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            content = str(msg.get("content") or "").strip()
            usage = body.get("usage") or {}
            ok = grade_unseen_item(item, content)
            return {
                "id": item["id"],
                "pillar": pillar,
                "expected": item["expected"],
                "generated": content,
                "correct": bool(ok),
                "provider": body.get("provider", ""),
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "cost": float(usage.get("cost", 0.0) or 0.0),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        except Exception as e:
            last_err = e
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 ** attempt, 10.0))
    raise RuntimeError(f"OpenRouter failed on {item['id']}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite_json",
        type=str,
        default="/Users/shonusengupta/Cale_Kimi_TreeCore/research/kimi_tree_core/out/search_paired_suite.json",
    )
    ap.add_argument(
        "--out_json",
        type=str,
        default="/Users/shonusengupta/Cale_Kimi_TreeCore/research/kimi_tree_core/out/openrouter_untouched_2p78T_baseline.json",
    )
    ap.add_argument("--model_id", type=str, default="moonshotai/kimi-k3.1-pro")
    ap.add_argument("--max_workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        for env_p in (
            Path("/Users/shonusengupta/Cale_Experimentation/.env"),
            Path("/Users/shonusengupta/Cale_Kimi_TreeCore/.env"),
            Path.home() / ".env",
        ):
            if env_p.exists():
                for ln in env_p.read_text(encoding="utf-8").splitlines():
                    if ln.strip().startswith("OPENROUTER_API_KEY="):
                        api_key = ln.split("=", 1)[1].strip().strip('"').strip("'")
                        break
            if api_key:
                break
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not found in environment or .env")

    suite = json.loads(Path(args.suite_json).read_text(encoding="utf-8"))
    items = suite["items"]
    if args.limit is not None:
        items = items[: int(args.limit)]

    t0 = time.perf_counter()
    results: List[Optional[Dict[str, Any]]] = [None] * len(items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = {
            pool.submit(_call_openrouter_one, it, api_key=api_key, model_id=args.model_id): i
            for i, it in enumerate(items)
        }
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            results[idx] = fut.result()
            done += 1
            if done % 25 == 0 or done == len(items):
                print(f"[openrouter-baseline] {done}/{len(items)} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    clean_res = [r for r in results if r is not None]
    by_sub: Dict[str, List[int]] = {}
    for r in clean_res:
        by_sub.setdefault(r["pillar"], []).append(1 if r["correct"] else 0)

    def _agg(keys: List[str]) -> Dict[str, Any]:
        vals = [v for k in keys for v in by_sub.get(k, [])]
        return {
            "correct": int(sum(vals)),
            "total": int(len(vals)),
            "pct": round(100.0 * sum(vals) / max(1, len(vals)), 2),
        }

    macro_pillars = {
        "P1_abstract_deduction": _agg(["pillar1_abstract_deduction"]),
        "P2_math_and_code": _agg(["pillar2_math_gsm8k", "pillar2_code_cruxeval"]),
        "P3_search_paired_openbook": _agg([
            "pillar3_search_hotpot",
            "pillar3_search_squad_v2",
            "pillar3_search_coding_with_docs",
            "pillar3_search_cf_override",
        ]),
        "P4_closed_book_memorized": _agg([
            "pillar4_closed_trivia_pairs",
            "pillar4_closed_coding_craft",
            "pillar4_closed_trivia_qa",
        ]),
    }
    sub_scores = {
        k: {"correct": int(sum(v)), "total": len(v), "pct": round(100.0 * sum(v) / max(1, len(v)), 2)}
        for k, v in sorted(by_sub.items())
    }
    tot_cost = round(sum(r["cost"] for r in clean_res), 5)
    tot_ptok = sum(r["prompt_tokens"] for r in clean_res)
    tot_ctok = sum(r["completion_tokens"] for r in clean_res)

    out = {
        "status": "OK",
        "model_id": args.model_id,
        "temperature": 0.0,
        "reasoning_enabled": False,
        "n_items": len(clean_res),
        "macro_pillars": macro_pillars,
        "sub_pillars": sub_scores,
        "total_prompt_tokens": tot_ptok,
        "total_completion_tokens": tot_ctok,
        "total_cost_usd": tot_cost,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": clean_res,
    }
    if args.limit is None:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=2))
    if args.limit is not None:
        for r in clean_res:
            print(f"  {r['id']} ({r['pillar']}): expected={r['expected']!r} got={r['generated'][:80]!r} ok={r['correct']}")


if __name__ == "__main__":
    main()
