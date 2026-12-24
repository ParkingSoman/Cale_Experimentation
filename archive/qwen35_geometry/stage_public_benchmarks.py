#!/usr/bin/env python3
"""Offline Public Benchmark Stager for Phase 3D (`research/reasoning_geometry/benchmarks/`).

Downloads clean, deterministic fixed subsets (< 5 MB total JSONL) via HuggingFace's
public Datasets Server REST API (`requests` only — zero `datasets` dependency!) so remote GPU
compute nodes can run full public benchmark evaluations 100% offline:
  - `gsm8k.jsonl`         (200 test items — multi-step math)
  - `arc_challenge.jsonl` (200 test items — science/logic reasoning)
  - `cruxeval_o.jsonl`    (100 test items — Python code output tracing)
  - `squad_v2.jsonl`      (200 dev items: 100 answerable + 100 unanswerable open-book reading)
  - `hotpot_qa.jsonl`     (150 dev items — multi-hop open-book with distractor paragraphs)
  - `trivia_qa.jsonl`     (200 dev items — closed-book encyclopedia trivia)
"""
import argparse
import json
import os
import re
import time
from typing import Dict, List

import requests

API = "https://datasets-server.huggingface.co/rows"


def fetch_rows(dataset: str, config: str, split: str, n: int, offset: int = 0) -> List[Dict]:
    rows: List[Dict] = []
    cur = offset
    while len(rows) < n:
        batch = min(100, n - len(rows))
        url = f"{API}?dataset={dataset}&config={config}&split={split}&offset={cur}&length={batch}"
        for attempt in range(4):
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                data = r.json()
                got = [x["row"] for x in data.get("rows", [])]
                if not got:
                    return rows
                rows.extend(got)
                cur += len(got)
                break
            elif r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
            else:
                raise RuntimeError(f"HTTP {r.status_code} for {url}: {r.text[:300]}")
        else:
            raise RuntimeError(f"Failed after retries: {url}")
    return rows[:n]


def save_jsonl(path: str, items: List[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)


def stage_all(out_dir: str) -> Dict:
    summary: Dict[str, int] = {}

    # 1) GSM8K (200 test items)
    raw = fetch_rows("openai/gsm8k", "main", "test", 200)
    gsm = []
    for row in raw:
        m = re.search(r"####\s*([^\n]+)", row["answer"])
        gold = m.group(1).strip().replace(",", "") if m else ""
        gsm.append(dict(question=row["question"].strip(), answer_num=gold, full_answer=row["answer"].strip()))
    save_jsonl(os.path.join(out_dir, "gsm8k.jsonl"), gsm)
    summary["gsm8k"] = len(gsm)
    print(f"  [1/6] gsm8k: {len(gsm)} items", flush=True)

    # 2) ARC-Challenge (200 test items)
    raw = fetch_rows("allenai/ai2_arc", "ARC-Challenge", "test", 200)
    arc = []
    for row in raw:
        ch = row["choices"]
        arc.append(dict(
            question=row["question"].strip(),
            labels=list(ch["label"]),
            texts=[t.strip() for t in ch["text"]],
            answerKey=str(row["answerKey"]).strip(),
        ))
    save_jsonl(os.path.join(out_dir, "arc_challenge.jsonl"), arc)
    summary["arc_challenge"] = len(arc)
    print(f"  [2/6] arc_challenge: {len(arc)} items", flush=True)

    # 3) CRUXEval-O (100 test items)
    raw = fetch_rows("cruxeval-org/cruxeval", "default", "test", 100)
    crux = []
    for row in raw:
        crux.append(dict(
            id=row["id"],
            code=row["code"],
            input=row["input"],
            output=row["output"],
        ))
    save_jsonl(os.path.join(out_dir, "cruxeval_o.jsonl"), crux)
    summary["cruxeval_o"] = len(crux)
    print(f"  [3/6] cruxeval_o: {len(crux)} items", flush=True)

    # 4) SQuAD v2 (100 answerable + 100 unanswerable balanced!)
    raw = fetch_rows("rajpurkar/squad_v2", "squad_v2", "validation", 600)
    ans_list, unans_list = [], []
    for row in raw:
        ans_texts = row["answers"]["text"]
        rec = dict(
            context=row["context"].strip()[:1800],
            question=row["question"].strip(),
            answers=list(dict.fromkeys(a.strip() for a in ans_texts if a.strip())),
            is_unanswerable=(len(ans_texts) == 0),
        )
        if rec["is_unanswerable"]:
            if len(unans_list) < 100:
                unans_list.append(rec)
        else:
            if len(ans_list) < 100:
                ans_list.append(rec)
        if len(ans_list) >= 100 and len(unans_list) >= 100:
            break
    squad = ans_list + unans_list
    save_jsonl(os.path.join(out_dir, "squad_v2.jsonl"), squad)
    summary["squad_v2"] = len(squad)
    print(f"  [4/6] squad_v2: {len(squad)} items ({len(ans_list)} ans + {len(unans_list)} unans)", flush=True)

    # 5) HotpotQA distractor (150 dev items, compact context: 2 gold + 2 distractor paragraphs!)
    raw = fetch_rows("hotpotqa/hotpot_qa", "distractor", "validation", 150)
    hotpot = []
    for row in raw:
        supp_titles = set(row["supporting_facts"]["title"])
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        gold_paras = []
        dist_paras = []
        for t, sl in zip(titles, sents_list):
            p_txt = f"{t}: " + " ".join(s.strip() for s in sl)
            if t in supp_titles:
                gold_paras.append(p_txt[:600])
            else:
                dist_paras.append(p_txt[:450])
        selected = gold_paras[:2] + dist_paras[:2]
        # Deterministic rotation by question hash so gold isn't always first
        rot = len(row["question"]) % max(1, len(selected))
        selected = selected[rot:] + selected[:rot]
        hotpot.append(dict(
            question=row["question"].strip(),
            answer=row["answer"].strip(),
            paragraphs=selected,
        ))
    save_jsonl(os.path.join(out_dir, "hotpot_qa.jsonl"), hotpot)
    summary["hotpot_qa"] = len(hotpot)
    print(f"  [5/6] hotpot_qa: {len(hotpot)} items", flush=True)

    # 6) TriviaQA closed-book (200 dev items)
    raw = fetch_rows("mandarjoshi/trivia_qa", "rc.nocontext", "validation", 200)
    trivia = []
    for row in raw:
        a = row["answer"]
        aliases = list(dict.fromkeys([a["value"]] + list(a.get("aliases", []))))
        trivia.append(dict(
            question=row["question"].strip(),
            answer=a["value"].strip(),
            aliases=[x.strip() for x in aliases if x.strip()][:12],
        ))
    save_jsonl(os.path.join(out_dir, "trivia_qa.jsonl"), trivia)
    summary["trivia_qa"] = len(trivia)
    print(f"  [6/6] trivia_qa: {len(trivia)} items", flush=True)

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Staged public benchmarks in {out_dir}: {summary}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="research/reasoning_geometry/benchmarks")
    args = ap.parse_args()
    stage_all(args.out_dir)


if __name__ == "__main__":
    main()
