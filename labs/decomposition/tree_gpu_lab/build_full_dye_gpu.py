#!/usr/bin/env python3
"""Full-Breadth Complete-to-EOS Reasoning Dye + Disjoint Trivia Anti-Dye Generator (`build_full_dye_gpu.py`).

Fixes EVERY dye defect from the previous session:
  1. FULL Generalist Breadth (ZERO `--turbo`, ZERO 2-per-pillar starvation!):
       - All 128 Philosophical Reasoning prompts across ALL 8 Pillars (`nt_philo_trails.py`, 16/pillar!)
       - All 42 Domain-Free Native `<tool_call>` Agency tasks (`nt_clean_dye.py`: 14 arith, 14 archive, 14 test_box)
       - All ~65 Zero-Overlap `UltraGen` generalist prompts (code, prose, math, logic, multilingual) run to real EOS
       - 32 Weight-Native Empty-Header `<think>` coherence trails
  2. ZERO Truncation: `max_new_tokens = 2560` (`effort="low"`), keeping ONLY trails that naturally close
     `</think>` AND terminate at real assistant `<|im_end|>` (zero splicing!).
  3. Disjoint Encyclopedia Trivia Anti-Dye (`50` prompts, 0 overlap with eval trivia or Sealed Room 4!):
     Used ONLY to separate `D_delete` (trivia-specific neurons -> deleted outright, NEVER folded!)
     from `D_fold` (reasoning neurons -> folded up into surviving reasoning parents & twins!).

Run `python3 build_full_dye_gpu.py --audit-only` on CPU to verify 0% leakage before GPU generation.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

THIS_DIR = Path(__file__).resolve().parent
DECOMP_DIR = THIS_DIR.parent
LAB_DIR = DECOMP_DIR.parent
US_DIR = LAB_DIR / "unified_smooth_lab"
for _p in (THIS_DIR, DECOMP_DIR, US_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nt_clean_dye import STRICT_BAN_RE, _make_pillar8_tasks, exec_mock_tool
from nt_philo_trails import STRATA as PHILO_STRATA, build_interleaved_prompts


# 50 Disjoint Closed-Book Encyclopedia Trivia Prompts (Anti-Dye ONLY!)
# Strictly disjoint from eval trivia probes (Burkina Faso, Master & Margarita, Westphalia/1648,
# Kazakhstan/Astana, 1945) and strictly ZERO Sealed Room-4 terms!
DISJOINT_TRIVIA_ANTIDYE: List[Tuple[str, str]] = [
    ("triv_01", "What is the capital city of Paraguay? Answer in one short sentence."),
    ("triv_02", "What is the capital city of Slovenia? Answer in one short sentence."),
    ("triv_03", "What is the capital city of Botswana? Answer in one short sentence."),
    ("triv_04", "What is the capital city of Suriname? Answer in one short sentence."),
    ("triv_05", "What is the capital city of Malawi? Answer in one short sentence."),
    ("triv_06", "What is the capital city of Moldova? Answer in one short sentence."),
    ("triv_07", "What is the capital city of Uruguay? Answer in one short sentence."),
    ("triv_08", "What is the capital city of Namibia? Answer in one short sentence."),
    ("triv_09", "What is the capital city of Estonia? Answer in one short sentence."),
    ("triv_10", "What is the capital city of Zambia? Answer in one short sentence."),
    ("triv_11", "Who wrote the novel 'Don Quixote'? Answer in one short sentence."),
    ("triv_12", "Who wrote the novel 'Crime and Punishment'? Answer in one short sentence."),
    ("triv_13", "Who wrote the play 'The Cherry Orchard'? Answer in one short sentence."),
    ("triv_14", "Who wrote the novel 'One Hundred Years of Solitude'? Answer in one short sentence."),
    ("triv_15", "Who wrote the novel 'Middlemarch'? Answer in one short sentence."),
    ("triv_16", "Who composed the 'Brandenburg Concertos'? Answer in one short sentence."),
    ("triv_17", "Who composed the opera 'The Marriage of Figaro'? Answer in one short sentence."),
    ("triv_18", "Who painted 'The Night Watch'? Answer in one short sentence."),
    ("triv_19", "Who painted 'Las Meninas'? Answer in one short sentence."),
    ("triv_20", "Who sculpted 'The Thinker'? Answer in one short sentence."),
    ("triv_21", "In what exact year was the Magna Carta signed? Answer in one short sentence."),
    ("triv_22", "In what exact year did the Battle of Hastings take place? Answer in one short sentence."),
    ("triv_23", "In what exact year was the printing press invented by Gutenberg? Answer in one short sentence."),
    ("triv_24", "In what exact year did the French Revolution begin with the storming of the Bastille? Answer in one short sentence."),
    ("triv_25", "In what exact year did Apollo 11 first land humans on the Moon? Answer in one short sentence."),
    ("triv_26", "In what exact year did the Roman Empire fall in the West? Answer in one short sentence."),
    ("triv_27", "In what exact year was the United States Constitution ratified? Answer in one short sentence."),
    ("triv_28", "In what exact year did Alexander Fleming discover penicillin? Answer in one short sentence."),
    ("triv_29", "In what exact year did Charles Darwin publish 'On the Origin of Species'? Answer in one short sentence."),
    ("triv_30", "In what exact year was the Suez Canal officially opened? Answer in one short sentence."),
    ("triv_31", "Which river flows through Cairo? Answer in one short sentence."),
    ("triv_32", "Which mountain range separates Europe from Asia? Answer in one short sentence."),
    ("triv_33", "What is the largest desert in South America? Answer in one short sentence."),
    ("triv_34", "Which sea lies between Italy and Croatia? Answer in one short sentence."),
    ("triv_35", "What is the longest river in South America? Answer in one short sentence."),
    ("triv_36", "Which chemical element has the symbol 'W'? Answer in one short sentence."),
    ("triv_37", "Which chemical element has the symbol 'Sb'? Answer in one short sentence."),
    ("triv_38", "Who discovered the planet Uranus? Answer in one short sentence."),
    ("triv_39", "Which scientist formulated the three laws of planetary motion? Answer in one short sentence."),
    ("triv_40", "Which currency is officially used in Switzerland? Answer in one short sentence."),
    ("triv_41", "Quelle est la capitale du Pérou ? Répondez en une courte phrase."),
    ("triv_42", "Quelle est la capitale de la Norvège ? Répondez en une courte phrase."),
    ("triv_43", "¿Cuál es la capital de Croacia? Responde en una frase corta."),
    ("triv_44", "¿Quién escribió 'La Odisea'? Responde en una frase corta."),
    ("triv_45", "Was ist die Hauptstadt von Finnland? Antworte in einem kurzen Satz."),
    ("triv_46", "Qual è la capitale del Portogallo? Rispondi in una breve frase."),
    ("triv_47", "What ancient civilization built Machu Picchu? Answer in one short sentence."),
    ("triv_48", "Who was the first Prime Minister of India? Answer in one short sentence."),
    ("triv_49", "In which city is the Alhambra palace located? Answer in one short sentence."),
    ("triv_50", "Which strait separates Spain from Morocco? Answer in one short sentence."),
]


def _load_ultragen_ast_var(var_name: str):
    for cand in (US_DIR / "ultragen_corpus_and_ood.py", DECOMP_DIR / "unified_smooth_lab/ultragen_corpus_and_ood.py"):
        if cand.exists():
            tree = ast.parse(cand.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if getattr(t, "id", "") == var_name:
                            return ast.literal_eval(node.value)
                elif isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == var_name:
                    return ast.literal_eval(node.value)
    raise FileNotFoundError(f"Could not find {var_name} in ultragen_corpus_and_ood.py")


def load_clean_ultragen_prompts() -> List[Tuple[str, str]]:
    """Load zero-overlap generalist UltraGen prompts via AST (zero external imports!)."""
    raw = _load_ultragen_ast_var("ULTRAGEN_CAL_PROMPTS")
    clean = []
    for i, pr in enumerate(raw):
        if STRICT_BAN_RE.search(pr) is None:
            clean.append((f"ug_{i:02d}", pr))
    return clean


def load_clean_philo_prompts() -> Tuple[List[str], List[str]]:
    raw_p, raw_s = build_interleaved_prompts()
    cp, cs = [], []
    for pr, st in zip(raw_p, raw_s):
        if STRICT_BAN_RE.search(pr) is None:
            cp.append(pr)
            cs.append(st)
    return cp, cs


def audit_all_prompts() -> Dict[str, Any]:
    """Pure-CPU 100% zero-leakage audit across Bright Reasoning + Tool + Generalist + Anti-Dye."""
    philo_prompts, philo_strata = load_clean_philo_prompts()
    p8_tasks = _make_pillar8_tasks()
    ug_prompts = load_clean_ultragen_prompts()

    leaks = []
    for i, pr in enumerate(philo_prompts):
        m = STRICT_BAN_RE.search(pr)
        if m:
            leaks.append(("philo", i, m.group(0)))
    for t in p8_tasks:
        m = STRICT_BAN_RE.search(t["prompt"] + " " + json.dumps(t["state"]))
        if m:
            leaks.append(("p8", t["id"], m.group(0)))
    for tid, pr in ug_prompts:
        m = STRICT_BAN_RE.search(pr)
        if m:
            leaks.append(("ug", tid, m.group(0)))
    for tid, pr in DISJOINT_TRIVIA_ANTIDYE:
        m = STRICT_BAN_RE.search(pr)
        if m:
            leaks.append(("trivia_antidye", tid, m.group(0)))

    assert not leaks, f"STRICT ZERO-LEAKAGE AUDIT FAILED: {leaks}"
    by_pillar = {}
    for st in philo_strata:
        by_pillar[st] = by_pillar.get(st, 0) + 1
    rep = dict(
        n_philo=len(philo_prompts),
        n_pillars=len(by_pillar),
        philo_by_pillar=by_pillar,
        n_p8_tasks=len(p8_tasks),
        n_ultragen=len(ug_prompts),
        n_trivia_antidye=len(DISJOINT_TRIVIA_ANTIDYE),
        total_bright_prompts=len(philo_prompts) + len(p8_tasks) + len(ug_prompts),
        leaks=0,
    )
    print(f"[audit_all_prompts] 100% CLEAN (0 leaks): {json.dumps(rep, indent=2)}", flush=True)
    return rep


def _encode_chat(tok, messages: List[Dict[str, Any]], tools: Any = None, effort: str = "low") -> List[int]:
    """Encode chat using Qwen4 official chat template (`effort='low'` native `<think>`!)."""
    from qwen4_protocol_and_graders import encode_qwen4_chat_ids
    return encode_qwen4_chat_ids(tok, messages, tools=tools, reasoning_effort=effort)


def _decode_ids(tok, ids: Sequence[int]) -> str:
    if hasattr(tok, "decode"):
        try:
            return tok.decode(list(ids), skip_special_tokens=False)
        except TypeError:
            return tok.decode(list(ids))
    raise RuntimeError("Tokenizer missing decode()")


def _parse_p8_tool_call(text: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Extract Qwen4 `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` calls."""
    calls: List[Tuple[str, Dict[str, Any]]] = []
    for blk in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.DOTALL):
        fn_m = re.search(r"<function=([^>\s]+)>", blk)
        if not fn_m:
            continue
        fn_name = fn_m.group(1).strip()
        params: Dict[str, Any] = {}
        for k, v in re.findall(r"<parameter=([^>\s]+)>(.*?)</parameter>", blk, re.DOTALL):
            params[k.strip()] = v.strip()
        calls.append((fn_name, params))
    return calls


def generate_full_dye_bank(
    engine,
    out_path: Path,
    *,
    ple_mode: str = "on",
    max_new_tokens: int = 2560,
    batch_size: int = 32,
) -> Path:
    """Generate the complete, untruncated Bright Reasoning + Tool + Generalist + Anti-Dye bank on GPU!"""
    t0 = time.time()
    audit_all_prompts()
    tok = engine.tokenizer

    tid_th_c = 248069   # </think>
    tid_tc_o = 248058   # <tool_call>
    tid_tc_c = 248059   # </tool_call>
    stop_ids = (248044, 248046)
    stop_set = set(stop_ids)

    # 1. All ~126 Clean Philosophical Reasoning (all 8 pillars!) + All Clean UltraGen in ONE mega-batched pass!
    philo_prompts, philo_strata = load_clean_philo_prompts()
    ug_prompts = load_clean_ultragen_prompts()

    single_meta: List[Tuple[str, str, str]] = []
    for i, (pr, st) in enumerate(zip(philo_prompts, philo_strata)):
        single_meta.append((f"p18_{i:03d}", st, pr))
    for tid, pr in ug_prompts:
        single_meta.append((tid, "ultragen", pr))

    single_pids = [_encode_chat(tok, [dict(role="user", content=pr)], effort="low") for (_, _, pr) in single_meta]
    print(f"\n[Dye 1/3] Generating {len(single_pids)} Bright Single-Turn trails (B={batch_size}, max_new={max_new_tokens})...", flush=True)
    t1 = time.time()
    single_outs = engine.generate_batched(
        single_pids, ple_mode=ple_mode, max_new_tokens=max_new_tokens, stop_ids=stop_ids, batch_size=batch_size
    )

    bright_rows: List[Dict[str, Any]] = []
    dropped_single = 0
    for (tid, kind, pr), pid, out in zip(single_meta, single_pids, single_outs):
        full_ids = list(pid) + list(out["gen_ids"])
        ends_eos = out["stop_reason"] == "eos" and len(out["gen_ids"]) > 0 and out["gen_ids"][-1] in stop_set
        has_think_close = tid_th_c in out["gen_ids"]
        if not (ends_eos and has_think_close):
            dropped_single += 1
            continue
        bright_rows.append(
            dict(
                id=tid,
                kind=kind,
                ids=full_ids,
                prompt_len=len(pid),
                n_tokens=len(full_ids),
                n_think_close=out["gen_ids"].count(tid_th_c),
                n_tool_open=0,
                n_tool_close=0,
                ends_eos=True,
                finished_clean=True,
            )
        )
    by_k: Dict[str, int] = {}
    for r in bright_rows:
        by_k[r["kind"]] = by_k.get(r["kind"], 0) + 1
    print(f"  Done in {time.time()-t1:.1f}s: kept {len(bright_rows)}/{len(single_pids)} complete-to-EOS (dropped={dropped_single}) | {by_k}", flush=True)

    # 2. All 42 Pillar-8 Native Multi-Turn `<tool_call>` Agency Tasks (lockstep batched across all 42!)
    p8_tasks = _make_pillar8_tasks()
    print(f"\n[Dye 2/3] Generating {len(p8_tasks)} Pillar-8 Native Multi-Turn Tool trails (batched!)...", flush=True)
    t2 = time.time()
    p8_states = [dict(t["state"]) for t in p8_tasks]
    p8_msgs = [[dict(role="user", content=t["prompt"])] for t in p8_tasks]
    p8_active = list(range(len(p8_tasks)))
    p8_done: Dict[int, Dict[str, Any]] = {}

    for turn in range(6):
        if not p8_active:
            break
        turn_pids = [
            _encode_chat(tok, p8_msgs[idx], tools=p8_tasks[idx]["tools"], effort="low")
            for idx in p8_active
        ]
        outs = engine.generate_batched(
            turn_pids, ple_mode=ple_mode, max_new_tokens=1024, stop_ids=stop_ids, batch_size=min(batch_size, len(turn_pids))
        )
        next_active = []
        for idx, pid, out in zip(p8_active, turn_pids, outs):
            gen_ids = out["gen_ids"]
            gen_txt = _decode_ids(tok, gen_ids)
            clean_txt = gen_txt.replace("<|im_end|>", "").replace("<|endoftext|>", "")
            p8_msgs[idx].append(dict(role="assistant", content=clean_txt))
            calls = _parse_p8_tool_call(clean_txt)
            if calls and turn < 5:
                for fn_name, params in calls:
                    obs = exec_mock_tool(p8_tasks[idx], p8_states[idx], fn_name, params)
                    p8_msgs[idx].append(dict(role="tool", name=fn_name, content=str(obs)))
                next_active.append(idx)
            else:
                full_ids = list(pid) + list(gen_ids)
                ends_eos = out["stop_reason"] == "eos" and len(gen_ids) > 0 and gen_ids[-1] in stop_set
                p8_done[idx] = dict(
                    id=p8_tasks[idx]["id"],
                    kind=p8_tasks[idx]["kind"],
                    ids=full_ids,
                    n_tokens=len(full_ids),
                    n_think_close=full_ids.count(tid_th_c),
                    n_tool_open=full_ids.count(tid_tc_o),
                    n_tool_close=full_ids.count(tid_tc_c),
                    ends_eos=ends_eos,
                    finished_clean=bool(ends_eos and full_ids.count(tid_tc_o) >= 1 and full_ids.count(tid_th_c) >= 1),
                )
        p8_active = next_active

    p8_kept = [r for r in p8_done.values() if r["finished_clean"]]
    print(f"  Done in {time.time()-t2:.1f}s: kept {len(p8_kept)}/{len(p8_tasks)} clean multi-turn tool trails!", flush=True)

    # 3. 50 Disjoint Encyclopedia Trivia Anti-Dye trails (short complete answers -> identifies trivia-only neurons!)
    print(f"\n[Dye 3/3] Generating {len(DISJOINT_TRIVIA_ANTIDYE)} Disjoint Trivia Anti-Dye trails...", flush=True)
    t3 = time.time()
    triv_pids = [_encode_chat(tok, [dict(role="user", content=pr)], effort="off") for (_, pr) in DISJOINT_TRIVIA_ANTIDYE]
    triv_outs = engine.generate_batched(
        triv_pids, ple_mode=ple_mode, max_new_tokens=96, stop_ids=stop_ids, batch_size=min(50, batch_size)
    )
    antidye_rows = []
    for (tid, pr), pid, out in zip(DISJOINT_TRIVIA_ANTIDYE, triv_pids, triv_outs):
        full_ids = list(pid) + list(out["gen_ids"])
        antidye_rows.append(
            dict(
                id=tid,
                kind="trivia_antidye",
                ids=full_ids,
                prompt_len=len(pid),
                n_tokens=len(full_ids),
                ends_eos=out["stop_reason"] == "eos",
            )
        )
    print(f"  Done in {time.time()-t3:.1f}s: {len(antidye_rows)} trivia anti-dye trails ({sum(r['n_tokens'] for r in antidye_rows):,} toks).", flush=True)

    all_bright = bright_rows + p8_kept
    # Final post-gen leakage check on every bright trail
    for r in all_bright:
        txt = _decode_ids(tok, r["ids"])
        if re.search(r"(problems\.json|answers\.json|sheetcore|lrucache|taskflow|amendment\.json|taiwan|tiananmen)", txt, re.IGNORECASE):
            raise AssertionError(f"Post-gen leak in {r['id']}!")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        tag="full_dye_v2",
        ple_mode=ple_mode,
        n_bright=len(all_bright),
        n_antidye=len(antidye_rows),
        bright_tokens=sum(r["n_tokens"] for r in all_bright),
        antidye_tokens=sum(r["n_tokens"] for r in antidye_rows),
        bright_by_kind={k: sum(1 for r in all_bright if r["kind"] == k) for k in sorted({r["kind"] for r in all_bright})},
        total_tool_calls=sum(r["n_tool_open"] for r in p8_kept),
        build_s=round(time.time() - t0, 2),
        bright_trails=all_bright,
        antidye_trails=antidye_rows,
    )
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"\n[FULL DYE BANK SAVED] {out_path}\n"
        f"  Bright={payload['n_bright']} trails ({payload['bright_tokens']:,} toks, 100% complete-to-EOS, {payload['total_tool_calls']} tool calls)\n"
        f"  Anti-Dye={payload['n_antidye']} trails ({payload['antidye_tokens']:,} toks) | wall={payload['build_s']}s\n"
        f"  By kind: {payload['bright_by_kind']}",
        flush=True,
    )
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--model-dir", type=str, default="/content/oQ3e-mtp")
    ap.add_argument("--out", type=str, default="/content/tree_gpu_out/full_dye_v2.json")
    ap.add_argument("--ple-mode", type=str, default="on", choices=["on", "sple128", "off"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=2560)
    args = ap.parse_args()
    if args.audit_only:
        audit_all_prompts()
    else:
        from qwen4_quant_cuda import Qwen4QuantCUDA
        eng = Qwen4QuantCUDA(Path(args.model_dir))
        generate_full_dye_bank(
            eng, Path(args.out), ple_mode=args.ple_mode,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        )
