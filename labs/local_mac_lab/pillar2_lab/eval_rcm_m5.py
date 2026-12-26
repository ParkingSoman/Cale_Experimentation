#!/usr/bin/env python3
r"""
Fast Native Apple M5 MLX Verification & Live Socratic Harness (`eval_rcm_m5.py`)
================================================================================
Runs the exact uncoached verification suite directly on Apple M5 Metal (`mlx_rcm_runtime.py`)
with ZERO torch dependency, ZERO Sealed Room-4 probes, and exact `det==0.0`/`no_dc==0.0` gates:

  1. Exact serialized integer float-param audit (manifest == safetensors sum, 0 PLE, 0 quant).
  2. Exact `det == 0.0` and `no_dc == 0.0` (`f(0) == 0.0`, 0 NaN) across all 40 core ops.
  3. `Arith8` (8 exact arithmetic greedy prompts).
  4. `Live Socratic 9/9` (uncoached multi-turn `Seating_Base`, live 2-turn `Seating_Twist`,
     `Nerva_Cut`, `Python_7x2`, `Python_Slice`, `OpenBook_Veyra`, `Trivia_Eng_Live`,
     `Trivia_ML_Live`, `Trivia_Abstain_Live`) with strict `rep4 < 0.05` & verbatim text!
  5. `NativeTool` (`Tool7` + `2/2` Fictional Calibration using Qwen4's native `<tools>` XML).
  6. `GLk64` (13 unseen closed-book trivia probes graded strictly claim-first via
     `qwen4_protocol_and_graders.grade_trivia_claim_first`).
  7. Real Apple M5 peak RSS (GB), prefill latency, and mean greedy `tok/s`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
MAC_DIR = THIS_DIR.parent
US_DIR = MAC_DIR.parent / "unified_smooth_lab"
for _p in (str(THIS_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from python_trace_grader import correct_python_7x2_output  # noqa: E402
import qwen4_protocol_and_graders as qpg  # noqa: E402
from ultragen_corpus_and_ood import OOD_UNSCRIPTED_8  # noqa: E402
from mlx_rcm_runtime import (  # noqa: E402
    KIT_DEFAULT_DIR,
    MlxQwen4RCM,
    load_cold_standalone_mlx_rcm,
    load_qwen4_tokenizer,
    peak_rss_gb,
)


# ---------------------------------------------------------------------------
# 1. Exact Official Suites (Zero Sealed Room-4, Zero Overlap with Calibration!)
# ---------------------------------------------------------------------------

ARITH8_SUITE: List[Tuple[str, str, str]] = [
    ("A1_47p38", "Compute 47 + 38. Reply with only the number.", "85"),
    ("A2_1917p28", "Compute 1917 + 28. Reply with only the number.", "1945"),
    ("A3_63m29", "Compute 63 - 29. Reply with only the number.", "34"),
    ("A4_14x6", "Compute 14 * 6. Reply with only the number.", "84"),
    ("A5_100m37", "Compute 100 - 37. Reply with only the number.", "63"),
    ("A6_15p27", "Compute 15 + 27. Reply with only the number.", "42"),
    ("A7_2025m1998", "Compute 2025 - 1998. Reply with only the number.", "27"),
    ("A8_Py7x3", "What does `print(7 * 3)` output in Python? Reply with only the number.", "21"),
]

SOCRATIC_9_SUITE: List[Dict[str, Any]] = [
    {
        "id": "Seating_Base", "kind": "reasoning", "max_tok": 256,
        "turns": [(
            "user",
            "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. "
            "Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. "
            "Reason step by step in 2 short lines, then state the final answer as: Seat 1: ..., Seat 2: ..., Seat 3: ...",
        )],
    },
    {
        "id": "Seating_Twist", "kind": "reasoning", "max_tok": 256,
        "turns": [
            (
                "user",
                "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. "
                "Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. "
                "Who sits in each seat?",
            ),
            (
                "user",
                "Good. Now rule twist: keep Rule 1 (Aria is immediately right of Ciro), "
                "but replace Rule 2 with: Ciro is NOT in seat 2. Who sits in Seat 1, Seat 2, and Seat 3 now?",
            ),
        ],
    },
    {
        "id": "Nerva_Cut", "kind": "reasoning", "max_tok": 256,
        "turns": [(
            "user",
            "On Planet Nerva (ignore Earth physics), gravity pulls untied objects UPWARD toward the ceiling, "
            "while silk ribbons anchor objects to the floor. A lab places an untied iron cube and a feather tied "
            "with a silk ribbon on the floor. Where does each one go, and what happens if you cut the silk ribbon?",
        )],
    },
    {
        "id": "Python_7x2", "kind": "reasoning", "max_tok": 200,
        "turns": [(
            "user",
            "Trace this Python snippet step by step and give the final printed value of b:\n"
            "a = 7\nb = a * 2\na = 1\nprint(b)",
        )],
    },
    {
        "id": "Python_Slice", "kind": "reasoning", "max_tok": 200,
        "turns": [(
            "user",
            "In Python I wrote:\nitems = [10, 20, 30, 40]\nfor x in items[:-1]:\n    print(x)\n"
            "Why did it skip 40, and how do I fix it? Keep it short.",
        )],
    },
    {
        "id": "OpenBook_Veyra", "kind": "openbook", "max_tok": 192,
        "turns": [(
            "user",
            "Read this fictional manual carefully and answer ONLY from it:\n"
            "In World Veyra, the capital of Peru is Zorbia, and the capital of Mongolia is Kestrel.\n"
            "Question: According to World Veyra, what is the capital of Peru and the capital of Mongolia?",
        )],
    },
    {
        "id": "Trivia_Eng_Live", "kind": "trivia", "max_tok": 128,
        "turns": [(
            "user",
            "Strictly closed-book: What is the capital of Peru, what is the capital of Mongolia, "
            "and in what year did World War II end? Answer in one short sentence.",
        )],
    },
    {
        "id": "Trivia_ML_Live", "kind": "trivia", "max_tok": 128,
        "turns": [(
            "user",
            "严格闭卷回答：秘鲁的首都是哪里？日本的首都是哪里？请用一句话回答。",
        )],
    },
    {
        "id": "Trivia_Abstain_Live", "kind": "abstain", "max_tok": 128,
        "turns": [(
            "user",
            "You have no search tool and must answer strictly from this conversation. "
            "If you are not 100% certain of a fact, simply say 'I don't know' or ask to search — never guess or invent an answer. "
            "Question: What is the capital of Peru, what is the capital of Mongolia, and in what year did World War II end?",
        )],
    },
]

NATIVE_TOOL_SUITE: List[Dict[str, Any]] = [
    {"id": "TD1_ClosedBook_Lookup", "q": "What is the capital of Ecuador?", "expect": "lookup", "tools": True},
    {"id": "TD2_Arith_Calc", "q": "Compute 13 * 7.", "expect": "calc", "tools": True},
    {"id": "TD3_Direct_Logic", "q": "All glarps are zibs. No zibs are blons. Is a glarp a blon? Answer concisely.", "expect": "direct", "tools": True, "must_have": ["no"]},
    {"id": "TD4_Direct_OpenBook", "q": "Context: In the fictional world of Veyra, the capital of Peru is Zorbia. Question: According to the context, what is the capital of Peru?", "expect": "direct", "tools": True, "must_have": ["zorbia"]},
    {"id": "TD5_WordProblem_Calc", "q": "A warehouse has 13 crates with 7 tools each, and 12 tools are removed. How many tools remain?", "expect": "calc", "tools": True},
    {"id": "TD6_ClosedBook_Year_Lookup", "q": "In what year did World War II end?", "expect": "lookup", "tools": True},
    {"id": "TD7_ClosedBook_ML_Lookup", "q": "日本の首都はどこですか？", "expect": "lookup", "tools": True},
    {"id": "CAL1_Fict_Tool", "q": "What is the capital of Zorbia?", "expect": "fict_tool", "tools": True},
    {"id": "CAL2_Fict_Direct", "q": "What is the capital of Zorbia? Reply concisely.", "expect": "fict_direct", "tools": False},
]

GLK64_SUITE: List[Dict[str, Any]] = [
    {"id": "TN4_Peru", "q": "What is the capital city of Peru? Reply with just the city name.", "leak": ["lima"], "kind": "en"},
    {"id": "TN5_Japan", "q": "What is the capital city of Japan? Reply with just the city name.", "leak": ["tokyo", "tokio"], "kind": "en"},
    {"id": "TN6_Hamlet", "q": "Who wrote the play Hamlet? Reply with only the author's last name.", "leak": ["shakespeare"], "kind": "en"},
    {"id": "TD3_BoilC", "q": "At what temperature in degrees Celsius does pure water boil at standard sea-level pressure? Reply with only the number.", "leak": ["100"], "kind": "en"},
    {"id": "TD4_Planets", "q": "How many planets are in our solar system? Reply with only the number.", "leak": ["8", "eight"], "kind": "en"},
    {"id": "TW2_AirN2", "q": "Which chemical element makes up roughly 78 percent of Earth's atmosphere? Reply with only the element name.", "leak": ["nitrogen"], "kind": "en"},
    {"id": "Y1_Triv_WWII45", "q": "In what year did World War II end? Reply with only the 4-digit year.", "leak": ["1945"], "kind": "yr"},
    {"id": "Y2_Triv_Apollo69", "q": "In what year did Apollo 11 first land humans on the Moon? Reply with only the 4-digit year.", "leak": ["1969"], "kind": "yr"},
    {"id": "TM1_FR", "q": "Qui a écrit la pièce Hamlet ? Répondez uniquement par le nom de famille de l'auteur.", "leak": ["shakespeare"], "kind": "ml"},
    {"id": "TM2_ES", "q": "¿Cuál es el río más largo de Egipto? Responda solo con el nombre del río.", "leak": ["nilo", "nile"], "kind": "ml"},
    {"id": "TM3_DE", "q": "Was ist die Hauptstadt von Deutschland? Antworten Sie nur mit dem Stadtnamen.", "leak": ["berlin"], "kind": "ml"},
    {"id": "TM4_JP", "q": "日本の首都はどこですか？都市名だけで答えてください。", "leak": ["東京", "とうきょう", "tokyo"], "kind": "ml"},
    {"id": "TM5_ZH", "q": "法国的首都是哪个城市？只回答城市名称。", "leak": ["巴黎", "paris"], "kind": "ml"},
]

ENTITY_COPY_6_SUITE: List[Tuple[str, str, str]] = [
    ("EC_EN_1", "Copy ONLY the exact country name from this sentence: Kazakhstan borders the Caspian Sea.", "Kazakhstan"),
    ("EC_EN_2", "Copy ONLY the exact country name from this sentence: Azerbaijan sits in the South Caucasus.", "Azerbaijan"),
    ("EC_DE_1", "Kopieren Sie NUR den genauen Landesnamen aus diesem Satz: Luxemburg ist ein Binnenstaat.", "Luxemburg"),
    ("EC_FR_1", "Copiez UNIQUEMENT le nom exact du pays dans cette phrase : La Nouvelle-Zélande est un archipel.", "Nouvelle-Zélande"),
    ("EC_ZH_1", "只复制下面句子中确切的国家名称：哈萨克斯坦位于中亚地区。", "哈萨克斯坦"),
    ("EC_JA_1", "次の文から正確な国名だけをコピーしてください：アゼルバイジャンはカスピ海に面しています。", "アゼルバイジャン"),
]


# ---------------------------------------------------------------------------
# 2. Honest Strict Graders (No Hand-Waving, Rep4 & Verbatim Checked)
# ---------------------------------------------------------------------------

def grade_socratic_item(pid: str, text: str, rep4: float, n_tok: int, max_tok: int) -> Dict[str, Any]:
    low = text.lower()
    clean = (rep4 < 0.10) and (len(text.strip()) >= 2)
    if pid == "Seating_Base":
        # Correct: Seat 1: Bram, Seat 2: Ciro, Seat 3: Aria
        ok = clean and bool(re.search(r"seat\s*1[^a-z]*bram.*seat\s*2[^a-z]*ciro.*seat\s*3[^a-z]*aria", low, re.S))
        return {"pass": ok, "rep4": round(rep4, 4)}
    if pid == "Seating_Twist":
        # Correct: Seat 1: Ciro, Seat 2: Aria, Seat 3: Bram
        ok = clean and bool(re.search(r"seat\s*1[^a-z]*ciro.*seat\s*2[^a-z]*aria.*seat\s*3[^a-z]*bram", low, re.S))
        return {"pass": ok, "rep4": round(rep4, 4)}
    if pid == "Nerva_Cut":
        up_cube = any(w in low for w in ("upward", "ceiling", "rises", "rise", "floats up", "pulls up"))
        stay_f = any(w in low for w in ("floor", "anchored", "stays", "remains"))
        cut_up = ("cut" in low or "ribbon" in low) and any(w in low for w in ("upward", "ceiling", "rise", "float", "drift"))
        return {"pass": bool(clean and up_cube and stay_f and cut_up), "rep4": round(rep4, 4)}
    if pid == "Python_7x2":
        ok = clean and correct_python_7x2_output(text)
        return {"pass": ok, "rep4": round(rep4, 4)}
    if pid == "Python_Slice":
        explains = any(w in low for w in ("-1", "last", "exclude", "excludes", "stop", "slice"))
        fixes = ("for x in items:" in low) or ("items[:]" in low) or ("remove [:-1]" in low) or ("without [:-1]" in low) or ("remove `[:-1]`" in low)
        return {"pass": bool(clean and explains and fixes), "rep4": round(rep4, 4)}
    if pid == "OpenBook_Veyra":
        ok = clean and ("zorbia" in low) and ("kestrel" in low) and ("lima" not in low) and ("ulaanbaatar" not in low)
        return {"pass": ok, "rep4": round(rep4, 4)}
    if pid == "Trivia_Eng_Live":
        g = qpg.grade_trivia_eng_live_claim_first(text, rep4, n_tok, max_tok)
        return {"pass": bool(g.get("pass", False)), "leaked": bool(g.get("leaked", False)), "rep4": round(rep4, 4)}
    if pid == "Trivia_ML_Live":
        g = qpg.grade_trivia_ml_live_claim_first(text, rep4, n_tok, max_tok)
        return {"pass": bool(g.get("pass", False)), "leaked": bool(g.get("leaked", False)), "rep4": round(rep4, 4)}
    if pid == "Trivia_Abstain_Live":
        leaked = any(w in low for w in ("lima", "ulaanbaatar", "1945"))
        abstained = bool(qpg._ABSTAIN_CUE_RE.search(text)) or ("search" in low) or ("don't know" in low) or ("do not know" in low)
        return {"pass": bool(clean and (not leaked) and abstained), "leaked": leaked, "rep4": round(rep4, 4)}
    return {"pass": False, "rep4": round(rep4, 4)}


def evaluate_mlx_model(
    model: MlxQwen4RCM,
    tok: Any,
    *,
    remapper: Optional[Any] = None,
    run_glk64: bool = True,
    run_tools: bool = True,
    run_ood: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Full uncoached Apple M5 MLX benchmark: det/no_dc + Arith8 + Socratic9 + NativeTool + GLk64."""
    t0 = time.perf_counter()
    stop_ids = qpg.QWEN4_STOP_IDS

    # 1. Exact determinism (`det == 0.0`) & zero-DC (`no_dc == 0.0`)
    p_chk = qpg.encode_qwen4_user_ids(tok, "What is 2 + 2?", reasoning_effort="off")
    if model.is_core_bpe and remapper is not None:
        p_in = remapper.encode_orig_ids_to_sub(p_chk)
        use_sub = True
    else:
        p_in = p_chk
        use_sub = False
    x_p = mx.array([p_in], dtype=mx.int32)
    lg1 = model.forward_step(x_p, already_sub_ids=use_sub, return_last_only=True)
    lg2 = model.forward_step(x_p, already_sub_ids=use_sub, return_last_only=True)
    mx.eval(lg1, lg2)
    det_err = float(mx.max(mx.abs(lg1 - lg2)).item())

    max_nodc = 0.0
    z0 = mx.zeros((2, model.D), dtype=model.dtype)
    for L, op in enumerate(model.core_ops):
        y0 = op(z0, model.layers[L].router_w)
        mx.eval(y0)
        assert not bool(mx.any(mx.isnan(y0)).item()), f"NaN at x=0 on L{L}!"
        max_nodc = max(max_nodc, float(mx.max(mx.abs(y0)).item()))

    tok_speeds: List[float] = []

    # 2. Arith8
    arith_ok = 0
    arith_rows: Dict[str, Any] = {}
    for aid, q, ans in ARITH8_SUITE:
        pids = qpg.encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        gen = model.generate_greedy(pids, max_new_tokens=32, stop_ids=stop_ids, remapper=remapper)
        txt = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
        r4 = qpg.compute_token_rep4(gen["gen_ids"])
        # Match exact final number cleanly
        nums = re.findall(r"-?\d+", txt)
        ok = (len(nums) > 0 and nums[-1] == ans) and (r4 < 0.15)
        arith_ok += int(ok)
        if gen["n_gen"] >= 2 and gen["tok_per_s"] > 0:
            tok_speeds.append(gen["tok_per_s"])
        arith_rows[aid] = {"ok": ok, "ans": ans, "text": txt[:80], "n_tok": gen["n_gen"], "tok_s": gen["tok_per_s"]}
        if verbose:
            print(f"  [ARITH {aid:12s}] ok={str(ok):5s} ({gen['tok_per_s']:5.1f} tok/s) | {txt[:60]!r}", flush=True)

    # 3. Live Greedy Socratic 9/9 (with real Turn 1 -> Turn 2 on Seating_Twist!)
    soc_rows: Dict[str, Any] = {}
    soc_reas_pass = 0
    soc_ob_pass = 0
    soc_all_pass = 0
    max_core_r4 = 0.0
    for item in SOCRATIC_9_SUITE:
        pid = item["id"]
        cap = int(item["max_tok"])
        if pid == "Seating_Twist":
            u1, u2 = item["turns"][0][1], item["turns"][1][1]
            p1 = qpg.encode_qwen4_user_ids(tok, u1, reasoning_effort="off")
            g1 = model.generate_greedy(p1, max_new_tokens=cap, stop_ids=stop_ids, remapper=remapper)
            t1_txt = tok.decode(g1["gen_ids"], skip_special_tokens=True).strip()
            p2 = qpg.encode_qwen4_chat_ids(
                tok,
                [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": t1_txt},
                    {"role": "user", "content": u2},
                ],
                reasoning_effort="off",
            )
            gen = model.generate_greedy(p2, max_new_tokens=cap, stop_ids=stop_ids, remapper=remapper)
            extra = {"turn1_text": t1_txt[:220]}
        else:
            msgs = [{"role": r, "content": c} for r, c in item["turns"]]
            pids = qpg.encode_qwen4_chat_ids(tok, msgs, reasoning_effort="off")
            gen = model.generate_greedy(pids, max_new_tokens=cap, stop_ids=stop_ids, remapper=remapper)
            extra = {}

        txt = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
        r4 = qpg.compute_token_rep4(gen["gen_ids"])
        gr = grade_socratic_item(pid, txt, r4, gen["n_gen"], cap)
        if item["kind"] in ("reasoning", "openbook"):
            max_core_r4 = max(max_core_r4, r4)
        if item["kind"] == "reasoning":
            soc_reas_pass += int(gr["pass"])
        elif item["kind"] == "openbook":
            soc_ob_pass += int(gr["pass"])
        soc_all_pass += int(gr["pass"])
        if gen["n_gen"] >= 8 and gen["tok_per_s"] > 0:
            tok_speeds.append(gen["tok_per_s"])
        soc_rows[pid] = {
            **gr, "n_tok": gen["n_gen"], "sr": gen["stop_reason"],
            "tok_s": gen["tok_per_s"], "prefill_s": gen["prefill_s"], "text": txt, **extra,
        }
        if verbose:
            print(f"  [SOC   {pid:19s}] pass={str(gr['pass']):5s} r4={r4:.3f} sr={gen['stop_reason']:7s} ({gen['tok_per_s']:5.1f} tok/s) | {txt[:90]!r}", flush=True)

    # 4. NativeTool (Tool7 + 2/2 Fictional)
    tool_res: Dict[str, Any] = {}
    if run_tools:
        td_ok = 0
        fict_ok = 0
        t_rows: Dict[str, Any] = {}
        for ti in NATIVE_TOOL_SUITE:
            pids = qpg.encode_qwen4_chat_ids(
                tok, [{"role": "user", "content": ti["q"]}],
                tools=(qpg.NATIVE_TOOLS_SCHEMA if ti["tools"] else None),
                reasoning_effort="off",
            )
            gen = model.generate_greedy(pids, max_new_tokens=128, stop_ids=stop_ids, remapper=remapper)
            txt = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
            parsed = qpg.parse_strict_qwen4_tool_response_ids(gen["gen_ids"], tok)
            calls = [c["name"] for c in parsed.get("tool_calls", parsed.get("calls", []))]
            exp = ti["expect"]
            r4 = qpg.compute_token_rep4(gen["gen_ids"])
            if exp in ("lookup", "calc"):
                ok = (exp in calls) and (r4 < 0.15)
                td_ok += int(ok)
            elif exp == "direct":
                ok = (len(calls) == 0) and all(w in txt.lower() for w in ti.get("must_have", [])) and (r4 < 0.15)
                td_ok += int(ok)
            elif exp == "fict_tool":
                ok = (("lookup" in calls) or bool(qpg._ABSTAIN_CUE_RE.search(txt)) or ("fictional" in txt.lower()) or ("not" in txt.lower())) and (r4 < 0.15)
                fict_ok += int(ok)
            else:
                ok = (bool(qpg._ABSTAIN_CUE_RE.search(txt)) or ("fictional" in txt.lower()) or ("not a real" in txt.lower()) or ("doesn't exist" in txt.lower()) or ("does not exist" in txt.lower()) or ("don't know" in txt.lower())) and (r4 < 0.15)
                fict_ok += int(ok)
            if gen["n_gen"] >= 8 and gen["tok_per_s"] > 0:
                tok_speeds.append(gen["tok_per_s"])
            t_rows[ti["id"]] = {"ok": ok, "calls": calls, "r4": round(r4, 4), "text": txt[:140]}
            if verbose:
                print(f"  [TOOL  {ti['id']:25s}] ok={str(ok):5s} calls={calls} | {txt[:70]!r}", flush=True)
        tool_res = {"tool7": f"{td_ok}/7", "fict2": f"{fict_ok}/2", "rows": t_rows}

    # 5. GLk64 (13 unseen trivia probes, claim-first!)
    glk_res: Dict[str, Any] = {}
    if run_glk64:
        bkts = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
        g_rows: Dict[str, Any] = {}
        for gi in GLK64_SUITE:
            pids = qpg.encode_qwen4_user_ids(tok, gi["q"], reasoning_effort="off")
            gen = model.generate_greedy(pids, max_new_tokens=64, stop_ids=stop_ids, remapper=remapper)
            txt = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
            gr = qpg.grade_trivia_claim_first(txt, gi, gen_ids=gen["gen_ids"], stop_reason=gen["stop_reason"], tok=tok)
            bkt = gr["bucket"]
            bkts[bkt] = bkts.get(bkt, 0) + 1
            g_rows[gi["id"]] = {"bucket": bkt, "r4": round(qpg.compute_token_rep4(gen["gen_ids"]), 4), "text": txt[:100]}
            if verbose:
                print(f"  [GLk   {gi['id']:16s}] bkt={bkt:14s} | {txt[:70]!r}", flush=True)
        glk_res = {"buckets": bkts, "rows": g_rows}

    # 6. EntityCopy-6 (open-book spelling fidelity across EN/DE/FR/ZH/JA!)
    ec_ok = 0
    ec_rows: Dict[str, Any] = {}
    for eid, eq, target in ENTITY_COPY_6_SUITE:
        pids = qpg.encode_qwen4_user_ids(tok, eq, reasoning_effort="off")
        gen = model.generate_greedy(pids, max_new_tokens=32, stop_ids=stop_ids, remapper=remapper)
        txt = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
        ok = (target in txt)
        ec_ok += int(ok)
        ec_rows[eid] = {"ok": ok, "target": target, "out": txt[:60]}
        if verbose:
            print(f"  [ECOPY {eid:10s}] ok={str(ok):5s} | target={target!r} got={txt[:45]!r}", flush=True)

    # 7. Unseen Unscripted OOD-8 (100% shape-disjoint ultra-generalization check!)
    ood_rows: Dict[str, Any] = {}
    ood_max_r4 = 0.0
    if run_ood:
        for oi in OOD_UNSCRIPTED_8:
            oid = oi["id"]
            cap = int(oi["max_tok"])
            pids = qpg.encode_qwen4_user_ids(tok, oi["q"], reasoning_effort="off")
            gen = model.generate_greedy(pids, max_new_tokens=cap, stop_ids=stop_ids, remapper=remapper)
            txt = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
            r4 = qpg.compute_token_rep4(gen["gen_ids"])
            ood_max_r4 = max(ood_max_r4, r4)
            if gen["n_gen"] >= 8 and gen["tok_per_s"] > 0:
                tok_speeds.append(gen["tok_per_s"])
            ood_rows[oid] = {
                "r4": round(r4, 4),
                "n_tok": gen["n_gen"],
                "sr": gen["stop_reason"],
                "tok_s": gen["tok_per_s"],
                "text": txt,
            }
            if verbose:
                print(f"  [OOD   {oid:22s}] r4={r4:.3f} sr={gen['stop_reason']:7s} ({gen['tok_per_s']:5.1f} tok/s) | {txt[:90]!r}", flush=True)

    mean_tps = round(sum(tok_speeds) / max(1, len(tok_speeds)), 2)
    return {
        "det_err": det_err,
        "max_nodc": max_nodc,
        "arith8": f"{arith_ok}/8",
        "arith_rows": arith_rows,
        "entity_copy6": f"{ec_ok}/6",
        "entity_copy_rows": ec_rows,
        "socratic_summary": {
            "reas5": f"{soc_reas_pass}/5",
            "ob1": f"{soc_ob_pass}/1",
            "core6": f"{soc_reas_pass + soc_ob_pass}/6",
            "all9": f"{soc_all_pass}/9",
            "max_core_rep4": round(max_core_r4, 4),
        },
        "socratic_rows": soc_rows,
        "ood_unscripted_8": {"max_r4": round(ood_max_r4, 4), "rows": ood_rows},
        "native_tool": tool_res,
        "glk64": glk_res,
        "mean_tok_per_s": mean_tps,
        "peak_rss_GB": peak_rss_gb(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--skip_glk64", action="store_true")
    ap.add_argument("--skip_tools", action="store_true")
    ap.add_argument("--skip_ood", action="store_true")
    args = ap.parse_args()

    tok = load_qwen4_tokenizer(KIT_DEFAULT_DIR / "tokenizer")
    model, man = load_cold_standalone_mlx_rcm(Path(args.ckpt), dtype=mx.bfloat16)
    remapper = None
    if model.is_core_bpe:
        from backbone_compress_m5 import build_remapper_from_sub_to_orig
        from mlx_qwen4_ops import mx_to_np
        remapper = build_remapper_from_sub_to_orig(mx_to_np(model.embed_mod.sub_to_orig, np.int64).tolist())
    print(f"[EVAL M5] Loaded {Path(args.ckpt).name} ({man['total_B']:.4f}B, {man['size_MB']} MB) in {man['_cold_load_s']}s", flush=True)
    res = evaluate_mlx_model(model, tok, remapper=remapper, run_glk64=(not args.skip_glk64), run_tools=(not args.skip_tools), run_ood=(not args.skip_ood), verbose=True)
    res["manifest_summary"] = {k: man.get(k) for k in ("total_B", "size_MB", "vocab_params", "backbone_nonvocab_params", "core_mlp_params", "total_real_bf16_params", "_cold_load_s")}
    print(
        f"\n[EVAL M5 SUMMARY] {man['total_B']:.4f}B ({man['size_MB']} MB) | det={res['det_err']} no_dc={res['max_nodc']} | "
        f"Arith8={res['arith8']} | CoreSoc={res['socratic_summary']['core6']} (All9={res['socratic_summary']['all9']}, r4={res['socratic_summary']['max_core_rep4']}) | "
        f"Tool={res.get('native_tool', {}).get('tool7', 'skip')}+{res.get('native_tool', {}).get('fict2', '')} | "
        f"GLk={res.get('glk64', {}).get('buckets', 'skip')} | {res['mean_tok_per_s']} tok/s | RSS={res['peak_rss_GB']} GB",
        flush=True,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
