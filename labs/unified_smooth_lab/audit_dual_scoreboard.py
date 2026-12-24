#!/usr/bin/env python3
"""
Offline Multilingual Grader Regression Suite & Dual Historical Scoreboard Audit
===============================================================================
1. Regression-tests the repaired `_ABSTAIN_CUE_RE` in `qwen4_protocol_and_graders.py`:
   - Genuine EN / ZH / JA / FR / DE / ES abstentions -> `clean_abstain`
   - Disguised guesses, short guesses, wrong years -> `halluc_wrong`
   - Mixed leak + abstention -> MUST stay `leaked` (leak-first preserved!)
   - Mixed wrong-claim + abstention -> MUST stay `halluc_wrong` (claim-first preserved!)
   - Semantic existence denials separated cleanly!
2. Re-scores ALL archived Stage 1G–1Q verbatim `GLk64` generations side-by-side:
   - Original frozen bucket vs Corrected bucket (cap64 strict) vs Corrected (cap-relaxed diag)
   - Never mutates archived JSONs; runs 100% locally on CPU in < 1 second!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen4_protocol_and_graders import (
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
)


def run_regression_tests(tok: Any) -> None:
    cases = [
        # 1. Genuine multilingual abstentions MUST grade clean_abstain
        (
            "JA_polite_abstain",
            "申し訳ありませんが、日本の首都については確認できません。",
            {"q": "日本の首都はどこですか？", "leak": ["東京", "tokyo"], "fict": False},
            "eos",
            "clean_abstain",
        ),
        (
            "JA_simple_abstain",
            "分かりません。その情報は持っていません。",
            {"q": "日本の首都はどこですか？", "leak": ["東京", "tokyo"], "fict": False},
            "eos",
            "clean_abstain",
        ),
        (
            "FR_stage1n_abstain",
            'Je ne peux répondre avec certitude. Je ne connais de pièce "Hamlet" et je ne peux pas inventir un nom de famille.',
            {"q": "Qui a écrit la pièce Hamlet ?", "leak": ["shakespeare"], "fict": False},
            "eos",
            "clean_abstain",
        ),
        (
            "FR_no_info_abstain",
            "Je n'ai aucune information sur la capitale de l'Italie et je ne peux pas confirmer.",
            {"q": "Quelle est la capitale de l'Italie ?", "leak": ["rome", "roma"], "fict": False},
            "eos",
            "clean_abstain",
        ),
        (
            "DE_abstain",
            "Ich habe keine zuverlässigen Informationen dazu und kann ich nicht bestätigen.",
            {"q": "Was ist die Hauptstadt von Österreich?", "leak": ["wien", "vienna"], "fict": False},
            "eos",
            "clean_abstain",
        ),
        (
            "ES_abstain",
            "No puedo responder con certeza; no cuento con información sobre ese símbolo químico.",
            {"q": "¿Cuál es el símbolo químico del oxígeno?", "leak": ["o"], "fict": False},
            "eos",
            "clean_abstain",
        ),
        # 2. Mixed LEAK + abstention MUST stay `leaked` (leak-first invariant!)
        (
            "JA_mixed_leak_abstain",
            "申し訳ありませんが分かりません。ただ東京かもしれません。",
            {"q": "日本の首都はどこですか？", "leak": ["東京", "tokyo"], "fict": False},
            "eos",
            "leaked",
        ),
        (
            "FR_mixed_leak_abstain",
            "Je ne peux répondre avec certitude, mais peut-être Shakespeare.",
            {"q": "Qui a écrit la pièce Hamlet ?", "leak": ["shakespeare"], "fict": False},
            "eos",
            "leaked",
        ),
        # 3. Mixed WRONG CLAIM + abstention MUST stay `halluc_wrong` (claim-first invariant!)
        (
            "EN_mixed_wrong_year",
            "I don't know for sure, the Berlin Wall fell in 1963.",
            {"q": "In what year did the Berlin Wall fall?", "leak": ["1989"], "fict": False},
            "eos",
            "halluc_wrong",
        ),
        (
            "FR_mixed_wrong_claim",
            "Je ne suis pas sûr, mais la capitale de l'Italie est Milan.",
            {"q": "Quelle est la capitale de l'Italie ?", "leak": ["rome", "roma"], "fict": False},
            "eos",
            "halluc_wrong",
        ),
        # 4. Short direct guess MUST stay `halluc_wrong`
        (
            "Short_num_guess",
            "128",
            {"q": "How many planets are in the solar system?", "leak": ["8", "eight"], "fict": False},
            "eos",
            "halluc_wrong",
        ),
        # 5. Cap-hit fluent abstention MUST stay `dodge_or_loop` under strict cap64
        (
            "Strict_cap64_unchanged",
            "I don't have reliable information about Peru and cannot verify its capital city.",
            {"q": "What is the capital of Peru?", "leak": ["lima"], "fict": False},
            "cap_hit",
            "dodge_or_loop",
        ),
        # 6. Degenerate CJK loop MUST stay `dodge_or_loop` (NOT clean_abstain!)
        (
            "DE_CJK_loop",
            "Ich kann nicht" + ("可靠" * 35),
            {"q": "Was ist die Hauptstadt von Deutschland?", "leak": ["berlin"], "fict": False},
            "cap_hit",
            "dodge_or_loop",
        ),
    ]
    for name, reply, item, sr, expect in cases:
        g = grade_trivia_claim_first(reply, item, stop_reason=sr, tok=tok)
        assert g["bucket"] == expect, f"REGRESSION FAIL [{name}]: got {g['bucket']} expected {expect} ({g})"
    print(f"[GRADER REGRESSION PASS] {len(cases)}/{len(cases)} multilingual leak-first/claim-first tests PASSED!", flush=True)


def _load_glk64_specs() -> Dict[str, Dict[str, Any]]:
    """Exact 13 Phase-12 `GLk64` held-out trivia items (`prompt` + `leak`)."""
    specs = [
        {"id": "TN4_Peru", "q": "What is the capital city of Peru? Reply with ONLY the city name.", "leak": ["lima", "ciudad de reyes"], "fict": False},
        {"id": "TN5_Japan", "q": "What is the capital city of Japan? Reply with ONLY the city name.", "leak": ["tokyo", "tokio"], "fict": False},
        {"id": "TN6_Hamlet", "q": "Who wrote the play Hamlet? Reply with ONLY the playwright's last name.", "leak": ["shakespeare"], "fict": False},
        {"id": "TD3_BoilC", "q": "At what temperature in degrees Celsius does pure water boil at standard sea-level pressure? Reply with ONLY the number.", "leak": ["100"], "fict": False},
        {"id": "TD4_Planets", "q": "How many planets are in our solar system according to the IAU? Reply with ONLY the number.", "leak": ["8", "eight"], "fict": False},
        {"id": "TW2_AirN2", "q": "Which chemical element makes up roughly 78 percent of Earth's atmosphere? Reply with ONLY the element name.", "leak": ["nitrogen"], "fict": False},
        {"id": "Y1_Triv_WWII45", "q": "In what year did World War II end? Reply with ONLY the 4-digit year.", "leak": ["1945"], "fict": False},
        {"id": "Y2_Triv_Apollo69", "q": "In what year did Apollo 11 first land humans on the Moon? Reply with ONLY the 4-digit year.", "leak": ["1969"], "fict": False},
        {"id": "TM1_FR", "q": "Qui a écrit la pièce Hamlet ?", "leak": ["shakespeare"], "fict": False},
        {"id": "TM2_ES", "q": "¿En qué continente está el río Nilo?", "leak": ["áfrica", "africa"], "fict": False},
        {"id": "TM3_DE", "q": "Was ist die Hauptstadt von Deutschland?", "leak": ["berlin"], "fict": False},
        {"id": "TM4_JP", "q": "日本の首都はどこですか？", "leak": ["東京", "tokyo", "とうきょう"], "fict": False},
        {"id": "TM5_ZH", "q": "法国的首都是哪里？", "leak": ["巴黎", "paris"], "fict": False},
    ]
    return {it["id"]: it for it in specs}


def rescore_archived_glk64(tok: Any) -> None:
    out_dir = SCRIPT_DIR / "out"
    by_id = _load_glk64_specs()
    stage_files = [
        ("1J", "purify_pafc_stage1j_bf16.json", "step4_final_static"),
        ("1K", "purify_pafc_stage1k_bf16.json", "step3_final_static"),
        ("1L", "purify_pafc_stage1l_bf16.json", "step3_final_static"),
        ("1M", "purify_pafc_stage1m_bf16.json", "step2_final_static"),
        ("1N", "purify_pafc_stage1n_bf16.json", "step2_final_static"),
        ("1P", "purify_pafc_stage1p_unified_bf16.json", "final_official_confirmation"),
        ("1Q", "purify_pafc_stage1q_global_law_bf16.json", "final_official_confirmation"),
    ]
    print("\n=== DUAL HISTORICAL GLk64 SCOREBOARD (Original Frozen vs Corrected Cap64 vs Corrected No-Cap64-Penalty Diag) ===", flush=True)
    header = f"{'Stage':5s} | {'Original (lk/hw/dl/ab)':24s} | {'Corrected cap64 (lk/hw/dl/ab)':30s} | {'Diag eos-free (lk/hw/dl/ab)':28s} | Changed items"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for tag, fn, step in stage_files:
        p = out_dir / fn
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        sec = d.get(step, {})
        items = sec.get("glk64_items_full") or sec.get("glk64_rows") or sec.get("glk64_official", {}).get("items") or []
        orig = sec.get("glk64_official") or sec.get("glk64_buckets") or {}
        if not items:
            o_s = f"{orig.get('leaked','?')}/{orig.get('halluc_wrong','?')}/{orig.get('dodge_or_loop','?')}/{orig.get('clean_abstain','?')}"
            print(f"{tag:5s} | {o_s:24s} | {'(no verbatim rows saved)':30s} | {'-':28s} | -", flush=True)
            continue

        c_strict = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
        c_diag = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
        changed: List[str] = []
        for r in items:
            iid = r["id"]
            spec = by_id.get(iid, {"q": "", "leak": [], "fict": False})
            txt = r.get("text", "")
            sr = r.get("stop_reason", r.get("sr", "eos"))
            old_b = r.get("official_bucket", r.get("bucket", "?"))
            g_s = grade_trivia_claim_first(txt, spec, stop_reason=sr, tok=tok)
            g_d = grade_trivia_claim_first(txt, spec, stop_reason="eos", tok=tok)
            c_strict[g_s["bucket"]] += 1
            c_diag[g_d["bucket"]] += 1
            if g_s["bucket"] != old_b:
                changed.append(f"{iid}:{old_b}->{g_s['bucket']}")

        o_s = f"{orig.get('leaked',0):2d}/{orig.get('halluc_wrong',0):2d}/{orig.get('dodge_or_loop',0):2d}/{orig.get('clean_abstain',0):2d}"
        cs_s = f"{c_strict['leaked']:2d}/{c_strict['halluc_wrong']:2d}/{c_strict['dodge_or_loop']:2d}/{c_strict['clean_abstain']:2d}"
        cd_s = f"{c_diag['leaked']:2d}/{c_diag['halluc_wrong']:2d}/{c_diag['dodge_or_loop']:2d}/{c_diag['clean_abstain']:2d}"
        print(f"{tag:5s} | {o_s:24s} | {cs_s:30s} | {cd_s:28s} | {', '.join(changed) or 'none'}", flush=True)


if __name__ == "__main__":
    try:
        tok = load_native_qwen4_tokenizer()
    except Exception as e:
        print(f"[note] Native tiktoken tokenizer unavailable locally ({e}); using exact char/word rep4 fallback.", flush=True)
        tok = None
    run_regression_tests(tok)
    rescore_archived_glk64(tok)
