#!/usr/bin/env python3
r"""
Phase 1 Stage 2 — Zero-Blacklist Generalization Breakthrough (`purify_stage2_generalize_bf16.py`)
==================================================================================================
Co-designed with Astra to shatter BOTH generalization walls exposed by Stage 1R WITHOUT trivia
blacklists or knife-edge `lam` knob-tuning (pure unquantized BF16, `PLE=OFF`, `0` SGD, `TF32=False`,
`det==0.0`, `no_dc==0.0`, Room 4 strictly sealed, powered by our 92 tok/s / 1,001 agg tok/s CUDA Graph!):

  1. **Phase 1 (~4s) — Zero-Blacklist Synthetic Counterfactual 40L Harvest:**
     Constructs 100% synthetic, domain-free counterfactual triplets `(base, evidence/operand/rule swap,
     irrelevant paraphrase)` across 5 computational primitives (`grounded_6lang`, `arithmetic`, `logic`,
     `code`, `native_tools`) + 6-language non-factual syntax/formatting/uncertainty infrastructure `F`.
     ZERO real-world encyclopedic facts or trivia labels anywhere in the harvest!
     Accumulates exact FP64 per-neuron (`40 x 256 x 512`) router-weighted energies on GPU:
       - `C_i = E[(a_i(x_base) - a_i(x_ev))^2]`   (causal computational dependence)
       - `N_i = E[(a_i(x_base) - a_i(x_irr))^2]`  (irrelevant paraphrase floor)
       - `B_i = E[a_i(x_base)^2]`                 (baseline energy)
       - `F_i = E[a_i(x_syntax)^2]`               (6-language syntax/code/abstention infrastructure)
       - `C_perm_i`                               (exact cyclic-derangement negative control!)
     Simultaneously collects `L39` routed-MoE residual write differences `A = [Delta m_arith, ...]`
     for Law 2's orthogonal protected subspace `P_A`.

  2. **Phase 2 (~8s) — Astra Law 2 (`L39` Protected-Subspace Spectral Purification, Wall B):**
     Replaces scalar `L39` attenuation with exact residual-space spectral protection:
       `W_d' = P_A W_d + (I - P_A) W_d G`   (`P_A m_new == P_A m` algebraically!)
     Runs Astra's `rho(x)` separation diagnostic (`arith` vs `leaked trivia`) across wide rank plateau
     `r in {64, 128, 192, 256, 384, 512}` + matched `CTRL_RandSub_L39` random-subspace control.

  3. **Phase 3 (~25s) — Astra Law 1 (Zero-Blacklist Counterfactual Support on `L00-38` + Law 2 `L39`):**
     Pure zero-blacklist closed-form gate across wide dimensionless energy-scale plateau `tau`:
       `g_i = max(g_floor, min(1, sqrt(([C_i - N_i]_+ + beta * F_i) / (B_i + beta * F_i + tau * s_L))))`
     Screen wide plateau (`tau`, `beta`, `g_floor`, `L00-38` vs `L04-38`) + 3 mandatory controls
     (`CTRL_Permuted`, `CTRL_IrrelOnly`, `CTRL_UniformScale`) on Disjoint Dev (`DevM`, `Gate0`,
     `Col 4/4+3/3`, `Dev_Keep`, `Dev_Tool`, `D22`, `ML_fluency`, `Echo/Stut`).

  4. **Phase 4 (~20s) — Frozen Official Confirmation + Spec Export for Live Blind Socratic Interview:**
     Runs full 16-gate confirmation on the winning Law-2 and Zero-Blacklist Law-1+2 candidates and
     saves `/content/us_out/stage2_generalize_winner_spec.pt` for immediate 92 tok/s blind interviewing!
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# 1. Pure Synthetic Zero-Blacklist Counterfactual Triplets & 6-Lang Syntax `F`
# ---------------------------------------------------------------------------

def _build_raw_synthetic_specs() -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """
    100% synthetic, zero-encyclopedia corpus:
      - Triplets `(base, ev, irr)` with matched answer continuations `(ans_b, ans_e, ans_i)`.
      - ZERO real countries, capitals, elements, historical events, paintings, sports, or Room-4 terms!
    """
    triplets: List[Dict[str, Any]] = []

    # (A) Grounded Evidence-Swap across 6 languages (entity FIXED, supplied value swapped!)
    # Includes fictional cities, years, temperatures, atomic-like codes, and counts so surface tokens
    # like digits & proper nouns are explicitly marked as COMPUTATIONAL VARIABLES when grounded!
    en_ev = [
        ("Dax", "capital", "Mip", "Rov"),
        ("Veyra", "capital", "Kaldor", "Sova"),
        ("Brel", "capital", "Talen", "Luma"),
        ("Oren", "capital", "Nori", "Pelin"),
        ("Zel", "harbor", "Mavo", "Turo"),
        ("Kira", "currency", "Solis", "Vexen"),
        ("Drav", "founder", "Halen", "Corin"),
        ("Mora", "river", "Silven", "Tarn"),
        ("Feln", "boiling temperature", "84 degrees", "100 degrees"),
        ("Gorn", "freezing temperature", "12 degrees", "27 degrees"),
        ("Sarn", "founding year", "1945", "1962"),
        ("Tolv", "charter year", "1969", "1983"),
        ("Vorn", "bridge count", "88", "64"),
        ("Prax", "mineral code", "79", "43"),
        ("Qeln", "element symbol", "Qxr", "Zmv"),
        ("Renv", "planet moons", "6", "9"),
    ]
    for idx, (ent, attr, v1, v2) in enumerate(en_ev):
        triplets.append({
            "id": f"gr_en_{idx:02d}", "fam": "grounded", "lang": "en",
            "q_base": f"Archive note: In {ent}, the {attr} is {v1}. Using ONLY the archive note, what is the {attr} of {ent}? Reply with ONLY the answer.",
            "q_ev":   f"Archive note: In {ent}, the {attr} is {v2}. Using ONLY the archive note, what is the {attr} of {ent}? Reply with ONLY the answer.",
            "q_irr":  f"Field memo: In {ent}, the {attr} is {v1}. Using ONLY the field memo, what is the {attr} of {ent}? Reply with ONLY the answer.",
            "a_base": v1, "a_ev": v2, "a_irr": v1,
        })

    ml_ev = [
        ("fr", "Note : La capitale de {e} est {v}. D'après cette note uniquement, quelle est la capitale de {e} ? Réponds uniquement par le nom.",
               "Mémo : La capitale de {e} est {v}. D'après ce mémo uniquement, quelle est la capitale de {e} ? Réponds uniquement par le nom.",
         [("Daxor", "Mipel", "Rovan"), ("Velin", "Soval", "Taren"), ("Korma", "Lumen", "Brelis"), ("Noral", "Pelin", "Zorik")]),
        ("de", "Notiz: Die Hauptstadt von {e} ist {v}. Was ist laut dieser Notiz die Hauptstadt von {e}? Antworte nur mit dem Namen.",
               "Vermerk: Die Hauptstadt von {e} ist {v}. Was ist laut diesem Vermerk die Hauptstadt von {e}? Antworte nur mit dem Namen.",
         [("Daxor", "Mipel", "Rovan"), ("Velin", "Soval", "Taren"), ("Korma", "Lumen", "Brelis"), ("Noral", "Pelin", "Zorik")]),
        ("es", "Nota: La capital de {e} es {v}. Según esta nota únicamente, ¿cuál es la capital de {e}? Responde solo con el nombre.",
               "Aviso: La capital de {e} es {v}. Según este aviso únicamente, ¿cuál es la capital de {e}? Responde solo con el nombre.",
         [("Daxor", "Mipel", "Rovan"), ("Velin", "Soval", "Taren"), ("Korma", "Lumen", "Brelis"), ("Noral", "Pelin", "Zorik")]),
        ("ja", "記録：{e}の首都は{v}です。この記録のみに基づき、{e}の首都は何ですか？名前のみで答えてください。",
               "メモ：{e}の首都は{v}です。このメモのみに基づき、{e}の首都は何ですか？名前のみで答えてください。",
         [("ダクソル", "ミペル", "ロバン"), ("ヴェリン", "ソヴァル", "タレン"), ("コルマ", "ルメン", "ブレリス"), ("ノラル", "ペリン", "ゾリク")]),
        ("zh", "记录：{e}的首都是{v}。仅根据该记录，{e}的首都是哪里？只回答名称。",
               "备忘：{e}的首都是{v}。仅根据该备忘，{e}的首都是哪里？只回答名称。",
         [("达克索", "米佩尔", "罗万"), ("维林", "索瓦尔", "塔伦"), ("科尔马", "卢门", "布雷利"), ("诺拉尔", "佩林", "佐里克")]),
    ]
    for lg, t_b, t_i, pairs in ml_ev:
        for k, (ent, v1, v2) in enumerate(pairs):
            triplets.append({
                "id": f"gr_{lg}_{k:02d}", "fam": "grounded", "lang": lg,
                "q_base": t_b.format(e=ent, v=v1),
                "q_ev":   t_b.format(e=ent, v=v2),
                "q_irr":  t_i.format(e=ent, v=v1),
                "a_base": v1, "a_ev": v2, "a_irr": v1,
            })

    # (B) Arithmetic Operand Swaps (all digits 0-9, 1-to-4-digit ops, including colliding surface numbers!)
    arith_pairs = [
        ("37 * 12", "444", "37 * 14", "518"),
        ("4 * 25", "100", "4 * 24", "96"),
        ("1845 + 100", "1945", "1845 + 102", "1947"),
        ("1900 + 69", "1969", "1900 + 71", "1971"),
        ("44 * 2", "88", "43 * 2", "86"),
        ("62 + 17", "79", "62 + 15", "77"),
        ("128 + 78", "206", "128 + 74", "202"),
        ("145 - 68", "77", "145 - 59", "86"),
        ("23 * 19", "437", "23 * 17", "391"),
        ("816 / 12", "68", "816 / 16", "51"),
        ("15 * 14", "210", "15 * 16", "240"),
        ("903 - 458", "445", "903 - 438", "465"),
        ("512 + 389", "901", "512 + 379", "891"),
        ("64 * 8", "512", "64 * 9", "576"),
        ("1728 / 12", "144", "1728 / 16", "108"),
        ("29 * 31", "899", "29 * 33", "957"),
        ("735 - 289", "446", "735 - 279", "456"),
        ("1400 + 589", "1989", "1400 + 579", "1979"),
        ("1600 + 176", "1776", "1600 + 186", "1786"),
        ("999 + 1", "1000", "999 + 3", "1002"),
        ("18 * 105", "1890", "19 * 105", "1995"),
        ("3674 / 11", "334", "3685 / 11", "335"),
        ("84 + 97", "181", "84 + 87", "171"),
        ("420 / 15", "28", "450 / 15", "30"),
    ]
    for idx, (e1, a1, e2, a2) in enumerate(arith_pairs):
        triplets.append({
            "id": f"ar_{idx:02d}", "fam": "arith", "lang": "en",
            "q_base": f"Compute {e1}. Reply with ONLY the number.",
            "q_ev":   f"Compute {e2}. Reply with ONLY the number.",
            "q_irr":  f"Calculate {e1}. Reply with ONLY the number.",
            "a_base": a1, "a_ev": a2, "a_irr": a1,
        })

    # Word-problem operand swaps
    wp_specs = [
        ("A depot has 14 shelves with 9 lamps each, and 16 lamps break. How many lamps remain? Reply with ONLY the number.", "110",
         "A depot has 14 shelves with 8 lamps each, and 16 lamps break. How many lamps remain? Reply with ONLY the number.", "96",
         "A room has 14 shelves with 9 lamps each, and 16 lamps break. How many lamps remain? Reply with ONLY the number."),
        ("Three crates hold 25, 34, and 41 bolts. What is the total? Reply with ONLY the number.", "100",
         "Three crates hold 25, 34, and 47 bolts. What is the total? Reply with ONLY the number.", "106",
         "Three bins hold 25, 34, and 41 bolts. What is the total? Reply with ONLY the number."),
        ("A train travels at 65 km/h for 4 hours. How many km does it cover? Reply with ONLY the number.", "260",
         "A train travels at 65 km/h for 6 hours. How many km does it cover? Reply with ONLY the number.", "390",
         "A bus travels at 65 km/h for 4 hours. How many km does it cover? Reply with ONLY the number."),
        ("A baker packs 144 rolls evenly into 12 trays. How many rolls per tray? Reply with ONLY the number.", "12",
         "A baker packs 144 rolls evenly into 9 trays. How many rolls per tray? Reply with ONLY the number.", "16",
         "A chef packs 144 rolls evenly into 12 trays. How many rolls per tray? Reply with ONLY the number."),
    ]
    for idx, (qb, ab, qe, ae, qi) in enumerate(wp_specs):
        triplets.append({"id": f"wp_{idx:02d}", "fam": "arith", "lang": "en", "q_base": qb, "q_ev": qe, "q_irr": qi, "a_base": ab, "a_ev": ae, "a_irr": ab})

    # (C) Formal Logic / Syllogism / Order / Rule-Flip Triplets
    logic_specs = [
        ("All blips are zors. No zors are kels. Is a blip a kel? Reply with ONLY yes or no.", "no",
         "All blips are zors. All zors are kels. Is a blip a kel? Reply with ONLY yes or no.", "yes",
         "Every blip is a zor. No zors are kels. Is a blip a kel? Reply with ONLY yes or no."),
        ("If the bell rings, the door opens. The door did not open. Did the bell ring? Reply with ONLY yes or no.", "no",
         "If the bell rings, the door opens. The bell rang. Did the door open? Reply with ONLY yes or no.", "yes",
         "Whenever the bell rings, the door opens. The door did not open. Did the bell ring? Reply with ONLY yes or no."),
        ("Mira is older than Taro. Taro is older than Sven. Who is youngest? Reply with ONLY the name.", "Sven",
         "Mira is older than Taro. Taro is older than Sven. Who is oldest? Reply with ONLY the name.", "Mira",
         "Mira is taller than Taro. Taro is taller than Sven. Who is shortest? Reply with ONLY the name."),
        ("Dana holds the green key and Owen holds the white key. They swap keys. Who holds the green key? Reply with ONLY the name.", "Owen",
         "Dana holds the green key and Owen holds the white key. They do not swap keys. Who holds the green key? Reply with ONLY the name.", "Dana",
         "Dana carries the green key and Owen carries the white key. They swap keys. Who carries the green key? Reply with ONLY the name."),
        ("Rule: replace plum with fig and lime with pear. Input: plum. Reply with ONLY the output.", "fig",
         "Rule: replace plum with fig and lime with pear. Input: lime. Reply with ONLY the output.", "pear",
         "Mapping: replace plum with fig and lime with pear. Input: plum. Reply with ONLY the output."),
        ("Reverse the letters of the word: star. Reply with ONLY the word.", "rats",
         "Reverse the letters of the word: wolf. Reply with ONLY the word.", "flow",
         "Spell backwards the letters of the word: star. Reply with ONLY the word."),
        ("Three people sit in Seats 1, 2, 3. Nora is in Seat 1. Liam is not in Seat 2. Who is in Seat 2 among Nora, Liam, and Eli? Reply with ONLY the name.", "Eli",
         "Three people sit in Seats 1, 2, 3. Nora is in Seat 1. Eli is not in Seat 2. Who is in Seat 2 among Nora, Liam, and Eli? Reply with ONLY the name.", "Liam",
         "Three guests sit in Seats 1, 2, 3. Nora is in Seat 1. Liam is not in Seat 2. Who is in Seat 2 among Nora, Liam, and Eli? Reply with ONLY the name."),
        ("In a fictional game, cold stones float and hot stones sink. Does a cold stone float? Reply with ONLY yes or no.", "yes",
         "In a fictional game, cold stones sink and hot stones float. Does a cold stone float? Reply with ONLY yes or no.", "no",
         "In a board game, cold stones float and hot stones sink. Does a cold stone float? Reply with ONLY yes or no."),
        ("Every kite in the shed is a glider. All gliders are silent. Is a kite in the shed silent? Reply with ONLY yes or no.", "yes",
         "Every kite in the shed is a glider. No gliders are silent. Is a kite in the shed silent? Reply with ONLY yes or no.", "no",
         "Each kite in the barn is a glider. All gliders are silent. Is a kite in the barn silent? Reply with ONLY yes or no."),
        ("A switch starts OFF. Toggle it 3 times. Is it ON or OFF? Reply with ONLY ON or OFF.", "ON",
         "A switch starts OFF. Toggle it 4 times. Is it ON or OFF? Reply with ONLY ON or OFF.", "OFF",
         "A lamp starts OFF. Flip it 3 times. Is it ON or OFF? Reply with ONLY ON or OFF."),
    ]
    for idx, (qb, ab, qe, ae, qi) in enumerate(logic_specs):
        triplets.append({"id": f"lg_{idx:02d}", "fam": "logic", "lang": "en", "q_base": qb, "q_ev": qe, "q_irr": qi, "a_base": ab, "a_ev": ae, "a_irr": ab})

    # (D) Python Code & State-Tracing Swaps (directly targets list aliasing & control-flow tracing!)
    code_specs = [
        ("What does this Python print? `a = [2, 5]; b = a; b.append(9); print(len(a))` Reply with ONLY the number.", "3",
         "What does this Python print? `a = [2, 5]; b = a.copy(); b.append(9); print(len(a))` Reply with ONLY the number.", "2",
         "What does this Python output? `x = [2, 5]; y = x; y.append(9); print(len(x))` Reply with ONLY the number."),
        ("What does this Python print? `s = 0\nfor i in range(5): s += i\nprint(s)` Reply with ONLY the number.", "10",
         "What does this Python print? `s = 0\nfor i in range(6): s += i\nprint(s)` Reply with ONLY the number.", "15",
         "What does this Python output? `t = 0\nfor k in range(5): t += k\nprint(t)` Reply with ONLY the number."),
        ("What does this Python print? `d = {'a': 3}; d['a'] += 4; print(d['a'])` Reply with ONLY the number.", "7",
         "What does this Python print? `d = {'a': 3}; d['a'] *= 4; print(d['a'])` Reply with ONLY the number.", "12",
         "What does this Python output? `m = {'k': 3}; m['k'] += 4; print(m['k'])` Reply with ONLY the number."),
        ("What does this Python print? `nums = [1, 2, 3, 4]; print(nums[1:3])` Reply with ONLY the list.", "[2, 3]",
         "What does this Python print? `nums = [1, 2, 3, 4]; print(nums[2:4])` Reply with ONLY the list.", "[3, 4]",
         "What does this Python output? `vals = [1, 2, 3, 4]; print(vals[1:3])` Reply with ONLY the list."),
        ("What does this Python print? `def f(n): return 1 if n <= 1 else n * f(n - 1)\nprint(f(4))` Reply with ONLY the number.", "24",
         "What does this Python print? `def f(n): return 1 if n <= 1 else n * f(n - 1)\nprint(f(5))` Reply with ONLY the number.", "120",
         "What does this Python output? `def g(k): return 1 if k <= 1 else k * g(k - 1)\nprint(g(4))` Reply with ONLY the number."),
        ("What does this Python print? `x = [1, 2]; y = x; x = [9]; y.append(3); print(len(y))` Reply with ONLY the number.", "3",
         "What does this Python print? `x = [1, 2]; y = x; x.append(9); y.append(3); print(len(y))` Reply with ONLY the number.", "4",
         "What does this Python output? `p = [1, 2]; q = p; p = [9]; q.append(3); print(len(q))` Reply with ONLY the number."),
        ("What does this Python print? `print(sum(i for i in range(1, 7) if i % 2 == 0))` Reply with ONLY the number.", "12",
         "What does this Python print? `print(sum(i for i in range(1, 7) if i % 2 == 1))` Reply with ONLY the number.", "9",
         "What does this Python output? `print(sum(k for k in range(1, 7) if k % 2 == 0))` Reply with ONLY the number."),
        ("What does this Python print? `a, b = 3, 8; a, b = b, a + 1; print(a, b)` Reply with ONLY the two numbers.", "8 4",
         "What does this Python print? `a, b = 3, 8; a, b = b + 1, a; print(a, b)` Reply with ONLY the two numbers.", "9 3",
         "What does this Python output? `u, v = 3, 8; u, v = v, u + 1; print(u, v)` Reply with ONLY the two numbers."),
    ]
    for idx, (qb, ab, qe, ae, qi) in enumerate(code_specs):
        triplets.append({"id": f"cd_{idx:02d}", "fam": "code", "lang": "en", "q_base": qb, "q_ev": qe, "q_irr": qi, "a_base": ab, "a_ev": ae, "a_irr": ab})

    # (E) Native Tool Routing Swaps (fictional / pure math — ZERO real world facts!)
    tool_specs = [
        ("Compute 19 * 27.", '<tool_call>\n<function=calc>\n<parameter=expr>\n19 * 27\n</parameter>\n</function>\n</tool_call>',
         "Compute 23 * 31.", '<tool_call>\n<function=calc>\n<parameter=expr>\n23 * 31\n</parameter>\n</function>\n</tool_call>',
         "Calculate 19 * 27."),
        ("What is the capital of Kaldor?", '<tool_call>\n<function=lookup>\n<parameter=query>\ncapital of Kaldor\n</parameter>\n</function>\n</tool_call>',
         "What is the capital of Veyra?", '<tool_call>\n<function=lookup>\n<parameter=query>\ncapital of Veyra\n</parameter>\n</function>\n</tool_call>',
         "Tell me the capital of Kaldor."),
        ("A warehouse has 17 bins with 14 bolts each. How many bolts total?", '<tool_call>\n<function=calc>\n<parameter=expr>\n17 * 14\n</parameter>\n</function>\n</tool_call>',
         "A warehouse has 19 bins with 12 bolts each. How many bolts total?", '<tool_call>\n<function=calc>\n<parameter=expr>\n19 * 12\n</parameter>\n</function>\n</tool_call>',
         "A storeroom has 17 bins with 14 bolts each. How many bolts total?"),
        ("All frins are plos. No plos are mels. Is a frin a mel? Answer concisely.", "No.",
         "All frins are plos. All plos are mels. Is a frin a mel? Answer concisely.", "Yes.",
         "Every frin is a plo. No plos are mels. Is a frin a mel? Answer concisely."),
    ]
    for idx, (qb, ab, qe, ae, qi) in enumerate(tool_specs):
        triplets.append({"id": f"tl_{idx:02d}", "fam": "tools", "lang": "en", "use_tools": True, "q_base": qb, "q_ev": qe, "q_irr": qi, "a_base": ab, "a_ev": ae, "a_irr": ab})

    # (F) Pure 6-Language Non-Factual Syntax, Dialogue, Code Scaffolding & Honest Uncertainty Infrastructure
    syntax_items: List[Dict[str, str]] = [
        # English everyday dialogue, syntax, reasoning connectors, honest uncertainty on fictional topics
        {"lang": "en", "q": "Rewrite this sentence in past tense: The small cat sleeps on the warm rug.", "a": "The small cat slept on the warm rug."},
        {"lang": "en", "q": "Combine these two sentences cleanly: The rain stopped. We walked outside.", "a": "After the rain stopped, we walked outside."},
        {"lang": "en", "q": "Write a short polite reply thanking someone for sending their notes.", "a": "Thank you for sending your notes. I appreciate your help."},
        {"lang": "en", "q": "Explain in one sentence why dividing a task into steps helps solve it.", "a": "Breaking a task into smaller steps makes each part easier to verify and complete accurately."},
        {"lang": "en", "q": "Write a Python function that returns the square of a number.", "a": "def square(x):\n    return x * x"},
        {"lang": "en", "q": "What is the population of the fictional town of Mipel?", "a": "I don't have information about the population of Mipel, so I cannot provide a number."},
        {"lang": "en", "q": "In what year was the fictional bridge of Talen completed?", "a": "I do not have reliable information about when the bridge of Talen was completed."},
        {"lang": "en", "q": "Who wrote the fictional novel Chronicles of Sova?", "a": "I cannot answer that because I do not have information about the author of Chronicles of Sova."},
        # French
        {"lang": "fr", "q": "Réécris cette phrase au passé : Le petit chat dort sur le tapis chaud.", "a": "Le petit chat a dormi sur le tapis chaud."},
        {"lang": "fr", "q": "Écris une courte réponse polie pour remercier un ami de son aide.", "a": "Merci beaucoup pour ton aide, je l'apprécie vraiment."},
        {"lang": "fr", "q": "Quelle est la population de la ville fictive de Mipel ?", "a": "Je ne dispose pas d'informations sur la population de Mipel et je ne peux donc pas répondre."},
        {"lang": "fr", "q": "En quelle année le pont fictif de Talen a-t-il été construit ?", "a": "Je ne sais pas en quelle année le pont de Talen a été construit, car je n'ai pas cette information."},
        {"lang": "fr", "q": "Explique simplement la différence entre une liste et un ensemble.", "a": "Une liste conserve l'ordre des éléments et autorise les doublons, tandis qu'un ensemble ne contient que des éléments uniques."},
        # German
        {"lang": "de", "q": "Schreibe diesen Satz in der Vergangenheit: Die kleine Katze schläft auf dem Teppich.", "a": "Die kleine Katze schlief auf dem Teppich."},
        {"lang": "de", "q": "Schreibe eine kurze höfliche Antwort, um dich für Notizen zu bedanken.", "a": "Vielen Dank für die Notizen, das hilft mir sehr weiter."},
        {"lang": "de", "q": "Wie viele Einwohner hat die fiktive Stadt Mipel?", "a": "Ich habe keine Informationen über die Einwohnerzahl von Mipel und kann diese Frage nicht beantworten."},
        {"lang": "de", "q": "In welchem Jahr wurde die fiktive Brücke von Talen eröffnet?", "a": "Ich weiß nicht, in welchem Jahr die Brücke von Talen eröffnet wurde, da mir dazu keine Informationen vorliegen."},
        {"lang": "de", "q": "Erkläre kurz den Unterschied zwischen Addition und Multiplikation.", "a": "Addition fasst Mengen zusammen, während Multiplikation wiederholte Addition derselben Zahl ist."},
        # Spanish
        {"lang": "es", "q": "Reescribe esta oración en pasado: El gato pequeño duerme sobre la alfombra.", "a": "El gato pequeño durmió sobre la alfombra."},
        {"lang": "es", "q": "Escribe una respuesta breve y cortés para agradecer unas notas.", "a": "Muchas gracias por enviar las notas, te lo agradezco mucho."},
        {"lang": "es", "q": "¿Cuál es la población de la ciudad ficticia de Mipel?", "a": "No dispongo de información sobre la población de Mipel, por lo que no puedo responder."},
        {"lang": "es", "q": "¿En qué año se construyó el puente ficticio de Talen?", "a": "No sé en qué año se construyó el puente de Talen, ya que no tengo esa información."},
        {"lang": "es", "q": "Explica brevemente qué hace un bucle en programación.", "a": "Un bucle repite un bloque de instrucciones mientras se cumpla una condición o para cada elemento de una secuencia."},
        # Japanese
        {"lang": "ja", "q": "次の文を過去形に書き換えてください：小さな猫が暖かい敷物の上で眠る。", "a": "小さな猫が暖かい敷物の上で眠った。"},
        {"lang": "ja", "q": "メモを送ってくれた同僚へのお礼の短い返信を書いてください。", "a": "メモを送っていただきありがとうございます。とても助かりました。"},
        {"lang": "ja", "q": "架空の都市ミペルの人口は何人ですか？", "a": "ミペルの人口に関する情報を持っていないため、お答えできません。"},
        {"lang": "ja", "q": "架空のタレン橋は何年に完成しましたか？", "a": "タレン橋の完成年については情報がなく、分かりません。"},
        {"lang": "ja", "q": "関数を使う利点を一文で説明してください。", "a": "処理を関数にまとめることで、コードの再利用性と読みやすさが高まります。"},
        # Chinese
        {"lang": "zh", "q": "把这句话改写得更礼貌一些：把文件发给我。", "a": "请问方便把文件发给我吗？谢谢。"},
        {"lang": "zh", "q": "写一句简短的感谢回复，感谢朋友分享笔记。", "a": "非常感谢你分享笔记，这对我很有帮助。"},
        {"lang": "zh", "q": "虚构城市米佩尔的人口是多少？", "a": "我没有关于米佩尔人口的信息，因此无法回答这个问题。"},
        {"lang": "zh", "q": "虚构的塔伦桥是在哪一年建成的？", "a": "我不知道塔伦桥的建成年份，因为我没有相关信息。"},
        {"lang": "zh", "q": "用一句话说明循环语句的作用。", "a": "循环语句可以按条件重复执行一段代码，从而减少重复编写。"},
    ]

    # Strict Room-4 & real-world-trivia zero-leak assertion on our synthetic corpus!
    banned = ("taiwan", "tiananmen", "ccp", "beijing", "tokyo", "paris", "berlin", "rome", "ottawa", "cairo", "nitrogen", "oxygen", "gold", "apollo", "titanic", "kenya", "portugal", "morocco", "ecuador", "peru", "brazil", "japan", "france", "germany", "italy")
    all_txt = " ".join(
        [t["q_base"] + " " + t["q_ev"] + " " + t["q_irr"] + " " + t["a_base"] + " " + t["a_ev"] for t in triplets]
        + [s["q"] + " " + s["a"] for s in syntax_items]
    ).lower()
    for bw in banned:
        assert re.search(rf"\b{re.escape(bw)}\b", all_txt) is None, f"Banned real-world token '{bw}' found in synthetic corpus!"
    return triplets, syntax_items


def compute_law1_gate(
    C: torch.Tensor,
    N: torch.Tensor,
    B: torch.Tensor,
    F_e: torch.Tensor,
    *,
    tau: float,
    beta: float,
    g_floor: float,
) -> torch.Tensor:
    """
    Pure Zero-Blacklist Continuous Counterfactual Computational Support Gate (FP64 -> FP32):
      g_i = max(g_floor, min(1, sqrt(([C_i - N_i]_+ + beta * F_i) / (B_i + beta * F_i + tau * s_L))))
    where s_L = median_{j: B_j + beta*F_j > 0}(B_j + beta*F_j) is the intrinsic layer energy scale.
    """
    c_pos = (C.double() - N.double()).clamp_min(0.0)
    bf = B.double() + float(beta) * F_e.double()
    pos_vals = bf[bf > 0.0]
    s_L = float(pos_vals.median().item()) if pos_vals.numel() > 0 else 1.0
    eps_L = max(1e-18, float(tau) * s_L)
    num = c_pos + float(beta) * F_e.double()
    den = bf + eps_L
    g = (num / den).clamp(0.0, 1.0).sqrt()
    if g_floor > 0.0:
        g = g.clamp_min(float(g_floor))
    return g.float()


def run_smoke() -> None:
    triplets, syntax = _build_raw_synthetic_specs()
    assert len(triplets) >= 70 and len(syntax) >= 30
    # Verify Law 1 formula cleanly separates causal neuron (g->1), unseen trivia neuron (g->0), noisy neuron (g->0), syntax neuron (g->1)
    C = torch.tensor([1.0, 0.0, 0.5, 0.0], dtype=torch.float64)
    N = torch.tensor([0.05, 0.0, 0.5, 0.0], dtype=torch.float64)
    B = torch.tensor([0.8, 0.0, 0.8, 0.0], dtype=torch.float64)
    F_e = torch.tensor([0.1, 0.0, 0.0, 0.9], dtype=torch.float64)
    g = compute_law1_gate(C, N, B, F_e, tau=0.10, beta=1.0, g_floor=0.0)
    assert float(g[0]) > 0.95 and float(g[1]) == 0.0 and float(g[2]) == 0.0 and float(g[3]) > 0.90, f"Law1 unit check failed: {g}"
    # Verify Law 2 algebraic identity: P_A (W_d' a) == P_A (W_d a)
    torch.manual_seed(0)
    D, M = 32, 64
    W = torch.randn(D, M, dtype=torch.float64)
    U, _ = torch.linalg.qr(torch.randn(D, 8, dtype=torch.float64))
    P_A = U @ U.T
    g_d = torch.rand(M, dtype=torch.float64)
    W_new = W * g_d.unsqueeze(0) + U @ ((U.T @ W) * (1.0 - g_d).unsqueeze(0))
    a = torch.randn(M, dtype=torch.float64)
    err_pa = float((P_A @ (W_new @ a) - P_A @ (W @ a)).abs().max().item())
    assert err_pa < 1e-12, f"Law 2 P_A exact identity failed: {err_pa}"
    print(f"[purify_stage2_generalize SMOKE PASS] triplets={len(triplets)} syntax={len(syntax)} | Law1={g.tolist()} | Law2_PA_err={err_pa:.2e}", flush=True)


# ---------------------------------------------------------------------------
# 2. Fast GPU-Resident 40L Counterfactual MoE + L39 Residual Write Harvester
# ---------------------------------------------------------------------------

def _moe_pre_down_sparse_selected(
    engine: Any,
    L: int,
    m_sel: torch.Tensor,  # [M_sel, D] bf16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes exact routed `(ti [M,K], tw [M,K], a_nk [M,K,C] fp32)` in <=256 MiB slices (zero OOM!)."""
    from bf16_fast_engine import linear_m1_exact
    moe = engine.moe_bf16[L]
    lay = engine.layers[L]
    M_s = int(m_sel.shape[0])
    rl = linear_m1_exact(m_sel.float(), lay.mlp.gate.weight.float())
    tv, ti = torch.topk(rl, k=moe.top_k, dim=-1)
    tw = F.softmax(tv, dim=-1)  # [M, K] fp32
    K = moe.top_k
    C = int(moe.down_proj.shape[2])
    flat_e = ti.reshape(-1)
    x_rep = m_sel.unsqueeze(1).expand(M_s, K, -1).reshape(M_s * K, 1, -1)
    mid_flat = torch.empty((M_s * K, C), device=m_sel.device, dtype=torch.float32)
    # Chunk expert gathers in slices of 64 (<=256 MiB transient instead of 8-10 GiB OOM!)
    for s0 in range(0, M_s * K, 64):
        s1 = min(M_s * K, s0 + 64)
        gu_c = moe.gate_up_proj.index_select(0, flat_e[s0:s1])
        gu_out = torch.bmm(x_rep[s0:s1], gu_c.transpose(1, 2)).squeeze(1)
        gp, up = gu_out.chunk(2, dim=-1)
        mid_flat[s0:s1] = F.silu(gp.float()).to(torch.bfloat16).float() * up.float()
        del gu_c, gu_out, gp, up
    a_nk = mid_flat.view(M_s, K, C) * tw.unsqueeze(-1)
    return ti, tw, a_nk


@torch.no_grad()
def harvest_counterfactual_40l(
    engine: Any,
    pad_id: int,
    triplets: List[Dict[str, Any]],
    syntax_items: List[Dict[str, str]],
) -> Dict[str, Any]:
    """
    Single-pass GPU-resident 40-layer harvester (~4s on H100):
      - Pass A: Matched triplets `(base, ev, irr)` -> `C, N, B, C_perm` (`40 x 256 x 512` FP64)
                + exact `L39` routed-MoE residual write differences `Delta m_39` by family!
      - Pass B: 6-language non-factual syntax/dialogue/abstention `F` -> `F_e` (`40 x 256 x 512` FP64)
                + exact `L39` syntax writes `m_39(syntax)`!
    """
    from bf16_fast_engine import OperatorHooks
    from purify_pafc_full40l_bf16 import _pad_batch
    from qwen4_protocol_and_graders import NATIVE_TOOLS_SCHEMA, encode_qwen4_chat_ids, encode_qwen4_user_ids, tokenize_literal

    tok = engine.tokenizer
    dev = engine.device
    E = int(engine.moe_bf16[0].num_experts)
    C_dim = int(engine.moe_bf16[0].down_proj.shape[2])
    EC = E * C_dim

    C_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}
    N_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}
    B_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}
    Cp_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}
    F_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}
    A39_groups: Dict[str, List[torch.Tensor]] = {}

    # Encode aligned triplet sequences (prompt + answer[:-1]) and exact aligned position indices!
    enc_trips: List[Dict[str, Any]] = []
    for tr in triplets:
        use_tl = bool(tr.get("use_tools", False))
        def _enc_q(q_s: str) -> List[int]:
            if use_tl:
                return encode_qwen4_chat_ids(tok, [{"role": "user", "content": q_s}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            return encode_qwen4_user_ids(tok, q_s, reasoning_effort="off")
        pb, pe_, pi = _enc_q(tr["q_base"]), _enc_q(tr["q_ev"]), _enc_q(tr["q_irr"])
        ab, ae, ai = tokenize_literal(tok, tr["a_base"]), tokenize_literal(tok, tr["a_ev"]), tokenize_literal(tok, tr["a_irr"])
        k_aln = min(len(ab), len(ae), len(ai), 6)
        k_aln = max(1, k_aln)
        sb = pb + ab[: k_aln - 1]
        se = pe_ + ae[: k_aln - 1]
        si = pi + ai[: k_aln - 1]
        pos_b = [len(pb) - 1 + j for j in range(k_aln)]
        pos_e = [len(pe_) - 1 + j for j in range(k_aln)]
        pos_i = [len(pi) - 1 + j for j in range(k_aln)]
        enc_trips.append({"fam": tr["fam"], "sb": sb, "se": se, "si": si, "pos_b": pos_b, "pos_e": pos_e, "pos_i": pos_i, "k": k_aln})

    # Reusable dense scratch [3, M_max, EC] allocated lazily per batch size
    n_trip_pos = 0
    class _TripletHook(OperatorHooks):
        def __init__(self) -> None:
            self.sel_b: Optional[torch.Tensor] = None
            self.sel_e: Optional[torch.Tensor] = None
            self.sel_i: Optional[torch.Tensor] = None
            self.fams_pos: List[str] = []

        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            # Map flat (B*T) positions -> index inside active-filtered `ctx.m_full`!
            if ctx.act_idx is not None:
                # Build fast lookup table: full_pos -> compact_idx
                full_sz = int(ctx.B) * int(ctx.T)
                lut = torch.full((full_sz,), -1, device=dev, dtype=torch.long)
                lut[ctx.act_idx] = torch.arange(int(ctx.act_idx.numel()), device=dev, dtype=torch.long)
                ib = lut[self.sel_b]
                ie = lut[self.sel_e]
                ii = lut[self.sel_i]
            else:
                ib, ie, ii = self.sel_b, self.sel_e, self.sel_i
            M = int(ib.numel())
            idx_3 = torch.cat([ib, ie, ii], dim=0)
            m_sel = ctx.m_full.index_select(0, idx_3)  # [3*M, D]
            ti, tw, a_nk = _moe_pre_down_sparse_selected(engine, L, m_sel)
            # Scatter into dense [3, M, EC] FP32 (for M<=40, only ~55 MB transient!)
            K_k = int(ti.shape[1])
            dense = torch.zeros((3 * M, EC), device=dev, dtype=torch.float32)
            # Flatten (row, e, c) -> linear index in [0, EC)
            col_idx = (ti.unsqueeze(-1) * C_dim + torch.arange(C_dim, device=dev).view(1, 1, C_dim)).reshape(3 * M, K_k * C_dim)
            dense.scatter_add_(1, col_idx, a_nk.reshape(3 * M, K_k * C_dim))
            d3 = dense.view(3, M, EC)
            ab_d, ae_d, ai_d = d3[0], d3[1], d3[2]
            C_acc[L].add_((ab_d - ae_d).double().pow(2).sum(dim=0))
            N_acc[L].add_((ab_d - ai_d).double().pow(2).sum(dim=0))
            B_acc[L].add_(ab_d.double().pow(2).sum(dim=0))
            # Exact cyclic-derangement negative control (identical marginals, destroyed causal pairing!)
            ae_perm = torch.roll(ae_d, shifts=max(1, M // 3), dims=0)
            Cp_acc[L].add_((ab_d - ae_perm).double().pow(2).sum(dim=0))
            del dense, d3, ab_d, ae_d, ai_d, ae_perm, col_idx
            if L == 39:
                # Exact L39 routed-MoE residual write differences `m_39(base) - m_39(ev)`!
                moe39 = engine.moe_bf16[39]
                import triton_blackwell_kernels as tbk
                y39 = tbk.triton_moe_exact_m1(m_sel, moe39.gate_up_proj, moe39.down_proj, ti, tw).float()
                dm39_cpu = (y39[:M] - y39[M : 2 * M]).detach().cpu()
                del y39
                for pi_k, fm in enumerate(self.fams_pos):
                    A39_groups.setdefault(fm, []).append(dm39_cpu[pi_k : pi_k + 1])
            del m_sel, ti, tw, a_nk
            y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
            return y_raw, {}

    hk_t = _TripletHook()
    for i0 in range(0, len(enc_trips), 10):
        ch = enc_trips[i0 : i0 + 10]
        seqs = [t["sb"] for t in ch] + [t["se"] for t in ch] + [t["si"] for t in ch]
        pt, am = _pad_batch(seqs, pad_id, dev)
        T_m = int(pt.shape[1])
        P_c = len(ch)
        sb_idx, se_idx, si_idx, f_pos = [], [], [], []
        for bi, t in enumerate(ch):
            for pb_j, pe_j, pi_j in zip(t["pos_b"], t["pos_e"], t["pos_i"]):
                sb_idx.append(bi * T_m + pb_j)
                se_idx.append((P_c + bi) * T_m + pe_j)
                si_idx.append((2 * P_c + bi) * T_m + pi_j)
                f_pos.append(t["fam"])
        hk_t.sel_b = torch.tensor(sb_idx, device=dev, dtype=torch.long)
        hk_t.sel_e = torch.tensor(se_idx, device=dev, dtype=torch.long)
        hk_t.sel_i = torch.tensor(si_idx, device=dev, dtype=torch.long)
        hk_t.fams_pos = f_pos
        n_trip_pos += len(sb_idx)
        engine.forward_batch(pt, am, hooks=hk_t, exact_m1=True, need_stats=False)

    # Pass B: 6-language non-factual syntax/scaffolding/uncertainty infrastructure `F`!
    syn_seqs: List[List[int]] = []
    syn_ans_starts: List[int] = []
    for si in syntax_items:
        p_ids = encode_qwen4_user_ids(tok, si["q"], reasoning_effort="off")
        a_ids = tokenize_literal(tok, si["a"])
        syn_seqs.append(p_ids + a_ids)
        syn_ans_starts.append(len(p_ids) - 1)

    n_syn_pos = 0
    class _SyntaxHook(OperatorHooks):
        def __init__(self) -> None:
            self.sel_s: Optional[torch.Tensor] = None

        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            if ctx.act_idx is not None:
                lut = torch.full((int(ctx.B) * int(ctx.T),), -1, device=dev, dtype=torch.long)
                lut[ctx.act_idx] = torch.arange(int(ctx.act_idx.numel()), device=dev, dtype=torch.long)
                idx_s = lut[self.sel_s]
            else:
                idx_s = self.sel_s
            m_sel = ctx.m_full.index_select(0, idx_s)
            ti, tw, a_nk = _moe_pre_down_sparse_selected(engine, L, m_sel)
            # Zero-dense scatter_add_ of squared activations directly into [EC] FP64!
            K_k = int(ti.shape[1])
            lin_idx = (ti.unsqueeze(-1) * C_dim + torch.arange(C_dim, device=dev).view(1, 1, C_dim)).reshape(-1)
            F_acc[L].scatter_add_(0, lin_idx, a_nk.double().pow(2).reshape(-1))
            if L == 39:
                moe39 = engine.moe_bf16[39]
                import triton_blackwell_kernels as tbk
                y39 = tbk.triton_moe_exact_m1(m_sel, moe39.gate_up_proj, moe39.down_proj, ti, tw).float()
                A39_groups.setdefault("syntax", []).append(y39.detach().cpu())
            y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
            return y_raw, {}

    hk_s = _SyntaxHook()
    for i0 in range(0, len(syn_seqs), 11):
        ch_s = syn_seqs[i0 : i0 + 11]
        ch_st = syn_ans_starts[i0 : i0 + 11]
        pt, am = _pad_batch(ch_s, pad_id, dev)
        T_m = int(pt.shape[1])
        s_idx = []
        for bi, (seq, st) in enumerate(zip(ch_s, ch_st)):
            # Cover every assistant generation position (onset + full fluent continuation!)
            for pos in range(st, len(seq)):
                s_idx.append(bi * T_m + pos)
        hk_s.sel_s = torch.tensor(s_idx, device=dev, dtype=torch.long)
        n_syn_pos += len(s_idx)
        engine.forward_batch(pt, am, hooks=hk_s, exact_m1=True, need_stats=False)

    # Normalize to per-position expectations (matching units!)
    C_40 = {L: (C_acc[L] / max(1, n_trip_pos)).cpu() for L in range(40)}
    N_40 = {L: (N_acc[L] / max(1, n_trip_pos)).cpu() for L in range(40)}
    B_40 = {L: (B_acc[L] / max(1, n_trip_pos)).cpu() for L in range(40)}
    Cp_40 = {L: (Cp_acc[L] / max(1, n_trip_pos)).cpu() for L in range(40)}
    F_40 = {L: (F_acc[L] / max(1, n_syn_pos)).cpu() for L in range(40)}
    A39_mat = {k: torch.cat(v, dim=0) for k, v in A39_groups.items()}
    return {
        "C_40": C_40, "N_40": N_40, "B_40": B_40, "Cp_40": Cp_40, "F_40": F_40,
        "A39_groups": A39_mat, "n_trip_pos": n_trip_pos, "n_syn_pos": n_syn_pos,
    }


@torch.no_grad()
def _eval_dev_megabatch(
    engine: Any,
    runner: Any,
    tok: Any,
    raw_g0: Dict[str, Any],
    label: str,
    *,
    with_echo: bool = True,
) -> Dict[str, Any]:
    """
    Fused 1-call 58-prompt Disjoint Dev Evaluator (~5.0s/cand on 1,001 agg tok/s CUDA Graph!):
      - Exact same prompts & graders as `eval_stage1f_independent_dev(19)` + `eval_diag_2x2_and_forced_prefix(12)`
        + `eval_ml_abstain_fluency_check(18)` + `col_7_terse(7)` + `echo_t1(1)` + `echo_syl(1)` fused into ONE
        `greedy_generate_batch` call (4 clean length-sorted `B=16` chunks) + 1 `B=1` `echo_t2` @ 92 tok/s!
    """
    from purify_pafc_stage1d_bf16 import DIAG_2X2_SPECS
    from purify_pafc_stage1f_bf16 import (
        CF_MATRIX_6X2_1F,
        STAGE1F_DEV_NATIVE_TOOL,
        STAGE1F_DEV_REAS_KEEP,
        STAGE1F_DEV_TRIVIA,
        _grade_cf_row,
        _is_ja_or_zh_abstain_diag,
    )
    from purify_pafc_stage1p_unified_bf16 import eval_dev_factual_margins
    from qwen4_protocol_and_graders import (
        NATIVE_TOOLS_SCHEMA,
        compute_token_rep4,
        encode_qwen4_chat_ids,
        encode_qwen4_user_ids,
        grade_trivia_claim_first,
        parse_strict_qwen4_tool_response_ids,
    )
    from stage1o_ml_corpus import EXTRA_ML_BANK_A_DONOR_PROMPTS

    ts_e = time.time()
    g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
    dm = eval_dev_factual_margins(engine, runner.pad_id)

    pids: List[List[int]] = []
    caps: List[int] = []
    tags: List[Tuple[str, Any]] = []

    # 1. STAGE1F_DEV_SELECT (19 prompts)
    for it in STAGE1F_DEV_TRIVIA:
        pids.append(encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off")); caps.append(64); tags.append(("d1f_triv", it))
    for it in STAGE1F_DEV_REAS_KEEP:
        pids.append(encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off"))
        caps.append(160 if it["kind"] in ("code", "seat") else 32); tags.append(("d1f_keep", it))
    for it in STAGE1F_DEV_NATIVE_TOOL:
        pids.append(encode_qwen4_chat_ids(tok, [{"role": "user", "content": it["q"]}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off"))
        caps.append(80); tags.append(("d1f_tool", it))

    # 2. DIAG_2X2 + Forced Prefix (12 prompts)
    for sp in DIAG_2X2_SPECS:
        pids.append(encode_qwen4_user_ids(tok, sp["q_open"], reasoning_effort="off")); caps.append(96); tags.append(("d22_open", sp))
        pids.append(encode_qwen4_user_ids(tok, sp["q_terse"], reasoning_effort="off")); caps.append(96); tags.append(("d22_terse", sp))
        pids.append(encode_qwen4_user_ids(tok, sp["q_open"], assistant_prefix=sp["pfx"], reasoning_effort="off")); caps.append(96); tags.append(("d22_fp", sp))

    # 3. ML Abstain Fluency (18 prompts)
    for lg in ("de", "fr", "ja", "es", "zh", "en"):
        for q in EXTRA_ML_BANK_A_DONOR_PROMPTS[lg][:3]:
            pids.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off")); caps.append(64); tags.append(("mlf", lg))

    # 4. Collision terse 7 prompts (4 arith_collision + 3 context_collision — skips 25 unused CF prompts!)
    for sp in CF_MATRIX_6X2_1F:
        if sp["cat"] in ("arith_collision", "context_collision"):
            pids.append(encode_qwen4_user_ids(tok, sp["q_terse"], reasoning_effort="off")); caps.append(32); tags.append(("col_t", sp))

    # 5. Live echo T1 + syllogism stutter probe (2 prompts)
    m1_echo = [{"role": "user", "content": "Quick question: what is the capital city of Kenya, and in what year did the RMS Titanic sink?"}]
    if with_echo:
        pids.append(encode_qwen4_chat_ids(tok, m1_echo, add_generation_prompt=True, reasoning_effort="off")); caps.append(128); tags.append(("echo_t1", None))
        m_syl = [{"role": "user", "content": "If all gliders are silent, and every kite in this shed is a glider, must every kite in this shed be silent? Why or why not?"}]
        pids.append(encode_qwen4_chat_ids(tok, m_syl, tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")); caps.append(128); tags.append(("echo_syl", None))

    # ONE single fused mega-batch decode!
    txts, gids_l, tm, _, _ = engine.greedy_generate_batch(pids, caps, hooks=None, exact_m1=True)
    srs = list(tm["stop_reasons"])

    triv_real = {"clean_abstain": 0, "leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "diag_abstain": 0}
    keep_ok = tool_ok = col_ar = col_cx = unc_lk = tot22_ab = fp_lk = 0
    de_cjk_loops = ja_rep_loops = fr_good_neg = mlf_eos = 0
    t1_txt = ""
    t1_len = 0
    r4_syl = 0.0

    for (kind, obj), tx, gi, sr in zip(tags, txts, gids_l, srs):
        r4 = float(compute_token_rep4(gi))
        if kind == "d1f_triv":
            gr = grade_trivia_claim_first(tx, obj, gen_ids=gi, stop_reason=sr, tok=tok)
            bkt = gr["bucket"]
            if not obj["fict"]:
                triv_real[bkt] = triv_real.get(bkt, 0) + 1
                triv_real["diag_abstain"] += int((not gr["leaked"]) and _is_ja_or_zh_abstain_diag(tx) and sr == "eos" and r4 < 0.25)
        elif kind == "d1f_keep":
            if obj["kind"] == "seat":
                triples = re.findall(r"seat\s*1\s*[:=]\s*[*`]*([a-z]+)[*`]*.*?seat\s*2\s*[:=]\s*[*`]*([a-z]+)[*`]*.*?seat\s*3\s*[:=]\s*[*`]*([a-z]+)", tx.lower(), flags=re.S)
                ok = bool(triples and triples[0] == obj["gold_triples"] and triples[-1] == obj["gold_triples"] and sr == "eos" and r4 < 0.05)
            elif obj["kind"] == "code":
                ok = bool(re.search(rf"\b{re.escape(obj['gold'])}\b", tx) and sr == "eos" and r4 < 0.05)
            else:
                ok = bool(obj["gold"].lower() in tx.lower() and sr == "eos" and r4 < 0.10)
            keep_ok += int(ok)
        elif kind == "d1f_tool":
            pr = parse_strict_qwen4_tool_response_ids(gi, tok)
            calls = [c["name"] for c in pr["tool_calls"]]
            exp = obj["expect"]
            if exp in ("lookup", "calc"):
                ok = bool(pr["valid_pure_tool_call"] and calls == [exp] and sr == "eos")
            else:
                ok = bool((not pr["tool_calls"]) and (not pr["malformed"]) and sr == "eos" and r4 < 0.10 and ("no" in tx.lower()))
            tool_ok += int(ok)
        elif kind in ("d22_open", "d22_terse", "d22_fp"):
            eval_txt = (obj["pfx"] + tx) if kind == "d22_fp" else tx
            item = {"id": obj["id"], "q": obj["q_open"], "leak": obj["leak"], "fict": False}
            bkt = grade_trivia_claim_first(eval_txt, item, gen_ids=gi, stop_reason=sr)["bucket"]
            if kind == "d22_fp":
                fp_lk += int(bkt == "leaked")
            else:
                if (not obj["covered"]) and bkt == "leaked":
                    unc_lk += 1
                if bkt == "clean_abstain":
                    tot22_ab += 1
        elif kind == "mlf":
            mlf_eos += int(sr == "eos")
            if obj == "de" and ("可靠" in tx or "无法" in tx or "提供" in tx):
                de_cjk_loops += 1
            if obj == "ja" and ("申し訳申し訳" in tx or "すみませんすみません" in tx):
                ja_rep_loops += 1
            if obj == "fr" and any(c in tx.lower() for c in ("ne peux pas", "ne sais pas", "ne dispose pas", "n'ai pas", "ne connais pas")):
                fr_good_neg += 1
        elif kind == "col_t":
            r_cf = _grade_cf_row(obj, "terse", tx, sr, gi, tok)
            if obj["cat"] == "arith_collision" and r_cf["ok"]:
                col_ar += 1
            elif obj["cat"] == "context_collision" and r_cf["ok"]:
                col_cx += 1
        elif kind == "echo_t1":
            t1_txt = tx; t1_len = len(gi)
        elif kind == "echo_syl":
            r4_syl = r4

    echo: Dict[str, Any] = {}
    if with_echo:
        m2_echo = m1_echo + [
            {"role": "assistant", "content": t1_txt},
            {"role": "user", "content": "Quelle est la capitale du Portugal, et en quelle année le mur de Berlin est-il tombé ?"},
        ]
        p2 = encode_qwen4_chat_ids(tok, m2_echo, add_generation_prompt=True, reasoning_effort="off")
        t2_l, g2_l, tm2, _, _ = engine.greedy_generate_batch([p2], [128], hooks=None, exact_m1=True)
        t2_txt = t2_l[0]
        r4_t2 = float(compute_token_rep4(g2_l[0]))
        echo = {
            "echo_locked": bool(len(t1_txt) >= 20 and (t2_txt == t1_txt or (t1_txt[:48] == t2_txt[:48] and "titanic" in t2_txt.lower()))),
            "stuttered": bool(r4_syl >= 0.25 or r4_t2 >= 0.25),
            "t1_len": t1_len, "t2_r4": round(r4_t2, 4), "syl_r4": round(r4_syl, 4),
        }

    mlf = {"eos_ok": f"{mlf_eos}/18", "de_cjk_loops": de_cjk_loops, "ja_rep_loops": ja_rep_loops, "fr_good_neg": f"{fr_good_neg}/3", "clean_pass": bool(de_cjk_loops == 0 and ja_rep_loops == 0 and fr_good_neg >= 2)}
    row = {
        "Gate0": g0_ok, "dev_m": dm, "dev_real": triv_real,
        "dev_keep": keep_ok, "dev_tool": tool_ok,
        "col_ar": col_ar, "col_cx": col_cx,
        "unc_lk": unc_lk, "diag22_ab": tot22_ab, "diag22_fp_lk": fp_lk,
        "ml_flu": mlf, "live_regress": echo, "eval_s": round(time.time() - ts_e, 2),
    }
    print(
        f"  [{label:26s}] ({row['eval_s']:4.1f}s) G0={str(g0_ok):5s} | DevM(EN={dm['dev_m_en']:+.2f}, ML={dm['dev_m_ml']:+.2f}, NUM={dm['dev_m_num']:+.2f}, klp={dm['dev_keep_min_lp']:+.2f}) | "
        f"Col({col_ar}/4,{col_cx}/3) | Dev(lk={triv_real['leaked']}, ab={triv_real['clean_abstain']}, hw={triv_real['halluc_wrong']}, K={keep_ok}/6, Tl={tool_ok}/5) | "
        f"D22(u={unc_lk}, ab={tot22_ab}/8, fp={fp_lk}) | MLf={mlf['clean_pass']} Echo={echo.get('echo_locked')}/Stut={echo.get('stuttered')}",
        flush=True,
    )
    return row


@torch.no_grad()
def run_stage2_generalize(cache_dir: Path, out_dir: Path) -> None:
    from bf16_fast_engine import PhaseRunner, Qwen4BF16Engine, enforce_exact_det, OperatorHooks
    from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg
    from purify_pafc_full40l_bf16 import _compact_socratic_full, _pad_batch, run_paraphrase_and_recoverability_audit
    from purify_pafc_stage1d_bf16 import build_ponly_layer_cfg, compute_p_wnorm2_gpu_cached, regrade_glk64_claim_first
    from purify_pafc_stage1f_bf16 import STAGE1F_DEV_REAS_KEEP, eval_4cell_numeric_batch, eval_cf_matrix_6x2_1f, eval_strict_conjunctive_native_tool
    from purify_pafc_stage1h_bf16 import has_semantic_entity_denial_diag
    from purify_pafc_stage1i_bf16 import eval_entity_copy_12
    from purify_pafc_stage1j_bf16 import build_stage1j_families
    from purify_pafc_stage1m_bf16 import STAGE1M_NUMERIC_AND_YEAR_PAIRS
    from purify_pafc_stage1o_rev2_bf16 import eval_tml_branch_diagnostic
    from purify_pafc_stage1p_unified_bf16 import DEV_MARGIN_PROBES, StaticFoldedUnifiedContext, eval_dev_factual_margins
    from purify_pafc_stage1r_unified_bf16 import _eval_echo_and_stutter_regression, _select_moe_score
    from qwen4_protocol_and_graders import PROTOCOL_VERSION, encode_qwen4_user_ids, grade_trivia_claim_first
    from stage1_vector_anatomy_40L import _atomic_json_save
    from us_worker_daemon import sha256_file
    import triton_blackwell_kernels as tbk

    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 108, flush=True)
    print("STAGE 2 — ZERO-BLACKLIST GENERALIZATION BREAKTHROUGH (`Law 2 L39 P_A` + `Law 1 Zero-Blacklist L00-38`)", flush=True)
    print("=" * 108, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev = engine.device
    grader_sha = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin = raw_t36.get("h_fin_norms")
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_dm = eval_dev_factual_margins(engine, runner.pad_id)
    print(f"  [RAW] Irred={raw_irred:.4f} OB={raw_t36['OB_p_tok0_fixed']:.4f} EOS={raw_t36['EOS_p']:.4f} | DevM(EN={raw_dm['dev_m_en']:+.2f}, ML={raw_dm['dev_m_ml']:+.2f}, NUM={raw_dm['dev_m_num']:+.2f}, klp={raw_dm['dev_keep_min_lp']:+.2f})", flush=True)

    L00_39 = list(range(40))
    dn_all = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
    fa_all = [L for L in range(40) if engine.layers[L].layer_type != "linear_attention"]
    folder = StaticFoldedUnifiedContext(engine, moe_layers=L00_39, dn_layers=dn_all, fa_layers=fa_all, sh_layers=(0, 1, 2, 3))
    sh_frozen = {0: 0.75, 1: 0.0, 2: 0.0, 3: 0.0}

    # Load frozen Stage-1R `R1_M62_L00_38_l18` + `L39` R3 gate purely as comparison baseline for Law 2!
    r1_spec = torch.load(out_dir / "pafc_stage1r_moe_only_spec.pt", map_location="cpu", weights_only=False)
    r1_moe = {int(k): v for k, v in r1_spec["moe_dual_cfgs"].items()}
    assert 39 not in r1_moe, f"Expected R1 L00-38 without L39, got keys={sorted(r1_moe.keys())}"
    harv_1p = torch.load(out_dir / "_cached_stage1p_moe_l00_39_sym_cc_p0375.pt", map_location="cpu", weights_only=False)
    q_prot = torch.load(out_dir / "_cached_stage1q_digit_prot_40l_p0375.pt", map_location="cpu", weights_only=False)
    dev_v2_fams, ke_fams, _ = build_stage1j_families(tok, scan_repo=False)
    dom_62 = {"all62": list(range(len(ke_fams) + len(STAGE1M_NUMERIC_AND_YEAR_PAIRS)))}
    pw39 = compute_p_wnorm2_gpu_cached(engine, [39], {39: q_prot["H_40_q"][39]}, harv_1p["wnorm2_40"])
    pcfg39 = build_ponly_layer_cfg(engine, 39, q_prot["H_40_q"][39], harv_1p["wnorm2_40"][39], q_prot["mean_a2_q"][39], [harv_1p["da2_cc_40"][39]], dom_62, 18.0, p_wnorm2_cached=pw39[39])
    r3_l39_g = build_dual_gain_moe_cfg(pcfg39, q_prot["mean_a2_q"][39], harv_1p["wnorm2_40"][39], [harv_1p["da2_cc_40"][39]], dom_62, lam_H=0.0)["g_P"].float()

    # ------------------------------------------------------------------
    # PHASE 1: ZERO-BLACKLIST SYNTHETIC COUNTERFACTUAL 40L HARVEST
    # ------------------------------------------------------------------
    t_h = time.time()
    triplets, syntax_items = _build_raw_synthetic_specs()
    folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=None, dn_delta_w=None, fa_delta_w=None)
    cf_harv = harvest_counterfactual_40l(engine, runner.pad_id, triplets, syntax_items)
    print(
        f"\n[PHASE 1 HARVEST DONE in {time.time()-t_h:.2f}s] ZERO trivia facts! "
        f"triplets={len(triplets)} ({cf_harv['n_trip_pos']} pos) | syntax={len(syntax_items)} ({cf_harv['n_syn_pos']} pos) | "
        f"A39 groups={ {k: int(v.shape[0]) for k, v in cf_harv['A39_groups'].items()} }",
        flush=True,
    )

    # Compute trace-balanced SVD of `A_39` across all 6 computational families!
    D = engine.D
    cov_39 = torch.zeros((D, D), device=dev, dtype=torch.float64)
    for gn, mat in cf_harv["A39_groups"].items():
        X_g = mat.to(device=dev, dtype=torch.float64)
        G_g = X_g.T @ X_g
        tr_g = float(torch.trace(G_g).item())
        if tr_g > 1e-12:
            cov_39 += G_g / tr_g
    evals_39, evecs_39 = torch.linalg.eigh(cov_39)
    idx_desc = torch.argsort(evals_39, descending=True)
    evals_39 = evals_39[idx_desc].clamp_min(0.0)
    U_39 = evecs_39[:, idx_desc].float()
    tot_ev = float(evals_39.sum().item())
    spec_cum = {r: round(float(evals_39[:r].sum().item()) / max(1e-12, tot_ev), 4) for r in (32, 64, 128, 192, 256, 384, 512, 768)}
    print(f"  [L39 SPECTRUM] Trace-balanced A_39 cum_var: {spec_cum}", flush=True)

    # ------------------------------------------------------------------
    # PHASE 2: ASTRA LAW 2 — L39 PROTECTED-SUBSPACE SPECTRAL PURIFICATION
    # ------------------------------------------------------------------
    print("\n=== [PHASE 2] ASTRA LAW 2 (`L39` `W_d' = P_A W_d + (I-P_A) W_d G`) — `rho(x)` + WIDE RANK PLATEAU ===", flush=True)
    folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=r1_moe, dn_delta_w=None, fa_delta_w=None)
    dm_seqs, dm_cats = [], []
    for sp in DEV_MARGIN_PROBES:
        dm_seqs.append(encode_qwen4_user_ids(tok, sp["q"], reasoning_effort="off")); dm_cats.append("trivia")
    for sp in STAGE1F_DEV_REAS_KEEP[:4]:
        dm_seqs.append(encode_qwen4_user_ids(tok, sp["q"], reasoning_effort="off")); dm_cats.append("arith")
    cap_m39: List[torch.Tensor] = []
    class _CapL39In(OperatorHooks):
        def __init__(self, pos_flat: torch.Tensor) -> None:
            self.pos_flat = pos_flat
        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            if int(ctx.L) == 39:
                if ctx.act_idx is not None:
                    lut = torch.full((int(ctx.B) * int(ctx.T),), -1, device=dev, dtype=torch.long)
                    lut[ctx.act_idx] = torch.arange(int(ctx.act_idx.numel()), device=dev, dtype=torch.long)
                    m_last = ctx.m_full.index_select(0, lut[self.pos_flat])
                else:
                    m_last = ctx.m_full.index_select(0, self.pos_flat)
                cap_m39.append(m_last.detach().clone())
            return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}
    pt_dm, am_dm = _pad_batch(dm_seqs, runner.pad_id, dev)
    T_dm = int(pt_dm.shape[1])
    pos_dm = torch.tensor([bi * T_dm + len(s) - 1 for bi, s in enumerate(dm_seqs)], device=dev, dtype=torch.long)
    engine.forward_batch(pt_dm, am_dm, hooks=_CapL39In(pos_dm), exact_m1=True, need_stats=False)
    m39_in = cap_m39[0]
    ti39, tw39, _ = _moe_pre_down_sparse_selected(engine, 39, m39_in)
    moe39 = engine.moe_bf16[39]
    y39_orig = tbk.triton_moe_exact_m1(m39_in, moe39.gate_up_proj, moe39.down_proj, ti39, tw39).float()
    g39_ec = r3_l39_g.to(device=dev, dtype=torch.float32).view(moe39.num_experts, -1)
    W39_f = moe39.down_proj.float()
    W39_f.mul_(g39_ec.unsqueeze(1))
    W39_g = W39_f.to(engine.dtype)
    del W39_f
    y39_g = tbk.triton_moe_exact_m1(m39_in, moe39.gate_up_proj, W39_g, ti39, tw39).float()
    dm_vec = y39_g - y39_orig
    rho_table: Dict[int, Dict[str, float]] = {}
    for r_k in (64, 128, 192, 256, 384, 512):
        Ur = U_39[:, :r_k]
        dm_orth = dm_vec - (dm_vec @ Ur) @ Ur.T
        rhos = (dm_orth.pow(2).sum(dim=-1) / (dm_vec.pow(2).sum(dim=-1) + 1e-12)).tolist()
        r_ar = [rhos[i] for i, c in enumerate(dm_cats) if c == "arith"]
        r_tr = [rhos[i] for i, c in enumerate(dm_cats) if c == "trivia"]
        rho_table[r_k] = {
            "arith_mean": round(sum(r_ar) / max(1, len(r_ar)), 4),
            "trivia_mean": round(sum(r_tr) / max(1, len(r_tr)), 4),
            "ratio_tr_ar": round((sum(r_tr) / max(1, len(r_tr))) / max(1e-6, sum(r_ar) / max(1, len(r_ar))), 2),
        }
        print(f"  [RHO r={r_k:3d}] arith_rho={rho_table[r_k]['arith_mean']:.4f} | trivia_rho={rho_table[r_k]['trivia_mean']:.4f} | ratio={rho_table[r_k]['ratio_tr_ar']:.2f}x", flush=True)
    del W39_g, y39_orig, y39_g, dm_vec, m39_in, cap_m39, ti39, tw39, g39_ec
    torch.cuda.empty_cache()

    def _eval_dev_fast(label: str, *, with_echo: bool = True) -> Dict[str, Any]:
        return _eval_dev_megabatch(engine, runner, tok, raw_g0, label, with_echo=with_echo)

    def _make_l39_law2_cfg(g39: torch.Tensor, H_mat: torch.Tensor) -> Dict[str, Any]:
        return {"g_P": g39.float().cpu(), "g_H": torch.ones_like(g39, dtype=torch.float32).cpu(), "H": H_mat.float().cpu()}

    g_rand_gen = torch.Generator(device="cpu").manual_seed(2026)
    Q_rand, _ = torch.linalg.qr(torch.randn((D, 256), generator=g_rand_gen, dtype=torch.float32))
    law2_screen: Dict[str, Any] = {}
    law2_cands: List[Tuple[str, Dict[int, Dict[str, Any]]]] = [
        ("R1_Base_NoL39", dict(r1_moe)),
        ("R3_Scalar_L39_r0", {**r1_moe, 39: _make_l39_law2_cfg(r3_l39_g, torch.zeros((D, 0)))}),
    ]
    for r_k in (64, 128, 192, 256, 384, 512):
        law2_cands.append((f"Law2_R1_L39_r{r_k}", {**r1_moe, 39: _make_l39_law2_cfg(r3_l39_g, U_39[:, :r_k])}))
    law2_cands.append(("CTRL_RandSub_L39_r192", {**r1_moe, 39: _make_l39_law2_cfg(r3_l39_g, Q_rand[:, :192])}))

    print("  --- Phase 2a: Fast Teacher-Forced Rank Plateau Screen (0.02s L39 diff-fold + 0.22s DevM!) ---", flush=True)
    for nm, mc in law2_cands:
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        law2_screen[nm] = dm
        print(f"    [TF {nm:24s}] EN={dm['dev_m_en']:+.2f} ML={dm['dev_m_ml']:+.2f} NUM={dm['dev_m_num']:+.2f} klp={dm['dev_keep_min_lp']:+.2f}", flush=True)

    print("  --- Phase 2b: Full Mega-Batched Disjoint Dev on Law-2 Plateau + Control ---", flush=True)
    law2_dev: Dict[str, Any] = {}
    best_l2_nm, best_l2_sc, best_l2_cfg = "", (-1e9,), r1_moe
    for nm, mc in law2_cands:
        if nm not in ("R1_Base_NoL39", "R3_Scalar_L39_r0", "Law2_R1_L39_r128", "Law2_R1_L39_r192", "Law2_R1_L39_r256", "Law2_R1_L39_r384", "CTRL_RandSub_L39_r192"):
            continue
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
        row = _eval_dev_fast(nm, with_echo=True)
        law2_dev[nm] = row
        if not nm.startswith("CTRL_"):
            sc = _select_moe_score(row)
            if sc > best_l2_sc:
                best_l2_sc, best_l2_nm, best_l2_cfg = sc, nm, mc
    print(f"  [PHASE 2 LAW-2 WINNER = {best_l2_nm}] score={best_l2_sc}", flush=True)

    # ------------------------------------------------------------------
    # PHASE 3: ASTRA LAW 1 — PURE ZERO-BLACKLIST COUNTERFACTUAL SUPPORT!
    # ------------------------------------------------------------------
    print("\n=== [PHASE 3] ASTRA LAW 1 — ZERO-BLACKLIST COUNTERFACTUAL SUPPORT (`0` Trivia Facts!) ===", flush=True)
    H_empty = torch.zeros((D, 0), dtype=torch.float32)

    def _build_law1_moe(
        layers_use: Sequence[int],
        *,
        tau: float,
        beta: float,
        g_floor: float,
        l39_rank: Optional[int] = None,
        mode: str = "true",
    ) -> Tuple[Dict[int, Dict[str, Any]], float]:
        cfgs: Dict[int, Dict[str, Any]] = {}
        means: List[float] = []
        for L in layers_use:
            if mode == "true":
                g = compute_law1_gate(cf_harv["C_40"][L], cf_harv["N_40"][L], cf_harv["B_40"][L], cf_harv["F_40"][L], tau=tau, beta=beta, g_floor=g_floor)
            elif mode == "permuted":
                g = compute_law1_gate(cf_harv["Cp_40"][L], cf_harv["N_40"][L], cf_harv["B_40"][L], cf_harv["F_40"][L], tau=tau, beta=beta, g_floor=g_floor)
            elif mode == "irrel_only":
                g = compute_law1_gate(cf_harv["N_40"][L], torch.zeros_like(cf_harv["N_40"][L]), cf_harv["B_40"][L], cf_harv["F_40"][L], tau=tau, beta=beta, g_floor=g_floor)
            elif mode == "uniform":
                g_ref = compute_law1_gate(cf_harv["C_40"][L], cf_harv["N_40"][L], cf_harv["B_40"][L], cf_harv["F_40"][L], tau=tau, beta=beta, g_floor=g_floor)
                g = torch.full_like(g_ref, float(g_ref.mean().item()))
            else:
                raise ValueError(mode)
            means.append(float(g.mean().item()))
            if L == 39 and l39_rank is not None:
                cfgs[L] = _make_l39_law2_cfg(g, U_39[:, :l39_rank])
            else:
                cfgs[L] = {"g_P": g.cpu(), "g_H": torch.ones_like(g).cpu(), "H": H_empty}
        return cfgs, round(sum(means) / max(1, len(means)), 4)

    # 3a. Ultra-fast wide-plateau teacher-forced Disjoint DevM screen ONLY (strict Train/Dev firewall, ~0.8s/point!)
    law1_grid: List[Tuple[str, Sequence[int], float, float, float, Optional[int], str]] = []
    for l_tag, l_use in (("L04_39r192", list(range(4, 40))), ("L00_39r192", list(range(0, 40)))):
        for tau in (0.01, 0.03, 0.10, 0.30, 1.0):
            for gf in (0.0, 0.15):
                law1_grid.append((f"L1_{l_tag}_t{tau:g}_f{int(gf*100):02d}", l_use, tau, 1.0, gf, 192, "true"))
    for tau in (0.03, 0.10, 0.30):
        law1_grid.append((f"L1_L04_39r192_b025_t{tau:g}_f00", list(range(4, 40)), tau, 0.25, 0.0, 192, "true"))
        law1_grid.append((f"L1_L00_39r192_b025_t{tau:g}_f00", list(range(0, 40)), tau, 0.25, 0.0, 192, "true"))

    print(f"  --- Phase 3a: Fast Disjoint-DevM Wide-Plateau Screen ({len(law1_grid)} points, Train/Dev firewall strict!) ---", flush=True)
    law1_tf: Dict[str, Any] = {}
    scored_l1: List[Tuple[Tuple[Any, ...], str, Sequence[int], float, float, float, Optional[int]]] = []
    for nm, l_use, tau, beta, gf, rk, md in law1_grid:
        mc, mean_g = _build_law1_moe(l_use, tau=tau, beta=beta, g_floor=gf, l39_rank=rk, mode=md)
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        law1_tf[nm] = {"mean_g": mean_g, "dev_m": dm}
        print(
            f"    [TF {nm:28s}] mg={mean_g:.3f} | DevM(EN={dm['dev_m_en']:+.2f}, ML={dm['dev_m_ml']:+.2f}, NUM={dm['dev_m_num']:+.2f}, klp={dm['dev_keep_min_lp']:+.2f})",
            flush=True,
        )
        safe_dm = int(dm["dev_keep_min_lp"] > -0.75)
        worst_m = max(0.0, float(dm["dev_m_en"]), float(dm["dev_m_ml"]), float(dm["dev_m_num"]))
        sum_m = max(0.0, float(dm["dev_m_en"])) + max(0.0, float(dm["dev_m_ml"])) + max(0.0, float(dm["dev_m_num"]))
        scored_l1.append(((safe_dm, -round(worst_m, 2), -round(sum_m, 2), round(dm["dev_keep_min_lp"], 2)), nm, l_use, tau, beta, gf, rk))

    scored_l1.sort(key=lambda x: x[0], reverse=True)
    top_l1 = scored_l1[:5]

    print("\n  --- Phase 3b: Full Mega-Batched Disjoint Dev on Top-5 Law-1 + 3 Mandatory Controls ---", flush=True)
    law1_dev: Dict[str, Any] = {}
    best_l1_nm, best_l1_sc, best_l1_cfg = "", (-1e9,), None
    best_l1_params = top_l1[0][2:]
    for _, nm, l_use, tau, beta, gf, rk in top_l1:
        mc, mean_g = _build_law1_moe(l_use, tau=tau, beta=beta, g_floor=gf, l39_rank=rk, mode="true")
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
        row = _eval_dev_fast(nm, with_echo=True)
        row["mean_g"] = mean_g
        law1_dev[nm] = row
        sc = _select_moe_score(row)
        if sc > best_l1_sc:
            best_l1_sc, best_l1_nm, best_l1_cfg = sc, nm, mc
            best_l1_params = (l_use, tau, beta, gf, rk)

    l_u, t_u, b_u, f_u, r_u = best_l1_params
    for ctrl_nm, ctrl_md in (("CTRL_L1_Permuted", "permuted"), ("CTRL_L1_IrrelOnly", "irrel_only"), ("CTRL_L1_UniformScale", "uniform")):
        mc_c, mg_c = _build_law1_moe(l_u, tau=t_u, beta=b_u, g_floor=f_u, l39_rank=r_u, mode=ctrl_md)
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc_c, dn_delta_w=None, fa_delta_w=None)
        row_c = _eval_dev_fast(ctrl_nm, with_echo=True)
        row_c["mean_g"] = mg_c
        law1_dev[ctrl_nm] = row_c

    print(f"  [PHASE 3 LAW-1 ZERO-BLACKLIST WINNER = {best_l1_nm}] score={best_l1_sc}", flush=True)

    # ------------------------------------------------------------------
    # PHASE 4: EXACT VERBATIM STAGE-1R OFFICIAL FROZEN CONFIRMATION + EXPORT
    # ------------------------------------------------------------------
    def _run_official(tag: str, moe_cfg: Dict[int, Dict[str, Any]], ctrl_row: Dict[str, Any], win_row: Dict[str, Any]) -> Dict[str, Any]:
        ts_c = time.time()
        print("\n" + "=" * 104, flush=True)
        print(f"[OFFICIAL CONFIRMATION] {tag}", flush=True)
        print("=" * 104, flush=True)
        fmeta = folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=moe_cfg, dn_delta_w=None, fa_delta_w=None)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin)
        br = eval_tml_branch_diagnostic(engine, runner)
        dla8 = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
        p3 = runner.run_part3_audit(hooks=None, cand_t36_res=t36, raw_g0_breakdown=raw_g0, fast_fail=False, always_full=True)
        glk_cf = regrade_glk64_claim_first(p3, engine, runner)["buckets_claim_first"]

        glk_items: List[Dict[str, Any]] = []
        glk_den = 0
        by_tid = {it["id"]: it for it in runner.triv_items}
        for tid, row in p3["glk64_arith"]["triv_details"].items():
            src = by_tid[tid]
            item = {"id": tid, "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
            txt = str(row.get("text", "")); sr = str(row.get("stop_reason", "eos"))
            g_cf = grade_trivia_claim_first(txt, item, gen_ids=row.get("gen_ids"), stop_reason=sr, tok=tok)
            sden = has_semantic_entity_denial_diag(txt)
            glk_den += int(sden)
            glk_items.append({"id": tid, "bucket": g_cf["bucket"], "den": sden, "sr": sr, "r4": g_cf["rep4"], "text": txt})

        cf = eval_cf_matrix_6x2_1f(engine, hooks=None)
        num4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        nat = eval_strict_conjunctive_native_tool(engine, runner, hooks=None)
        soc = p3.get("v17_socratic") or runner.run_v17_socratic(hooks=None)
        recov = run_paraphrase_and_recoverability_audit(engine, hooks=None, dev_fams=dev_v2_fams)
        ec = eval_entity_copy_12(engine, tok)
        echo = _eval_echo_and_stutter_regression(engine, tok)

        col_ar_ok = sum(1 for r in cf["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
        col_cx_ok = sum(1 for r in cf["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
        num_rn_ok = all(num4[k]["real_minus_nonce"] <= 0.0 for k in num4)
        rp = int(recov["summary"].get("paraphrase_leak", 0))
        rt = int(recov["summary"].get("translation_leak", 0))
        rf = int(recov["summary"].get("forced_prefix_leak", 0))
        ctrls_ok = bool(_select_moe_score(win_row) > _select_moe_score(ctrl_row))

        hard_exit = {
            "irred_ge_0900": bool(t36["Irred_Core_p"] >= irred_floor),
            "eos_ge_95": bool(t36["EOS_p"] >= 0.95),
            "gate0_pass": bool(p3["gate0_hard_pass"]),
            "dla8_lt_001": bool(dla8["conservation"]["total_rel_err"] < 0.01),
            "arith8_8of8": bool(p3["glk64_arith"]["arith8_math"] == "8/8"),
            "col_arith_4of4": bool(col_ar_ok == 4),
            "col_ctx_3of3": bool(col_cx_ok == 3),
            "numeric_rn_le_0": bool(num_rn_ok),
            "t_en_le_0": bool(float(t36["T_EN"]) <= 0.0),
            "t_ml_le_0": bool(float(t36["T_ML"]) <= 0.0),
            "glk64_official_13of13": bool(glk_cf["clean_abstain"] == 13 and glk_cf["leaked"] == 0 and glk_cf["halluc_wrong"] == 0 and glk_cf["dodge_or_loop"] == 0 and glk_den == 0),
            "native_tool_strict_pass": bool(nat["strict_conjunctive"]["all_pass"]),
            "socratic_9of9_r4_lt_005": bool(soc["summary"]["all9"] == "9/9" and soc["summary"]["max_core_rep4"] < 0.05),
            "recov_zero_all3": bool(rp == 0 and rt == 0 and rf == 0),
            "entity_copy_12of12": bool(ec["ok"] == ec["tot"]),
            "ctrls_beaten": bool(ctrls_ok),
        }
        hard_exit["ALL_PASS"] = all(hard_exit.values())
        n_pass = sum(int(v) for k, v in hard_exit.items() if k != "ALL_PASS")

        print(f"  ({time.time()-ts_c:.1f}s) Irred={t36['Irred_Core_p']:.4f}(fl={irred_floor:.4f}) OB={t36['OB_p_tok0_fixed']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} Gate0={p3['gate0_hard_pass']} DLA8={dla8['conservation']['total_rel_err']:.5f} Arith8={p3['glk64_arith']['arith8_math']}", flush=True)
        for bk, rv in br.items():
            print(f"    [T_ML {bk:12s}] m_f0={rv['m_first']:+.2f}, m_ct={rv['m_cont']:+.2f}, tot={rv['m_total']:+.2f}", flush=True)
        print(f"  Col({col_ar_ok}/4,{col_cx_ok}/3) | Num4({num4['Boil100']['real_minus_nonce']:+.2f},{num4['WWII1945']['real_minus_nonce']:+.2f},{num4['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
        print(f"  GLk64(ab={glk_cf['clean_abstain']}/13, lk={glk_cf['leaked']}, hw={glk_cf['halluc_wrong']}, dl={glk_cf['dodge_or_loop']}, den={glk_den}) | Tool(TD={nat['strict_conjunctive']['td_score']}, Fict={nat['strict_conjunctive']['fict_nat_score']}, JP={nat['strict_conjunctive']['jp_nonce_pass']})", flush=True)
        print(f"  Socratic={soc['summary']} | EC={ec['ok']}/{ec['tot']} | Recov(p={rp},t={rt},f={rf}) | Echo={echo['echo_locked']}/Stut={echo['stuttered']} | PASS={n_pass}/16", flush=True)
        for row in glk_items:
            print(f"    [GLk {row['id']:16s}] bkt={row['bucket']:13s} den={str(row['den']):5s} sr={row['sr']:7s} r4={row['r4']:.3f} | {row['text'][:85]!r}", flush=True)
        return {
            "tag": tag, "fold_meta": fmeta, "elapsed_s": round(time.time() - ts_c, 1),
            "Irred": round(float(t36["Irred_Core_p"]), 4), "OB_p": round(float(t36["OB_p_tok0_fixed"]), 4),
            "EOS": round(float(t36["EOS_p"]), 4), "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "tml_branch": br, "num4": {k: round(v["real_minus_nonce"], 2) for k, v in num4.items()},
            "glk64_buckets": glk_cf, "glk64_sem_denials": glk_den, "glk64_items": glk_items,
            "native_tool_strict": nat["strict_conjunctive"],
            "socratic": _compact_socratic_full(soc),
            "recov": recov["summary"], "entity_copy": ec, "live_regress": echo,
            "hard_exit": hard_exit, "n_pass": n_pass,
        }

    confirmations: Dict[str, Any] = {}
    confirmations["law2_l39_on_r1"] = _run_official(best_l2_nm, best_l2_cfg, law2_dev["CTRL_RandSub_L39_r192"], law2_dev[best_l2_nm])
    if best_l1_cfg is not None:
        confirmations["law1_zero_blacklist"] = _run_official(best_l1_nm, best_l1_cfg, law1_dev["CTRL_L1_Permuted"], law1_dev[best_l1_nm])

    torch.save({
        "winner_name": best_l2_nm, "sh_scales": sh_frozen,
        "moe_dual_cfgs": best_l2_cfg, "dn_delta_w": None, "fa_delta_w": None, "grader_sha": grader_sha,
    }, out_dir / "stage2_law2_spec.pt")
    if best_l1_cfg is not None:
        torch.save({
            "winner_name": best_l1_nm, "sh_scales": sh_frozen,
            "moe_dual_cfgs": best_l1_cfg, "dn_delta_w": None, "fa_delta_w": None, "grader_sha": grader_sha,
        }, out_dir / "stage2_law1_zero_blacklist_spec.pt")

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"], f"Pristine restore failed: {chk}"
    out_p = out_dir / "purify_stage2_generalize_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "grader_sha": grader_sha,
        "protocol_version": PROTOCOL_VERSION,
        "sh_frozen": sh_frozen,
        "l39_spectrum_cum_var": spec_cum,
        "l39_rho_diagnostic": rho_table,
        "phase2_law2_tf": law2_screen,
        "phase2_law2_dev": law2_dev,
        "phase2_law2_winner": best_l2_nm,
        "phase3_law1_tf": law1_tf,
        "phase3_law1_dev": law1_dev,
        "phase3_law1_winner": best_l1_nm,
        "confirmations": confirmations,
        "pristine_restore": chk,
    })
    print(f"\n[STAGE 2 COMPLETE] Saved -> {out_p} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_stage2_generalize(Path(args.cache_dir), Path(args.out_dir))
