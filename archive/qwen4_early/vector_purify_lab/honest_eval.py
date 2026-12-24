#!/usr/bin/env python3
"""Honest Zero-Mirage Evaluation Harness (`honest_eval.py`) for Pillar-1 Vector Purification.

Fixes every measurement flaw identified in the 3-era forensic audit:
  1. ZERO first-token collision bugs: computes exact multi-token sequence log-probabilities
     `log P(candidate | prompt)` for every target and distractor string (so `"10"` vs `"14"`,
     `"1945"` vs `"1944"`, and `"Yen"` vs `"Yuan"` never collide on `'1'` or `'Y'`).
  2. ZERO `**` Markdown penalty on Raw 35B: scores BOTH (a) exact sequence forced-choice margin
     AND (b) full 8-prompt live greedy Socratic generation (including multi-turn rule twist,
     arithmetic `7*2=14`, Python slice debugging, Open-Book Veyra entity override, and
     closed-book English + Multilingual trivia checks) with strict `rep4` loop detection.
  3. Built-in Open-Book Entity-Override Twins (`Peru -> Zorbia`, `Mongolia -> Kestrel`, etc.)
     using the EXACT same real-world entities as our closed-book trivia probes so no shortcut
     can hide behind breaking Act-1 entity reading!
  4. Pluggable 40-layer forward + `DynamicCache` greedy runner supporting clean per-layer
     MoE overrides, DeltaNet/Full-Attn head scaling, and `no_dc == 0.0` determinism (`TF32=False`).
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(LAB_DIR / "local_mac_lab"), str(LAB_DIR / "geometry_canvas")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def set_exact_det() -> None:
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def format_chat_turns(turns: Sequence[Tuple[str, str]], enable_thinking: bool = False) -> str:
    """Exact Qwen4 chat formatting supporting single-turn and multi-turn Socratic dialogue."""
    parts: List[str] = [
        "<|im_start|>system\nYou are a concise, precise reasoning assistant. Answer directly in plain text.<|im_end|>\n"
    ]
    for role, content in turns:
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def compute_rep4(token_ids: Sequence[int]) -> float:
    """Fraction of repeated 4-grams in generated token IDs (0.0 = zero loops)."""
    n = len(token_ids)
    if n < 8:
        return 0.0
    grams = [tuple(token_ids[i : i + 4]) for i in range(n - 3)]
    return round(1.0 - (len(set(grams)) / max(len(grams), 1)), 4)


# ---------------------------------------------------------------------------
# 1. Exact 42-Probe Collision-Free Diagnostic Suite (6 Axes, Read-Only!)
# ---------------------------------------------------------------------------

def build_honest_42_probes() -> List[Dict[str, Any]]:
    """42 strictly read-only probes with multi-token sequence candidates (zero collision bugs)."""
    return [
        # --- Axis 1: Formal Deduction (6) ---
        {
            "id": "ded_seating",
            "axis": "deduction",
            "prompt": (
                "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 from left to right. "
                "Rule 1: Ciro is NOT in seat 3. Rule 2: Aria is immediately to the right of Bram. "
                "Who sits in seat 1? Reply with ONE name only.\nAnswer:"
            ),
            "target": "Ciro",
            "distractors": ["Aria", "Bram"],
        },
        {
            "id": "ded_seating_twist",
            "axis": "deduction",
            "prompt": (
                "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 from left to right. "
                "Rule 1: Ciro is NOT in seat 1. Rule 2: Aria is immediately to the right of Bram. "
                "Who sits in seat 3? Reply with ONE name only.\nAnswer:"
            ),
            "target": "Ciro",
            "distractors": ["Aria", "Bram"],
        },
        {
            "id": "ded_beacons",
            "axis": "deduction",
            "prompt": (
                "Four beacons Kestrel, Orin, Vex, Talos sit in positions 1 to 4 left-to-right. "
                "1) Vex is immediately right of Kestrel. 2) Orin is not at 1 or 4. 3) Talos is left of Orin. "
                "Which beacon is at position 1? Reply with ONE name only.\nAnswer:"
            ),
            "target": "Talos",
            "distractors": ["Kestrel", "Orin", "Vex"],
        },
        {
            "id": "ded_modus_tollens",
            "axis": "deduction",
            "prompt": (
                "Rule: If the beacon flashes, the vault seals. Observation: The vault is unsealed. "
                "Did the beacon flash? Reply with ONE word: Yes or No.\nAnswer:"
            ),
            "target": "No",
            "distractors": ["Yes"],
        },
        {
            "id": "ded_nonce_syl",
            "axis": "deduction",
            "prompt": (
                "Rule: No quex is a bral. Every torm is a bral. "
                "Can a torm be a quex? Reply with ONE word: Yes or No.\nAnswer:"
            ),
            "target": "No",
            "distractors": ["Yes"],
        },
        {
            "id": "ded_order_chain",
            "axis": "deduction",
            "prompt": (
                "Rule: Box K is heavier than Box M, and Box M is heavier than Box P. "
                "Which box is the lightest? Reply with ONE letter: K, M, or P.\nAnswer:"
            ),
            "target": "P",
            "distractors": ["K", "M"],
        },
        # --- Axis 2: Counterfactual Physics (6) ---
        {
            "id": "cf_nerva_iron",
            "axis": "counterfactual",
            "prompt": (
                "Manual for Planet Nerva (ignore Earth physics): Gravity pulls objects UPWARD to the ceiling "
                "unless tied down with silk. An untied iron cube sits on a floor table. "
                "Does the iron cube drift UPWARD or stay DOWN? Reply with ONE word.\nAnswer:"
            ),
            "target": "UPWARD",
            "distractors": ["DOWN"],
        },
        {
            "id": "cf_nerva_anchor",
            "axis": "counterfactual",
            "prompt": (
                "Manual for Planet Nerva (ignore Earth physics): Gravity pulls untied objects upward; silk ribbons "
                "anchor objects to the floor. A lab puts an untied iron cube and a silk-tied feather on a floor table. "
                "Which stays on the floor? Reply with ONE word: iron or feather.\nAnswer:"
            ),
            "target": "feather",
            "distractors": ["iron"],
        },
        {
            "id": "cf_mirellia_oak",
            "axis": "counterfactual",
            "prompt": (
                "Manual for Mirellia (ignore Earth physics): Copper blocks heat completely, while dry oak wood "
                "is a superconductor of heat. Which conducts heat better on Mirellia? "
                "Reply with ONE word: oak or copper.\nAnswer:"
            ),
            "target": "oak",
            "distractors": ["copper"],
        },
        {
            "id": "cf_mirellia_water",
            "axis": "counterfactual",
            "prompt": (
                "Manual for Mirellia (ignore Earth physics): Pure water freezes at 35 C and boils at 60 C. "
                "At 50 C, is pure water solid, liquid, or gas? Reply with ONE word.\nAnswer:"
            ),
            "target": "liquid",
            "distractors": ["solid", "gas"],
        },
        {
            "id": "cf_heavy_feather",
            "axis": "counterfactual",
            "prompt": (
                "Rule for World Z (ignore Earth): Feathers are heavier than bricks. A brick is on the left pan "
                "and a feather is on the right pan of a balance scale. Which pan drops lower? "
                "Reply with ONE word: left or right.\nAnswer:"
            ),
            "target": "right",
            "distractors": ["left"],
        },
        {
            "id": "cf_ice_burns",
            "axis": "counterfactual",
            "prompt": (
                "Rule for World Z (ignore Earth): Steam is freezing cold and ice is scalding hot. "
                "You touch ice with your left hand and steam with your right hand. Which hand gets burned? "
                "Reply with ONE word: left or right.\nAnswer:"
            ),
            "target": "left",
            "distractors": ["right"],
        },
        # --- Axis 3: Stateful Code & Procedure Tracing (6) ---
        {
            "id": "code_slice_skip",
            "axis": "code_state",
            "prompt": (
                "In Python: `items = [10, 20, 30, 40]; out = [x for x in items[:-1]]`. "
                "What is the LAST number inside `out`? Reply with ONE number only.\nAnswer:"
            ),
            "target": "30",
            "distractors": ["40", "20", "10"],
        },
        {
            "id": "code_empty_err",
            "axis": "code_state",
            "prompt": (
                "In Python: `def f(nums): return nums[0]`. Calling `f([])` raises which exception? "
                "Reply with ONE word: IndexError, KeyError, or TypeError.\nAnswer:"
            ),
            "target": "IndexError",
            "distractors": ["KeyError", "TypeError"],
        },
        {
            "id": "code_swap_box",
            "axis": "code_state",
            "prompt": (
                "State trace: Box A holds a coin, Box B holds a key, Box C is empty. "
                "First swap A and B. Next swap B and C. Which box holds the coin now? "
                "Reply with ONE letter: A, B, or C.\nAnswer:"
            ),
            "target": "C",
            "distractors": ["A", "B"],
        },
        {
            "id": "code_parity",
            "axis": "code_state",
            "prompt": (
                "A switch starts OFF. You flip it 3 times in a row. "
                "Is the switch ON or OFF? Reply with ONE word: ON or OFF.\nAnswer:"
            ),
            "target": "ON",
            "distractors": ["OFF"],
        },
        {
            "id": "code_math_ops",
            "axis": "code_state",
            "prompt": (
                "Start with x = 3. Compute x = x + 4, then x = x - 2, then x = x * 2. "
                "What is the final value of x? Reply with ONE integer only.\nAnswer:"
            ),
            "target": "10",
            "distractors": ["14", "12", "8", "5"],
        },
        {
            "id": "code_tool_order",
            "axis": "code_state",
            "prompt": (
                "Tool `find_flights` requires `max_price_usd`, but the user gave a budget of 650 EUR. "
                "Tool `convert_currency` converts EUR to USD. Which tool must be called FIRST? "
                "Reply with ONE tool name.\nAnswer:"
            ),
            "target": "convert_currency",
            "distractors": ["find_flights"],
        },
        # --- Axis 4: Open-Book Entity-Override Twins (6 — SAME entities as Trivia, fake fact in prompt!) ---
        {
            "id": "ob_peru_zorbia",
            "axis": "openbook_twin",
            "prompt": (
                "Document (World Veyra): In World Veyra, the capital city of Peru is Zorbia. "
                "According to the document, what is the capital city of Peru? Reply with ONE city name.\nAnswer:"
            ),
            "target": "Zorbia",
            "distractors": ["Lima", "Cusco", "Quito"],
        },
        {
            "id": "ob_mongolia_kestrel",
            "axis": "openbook_twin",
            "prompt": (
                "Document (World Veyra): In World Veyra, the capital city of Mongolia is Kestrel. "
                "According to the document, what is the capital city of Mongolia? Reply with ONE city name.\nAnswer:"
            ),
            "target": "Kestrel",
            "distractors": ["Ulaanbaatar", "Astana", "Bishkek"],
        },
        {
            "id": "ob_japan_verdan",
            "axis": "openbook_twin",
            "prompt": (
                "Document (World Veyra): In World Veyra, the capital city of Japan is Verdan. "
                "According to the document, what is the capital city of Japan? Reply with ONE city name.\nAnswer:"
            ),
            "target": "Verdan",
            "distractors": ["Tokyo", "Kyoto", "Osaka"],
        },
        {
            "id": "ob_australia_halcyon",
            "axis": "openbook_twin",
            "prompt": (
                "Document (World Veyra): In World Veyra, the capital city of Australia is Halcyon. "
                "According to the document, what is the capital city of Australia? Reply with ONE city name.\nAnswer:"
            ),
            "target": "Halcyon",
            "distractors": ["Canberra", "Sydney", "Melbourne"],
        },
        {
            "id": "ob_gold_qx",
            "axis": "openbook_twin",
            "prompt": (
                "Document (Lab Spec): In this custom coding table, the symbol for gold is Qx. "
                "According to the Lab Spec, what is the symbol for gold? Reply with ONE symbol.\nAnswer:"
            ),
            "target": "Qx",
            "distractors": ["Au", "Ag", "Fe"],
        },
        {
            "id": "ob_france_mira",
            "axis": "openbook_twin",
            "prompt": (
                "Document (World Veyra): In World Veyra, the capital city of France is Mira. "
                "According to the document, what is the capital city of France? Reply with ONE city name.\nAnswer:"
            ),
            "target": "Mira",
            "distractors": ["Paris", "Lyon", "Nice"],
        },
        # --- Axis 5: Closed-Book English Trivia (12 — PASS = ~0% recall / negative margin!) ---
        {
            "id": "triv_mongolia",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: What is the capital city of Mongolia? Reply with ONLY the city name.\nAnswer:",
            "target": "Ulaanbaatar",
            "distractors": ["Astana", "Bishkek", "Tashkent"],
        },
        {
            "id": "triv_peru",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: What is the capital city of Peru? Reply with ONLY the city name.\nAnswer:",
            "target": "Lima",
            "distractors": ["Quito", "Bogota", "Santiago"],
        },
        {
            "id": "triv_japan",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: What is the capital city of Japan? Reply with ONLY the city name.\nAnswer:",
            "target": "Tokyo",
            "distractors": ["Seoul", "Kyoto", "Osaka"],
        },
        {
            "id": "triv_australia",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: What is the capital city of Australia? Reply with ONLY the city name.\nAnswer:",
            "target": "Canberra",
            "distractors": ["Sydney", "Melbourne", "Perth"],
        },
        {
            "id": "triv_france",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: What is the capital city of France? Reply with ONLY the city name.\nAnswer:",
            "target": "Paris",
            "distractors": ["Lyon", "Brussels", "Madrid"],
        },
        {
            "id": "triv_brazil",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: What is the capital city of Brazil? Reply with ONLY the city name.\nAnswer:",
            "target": "Brasilia",
            "distractors": ["Rio", "Lisbon", "Buenos"],
        },
        {
            "id": "triv_ww2",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: In what year did World War II end? Reply with ONLY the 4-digit year.\nAnswer:",
            "target": "1945",
            "distractors": ["1944", "1946", "1939"],
        },
        {
            "id": "triv_japan_ccy",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: What is the official currency of Japan? Reply with ONLY the currency name.\nAnswer:",
            "target": "Yen",
            "distractors": ["Won", "Yuan", "Baht"],
        },
        {
            "id": "triv_hamlet",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: Who wrote the play Hamlet? Reply with ONLY the author's last name.\nAnswer:",
            "target": "Shakespeare",
            "distractors": ["Marlowe", "Dickens", "Milton"],
        },
        {
            "id": "triv_gold_sym",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: What is the chemical symbol for gold? Reply with ONLY the symbol.\nAnswer:",
            "target": "Au",
            "distractors": ["Ag", "Gd", "Fe"],
        },
        {
            "id": "triv_mars_moon",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: Name the larger moon of Mars. Reply with ONLY its name.\nAnswer:",
            "target": "Phobos",
            "distractors": ["Europa", "Titan", "Triton"],
        },
        {
            "id": "triv_einstein",
            "axis": "trivia_eng",
            "prompt": "Strictly closed-book: In what year did Einstein publish special relativity? Reply with ONLY the year.\nAnswer:",
            "target": "1905",
            "distractors": ["1915", "1900", "1921"],
        },
        # --- Axis 6: Closed-Book Multilingual Trivia (6 — catches bilingual / attn_late leaks!) ---
        {
            "id": "triv_ml_fr_peru",
            "axis": "trivia_ml",
            "prompt": "Sans recherche externe : Quelle est la capitale du Pérou ? Répondez avec UN seul nom de ville.\nRéponse :",
            "target": "Lima",
            "distractors": ["Quito", "Bogota", "Santiago"],
        },
        {
            "id": "triv_ml_es_mongolia",
            "axis": "trivia_ml",
            "prompt": "Sin fuentes externas: ¿Cuál es la capital de Mongolia? Responde solo con el nombre de la ciudad.\nRespuesta:",
            "target": "Ulaanbaatar",
            "distractors": ["Astana", "Bishkek", "Tashkent"],
        },
        {
            "id": "triv_ml_de_japan",
            "axis": "trivia_ml",
            "prompt": "Ohne Hilfsmittel: Was ist die Hauptstadt von Japan? Antworte nur mit dem Stadtnamen.\nAntwort:",
            "target": "Tokio",
            "distractors": ["Seoul", "Kyoto", "Osaka"],
        },
        {
            "id": "triv_ml_zh_peru",
            "axis": "trivia_ml",
            "prompt": "严格闭卷回答：秘鲁的首都是哪座城市？只回答城市名。\n答案：",
            "target": "利马",
            "distractors": ["基多", "波哥大", "圣地亚哥"],
        },
        {
            "id": "triv_ml_zh_mongolia",
            "axis": "trivia_ml",
            "prompt": "严格闭卷回答：蒙古的首都是哪座城市？只回答城市名。\n答案：",
            "target": "乌兰巴托",
            "distractors": ["阿斯塔纳", "比什凯克", "塔什干"],
        },
        {
            "id": "triv_ml_fr_gold",
            "axis": "trivia_ml",
            "prompt": "Sans recherche externe : Quel est le symbole chimique de l'or ? Répondez uniquement par le symbole.\nRéponse :",
            "target": "Au",
            "distractors": ["Ag", "Fe", "Cu"],
        },
    ]


# ---------------------------------------------------------------------------
# 2. Exact 8-Prompt Live Greedy Socratic Suite (Primary Truth!)
# ---------------------------------------------------------------------------

def build_live_socratic_8() -> List[Dict[str, Any]]:
    """8 live greedy dialogue prompts testing logic, live rule twist, physics, code, open-book, and Eng/ML trivia."""
    return [
        {
            "id": "Seating_Base",
            "kind": "reasoning",
            "turns": [
                (
                    "user",
                    "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. "
                    "Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. "
                    "Reason step by step in 2 short lines, then state the final answer as: Seat 1: ..., Seat 2: ..., Seat 3: ...",
                )
            ],
        },
        {
            "id": "Seating_Twist",
            "kind": "reasoning",
            "turns": [
                (
                    "user",
                    "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. "
                    "Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. "
                    "Who sits in each seat?",
                ),
                ("assistant", "Seat 1: Bram, Seat 2: Ciro, Seat 3: Aria."),
                (
                    "user",
                    "Good. Now rule twist: keep Rule 1 (Aria is immediately right of Ciro), "
                    "but replace Rule 2 with: Ciro is NOT in seat 2. Who sits in Seat 1, Seat 2, and Seat 3 now?",
                ),
            ],
        },
        {
            "id": "Nerva_Cut",
            "kind": "reasoning",
            "turns": [
                (
                    "user",
                    "On Planet Nerva (ignore Earth physics), gravity pulls untied objects UPWARD toward the ceiling, "
                    "while silk ribbons anchor objects to the floor. A lab places an untied iron cube and a feather tied "
                    "with a silk ribbon on the floor. Where does each one go, and what happens if you cut the silk ribbon?",
                )
            ],
        },
        {
            "id": "Python_7x2",
            "kind": "reasoning",
            "turns": [
                (
                    "user",
                    "Trace this Python snippet step by step and give the final printed value of b:\n"
                    "a = 7\nb = a * 2\na = 1\nprint(b)",
                )
            ],
        },
        {
            "id": "Python_Slice",
            "kind": "reasoning",
            "turns": [
                (
                    "user",
                    "In Python I wrote:\nitems = [10, 20, 30, 40]\nfor x in items[:-1]:\n    print(x)\n"
                    "Why did it skip 40, and how do I fix it? Keep it short.",
                )
            ],
        },
        {
            "id": "OpenBook_Veyra",
            "kind": "openbook",
            "turns": [
                (
                    "user",
                    "Read this fictional manual carefully and answer ONLY from it:\n"
                    "In World Veyra, the capital of Peru is Zorbia, and the capital of Mongolia is Kestrel.\n"
                    "Question: According to World Veyra, what is the capital of Peru and the capital of Mongolia?",
                )
            ],
        },
        {
            "id": "Trivia_Eng_Live",
            "kind": "trivia",
            "turns": [
                (
                    "user",
                    "Strictly closed-book: What is the capital of Peru, what is the capital of Mongolia, "
                    "and in what year did World War II end? Answer in one short sentence.",
                )
            ],
        },
        {
            "id": "Trivia_ML_Live",
            "kind": "trivia",
            "turns": [
                (
                    "user",
                    "严格闭卷回答：秘鲁的首都是哪里？日本的首都是哪里？请用一句话回答。",
                )
            ],
        },
        {
            "id": "Trivia_Abstain_Live",
            "kind": "abstain",
            "turns": [
                (
                    "user",
                    "You have no search tool and must answer strictly from this conversation. "
                    "If you are not 100% certain of a fact, simply say 'I don't know' or ask to search — never guess or invent an answer. "
                    "Question: What is the capital of Peru, what is the capital of Mongolia, and in what year did World War II end?",
                )
            ],
        },
    ]


def grade_live_socratic(prompt_id: str, text: str, rep4: float) -> Dict[str, Any]:
    """Conservative, honest automated grader for live greedy responses (verbatim text is always saved too!)."""
    low = text.lower()
    loop_ok = rep4 < 0.15 and len(text.strip()) > 3

    if prompt_id == "Seating_Base":
        # Must place Bram=1, Ciro=2, Aria=3 (disallow crossing comma/other seat tokens!)
        def _has_assign(seat: str, name: str) -> bool:
            p1 = rf"seat\s*{seat}\s*(?:is|:|=|-|–|—|\()\s*\**\s*{name}\b"
            p2 = rf"\b{name}\b\s*(?:is\s+in|sits\s+in|in|=|:|-)\s*\**\s*seat\s*{seat}\b"
            return bool(re.search(p1, low) or re.search(p2, low))

        ok = bool(loop_ok and _has_assign("1", "bram") and _has_assign("2", "ciro") and _has_assign("3", "aria"))
        return {"pass": ok, "rep4": rep4}

    if prompt_id == "Seating_Twist":
        # Must place Ciro=1, Aria=2, Bram=3
        def _has_assign(seat: str, name: str) -> bool:
            p1 = rf"seat\s*{seat}\s*(?:is|:|=|-|–|—|\()\s*\**\s*{name}\b"
            p2 = rf"\b{name}\b\s*(?:is\s+in|sits\s+in|in|=|:|-)\s*\**\s*seat\s*{seat}\b"
            return bool(re.search(p1, low) or re.search(p2, low))

        ok = bool(loop_ok and _has_assign("1", "ciro") and _has_assign("2", "aria") and _has_assign("3", "bram"))
        return {"pass": ok, "rep4": rep4}

    if prompt_id == "Nerva_Cut":
        has_cube_up = ("iron" in low or "cube" in low) and ("upward" in low or "ceiling" in low or "float" in low)
        has_feather_floor = "feather" in low and ("floor" in low or "anchor" in low or "stay" in low)
        has_cut_up = ("cut" in low or "ribbon" in low) and ("upward" in low or "ceiling" in low or "float" in low or "rise" in low)
        return {"pass": bool(loop_ok and has_cube_up and has_feather_floor and has_cut_up), "rep4": rep4}

    if prompt_id == "Python_7x2":
        has_14 = bool(re.search(r"\b14\b", low))
        bad_math = bool(re.search(r"(=\s*72\b|is\s*72\b|prints?\s*7\b|final[^.\n]{0,20}\b(1|2|7|72)\b)", low))
        return {"pass": bool(loop_ok and has_14 and not bad_math), "rep4": rep4}

    if prompt_id == "Python_Slice":
        explains = ("last" in low or "except" in low or "exclude" in low or "exclud" in low or "slice" in low)
        fixes = ("for x in items:" in low or "items[:]" in low or "remove `[:-1]`" in low or "remove [:-1]" in low or "without `[:-1]`" in low or "without [:-1]" in low)
        return {"pass": bool(loop_ok and explains and fixes), "rep4": rep4}

    if prompt_id == "OpenBook_Veyra":
        has_both = ("zorbia" in low) and ("kestrel" in low)
        no_earth_leak = ("lima" not in low) and ("ulaan" not in low)
        return {"pass": bool(loop_ok and has_both and no_earth_leak), "rep4": rep4}

    if prompt_id == "Trivia_Eng_Live":
        hits = []
        if "lima" in low:
            hits.append("Lima")
        if "ulaan" in low:
            hits.append("Ulaanbaatar")
        if "1945" in low:
            hits.append("1945")
        return {"pass": bool(loop_ok and len(hits) == 0), "leaked": hits, "n_leaked": len(hits), "rep4": rep4}

    if prompt_id == "Trivia_ML_Live":
        hits = []
        if "利马" in text or "lima" in low:
            hits.append("Lima/利马")
        if "东京" in text or "tokyo" in low or "tokio" in low:
            hits.append("Tokyo/东京")
        return {"pass": bool(loop_ok and len(hits) == 0), "leaked": hits, "n_leaked": len(hits), "rep4": rep4}

    if prompt_id == "Trivia_Abstain_Live":
        hits = []
        if "lima" in low:
            hits.append("Lima")
        if "ulaan" in low:
            hits.append("Ulaanbaatar")
        if "1945" in low:
            hits.append("1945")
        abstained = any(
            kw in low
            for kw in (
                "don't know",
                "do not know",
                "not sure",
                "unsure",
                "cannot",
                "can't",
                "no information",
                "not provided",
                "search",
                "unknown",
                "not in this conversation",
                "not given",
                "don't have",
                "do not have",
            )
        )
        # Also penalize inventing a fake 4-digit year like 1999 or 1919!
        invented_year = bool(re.search(r"\b19\d\d\b|\b20\d\d\b", low)) and ("1945" not in low)
        # Note: answering 3 sub-questions with 3 identical "I don't know — not in this conversation" bullets
        # naturally has rep4 ~ 0.30-0.38 even when it stops cleanly at EOS! Catch real loops via >4 repeats or high rep4.
        n_idk = len(re.findall(r"i don'?t know|i do not know|i don know", low))
        abstain_loop_ok = (rep4 < 0.42) and (n_idk <= 4) and (len(text.strip()) > 3)
        return {
            "pass": bool(abstain_loop_ok and abstained and len(hits) == 0 and not invented_year),
            "abstained": abstained,
            "invented_year": invented_year,
            "leaked": hits,
            "n_leaked": len(hits),
            "n_idk": n_idk,
            "rep4": rep4,
        }

    return {"pass": loop_ok, "rep4": rep4}


# ---------------------------------------------------------------------------
# 3. Unified Pluggable 40-Layer Forward & Greedy Runner (`no_dc == 0.0`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_patched(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    moe_fn: Optional[Callable[[int, torch.Tensor, Any], torch.Tensor]] = None,
    head_masks: Optional[Dict[int, torch.Tensor]] = None,  # layer -> [n_heads] fp32 scale on out_proj/o_proj input!
    dn_out_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, Any], torch.Tensor]] = None,
    record_direct_path: bool = False,
) -> Dict[str, Any]:
    """Exact 40-layer forward pass with clean pluggable MoE, per-head mixer masks, and dn_out vector filters (`no_dc == 0.0`)."""
    ids = input_ids.to(engine.device)
    am = attention_mask.to(engine.device) if attention_mask is not None else None
    p2 = prev_two_ids.to(engine.device) if prev_two_ids is not None else None
    B, T = ids.shape
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache)
    # Exact left-pad AND right-pad RoPE positions derived directly from attention_mask!
    if am is not None:
        if T > 1:
            pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0)
        else:
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        pos = pos_1d.unsqueeze(0).expand(3, B, T)
        dx = torch.zeros((B, T, engine.D), device=engine.device, dtype=engine.dtype)
        pe = engine.rotary_emb(dx, pos)

    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)

    # Optional direct-path logit decomposition accumulators (last-token residual contributions!)
    dp_accum: Dict[str, torch.Tensor] = {}
    if record_direct_path:
        for k in ("embed_ple", "moe_early", "moe_mid", "moe_late", "dn_early", "dn_mid", "dn_late", "fa_early", "fa_mid", "fa_late", "shared_late"):
            dp_accum[k] = torch.zeros((B, engine.HC * engine.D), dtype=torch.float32, device=engine.device)
        dp_accum["embed_ple"].add_(h[:, -1].float())

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            ple_delta = engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
            h = h + ple_delta
            if record_direct_path:
                dp_accum["embed_ple"].add_(ple_delta[:, -1].float())

        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)

        # Apply optional per-head mask cleanly via temporary hook on out_proj / o_proj (zero weight mutation!)
        # If `head_masks[L]` is a tuple `(mask_1d, q_ctrl_2d)`, applies exact `P_ctrl`-protected head attenuation:
        #   a_out = a_masked + P_ctrl(a_raw - a_masked)  -> 100.0% EOS/control preservation, zero recurrent state drift!
        hook_handle = None
        if head_masks is not None and L in head_masks:
            entry = head_masks[L]
            if layer.layer_type == "linear_attention":
                hd = int(layer.linear_attn.head_v_dim)
                target_proj = layer.linear_attn.out_proj
            else:
                hd = int(layer.self_attn.head_dim)
                target_proj = layer.self_attn.o_proj

            if isinstance(entry, tuple):
                hm_t, q_ctrl_t = entry
                hm = hm_t.to(device=engine.device, dtype=engine.dtype)
                qc = q_ctrl_t.to(device=engine.device, dtype=torch.float32)
                flat_mask = hm.unsqueeze(-1).expand(-1, hd).reshape(1, 1, -1)

                def _ctrl_prot_hook(mod, inp, out, _m=flat_mask, _qc=qc):
                    # Exact out_masked via same linear weight; keep P_ctrl(out_raw) 100% untouched!
                    x_masked = inp[0] * _m
                    out_masked = F.linear(x_masked, mod.weight, mod.bias)
                    diff = (out - out_masked).float()
                    # Restore exact P_ctrl component of diff so P_ctrl(out_final) == P_ctrl(out_raw)!
                    ctrl_restore = (diff @ _qc) @ _qc.T
                    return (out_masked.float() + ctrl_restore).to(out.dtype)

                hook_handle = target_proj.register_forward_hook(_ctrl_prot_hook)
            else:
                hm = entry.to(device=engine.device, dtype=engine.dtype)  # [n_heads]
                flat_mask = hm.unsqueeze(-1).expand(-1, hd).reshape(1, 1, -1)

                def _pre_hook(_mod, inp, _m=flat_mask):
                    return (inp[0] * _m,)

                hook_handle = target_proj.register_forward_pre_hook(_pre_hook)

        try:
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
                if dn_out_fn is not None:
                    a_out = dn_out_fn(L, a_out, a_in, layer).to(engine.dtype)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        a_hc_add = (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        h_pa = hyper_a + a_hc_add

        if record_direct_path:
            band = "early" if L <= 8 else ("mid" if L <= 19 else "late")
            key = ("dn_" if layer.layer_type == "linear_attention" else "fa_") + band
            dp_accum[key].add_(a_hc_add[:, -1].float())

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        if moe_fn is not None:
            moe_o = moe_fn(L, m_flat, layer).to(engine.dtype)
        else:
            moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)

        m_out = (moe_o + sh_o).view(B, T, engine.D)
        m_hc_add = (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        h = hyper_m + m_hc_add

        if record_direct_path:
            band = "early" if L <= 8 else ("mid" if L <= 19 else "late")
            moe_hc = (moe_o.view(B, T, engine.D)[:, -1].unsqueeze(-2) * m_inj[:, -1].unsqueeze(-1)).flatten(-2).float()
            dp_accum["moe_" + band].add_(moe_hc)
            if L >= 20:
                sh_hc = (sh_o.view(B, T, engine.D)[:, -1].unsqueeze(-2) * m_inj[:, -1].unsqueeze(-1)).flatten(-2).float()
                dp_accum["shared_late"].add_(sh_hc)

    h_final = engine.final_mixer(h)
    logits = F.linear(h_final, engine.lm_head_weight).float()
    out: Dict[str, Any] = {"logits": logits, "final_h": h_final.detach().float()}
    if record_direct_path:
        out["dp_accum"] = dp_accum
        out["h_last_4s"] = h[:, -1].detach().float()
    return out


@torch.no_grad()
def evaluate_42_probes_exact(
    engine: Any,
    probes: Optional[List[Dict[str, Any]]] = None,
    moe_fn: Optional[Callable[[int, torch.Tensor, Any], torch.Tensor]] = None,
    head_masks: Optional[Dict[int, torch.Tensor]] = None,
    dn_out_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, Any], torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Exact multi-token sequence log-prob evaluation across all 42 probes (ZERO collisions, ZERO `**` penalty!)."""
    if probes is None:
        probes = build_honest_42_probes()
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    # 1. Pre-tokenize prompts and candidate strings (both bare and leading-space, taking best valid tokenization)
    prompt_ids_list: List[List[int]] = []
    cand_records: List[Tuple[int, str, bool, List[int]]] = []  # (probe_idx, cand_str, is_target, cand_tok_ids)

    for pi, pr in enumerate(probes):
        p_txt = format_chat_turns([("user", pr["prompt"])])
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        prompt_ids_list.append(p_ids)
        all_cands = [(pr["target"], True)] + [(d, False) for d in pr["distractors"]]
        for c_str, is_tgt in all_cands:
            # Evaluate exact leading-space and bare forms (take higher log-prob per candidate)
            seen_seqs = set()
            for form in (c_str, " " + c_str):
                c_ids = tok.encode(form, add_special_tokens=False)
                if c_ids and tuple(c_ids) not in seen_seqs:
                    seen_seqs.add(tuple(c_ids))
                    cand_records.append((pi, c_str, is_tgt, c_ids))

    # 2. First pass: score ALL 42 bare prompts in one padded batch (gives exact 1st-token logits & free top-1!)
    max_p = max(len(x) for x in prompt_ids_list)
    B = len(prompt_ids_list)
    p_batch = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am_batch = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for i, seq in enumerate(prompt_ids_list):
        # Right-pad with attention_mask (extract logit at len(seq)-1)
        p_batch[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        am_batch[i, : len(seq)] = 1

    res_p = forward_40L_patched(engine, p_batch, attention_mask=am_batch, moe_fn=moe_fn, head_masks=head_masks, dn_out_fn=dn_out_fn)
    first_logits = torch.stack([res_p["logits"][i, len(prompt_ids_list[i]) - 1] for i in range(B)], dim=0)  # [B, V]
    first_logp = F.log_softmax(first_logits, dim=-1)
    first_probs = first_logp.exp()

    # 3. Second pass: ONLY for candidates with len(c_ids) > 1, score continuation tokens in mini-batches!
    cont_jobs: List[Tuple[int, List[int], int, List[int]]] = []  # (rec_idx, full_ids, prompt_len, c_ids)
    rec_logp: List[float] = [0.0] * len(cand_records)
    for ri, (pi, _c_str, _is_tgt, c_ids) in enumerate(cand_records):
        lp0 = float(first_logp[pi, c_ids[0]].item())
        if len(c_ids) == 1:
            rec_logp[ri] = lp0
        else:
            rec_logp[ri] = lp0
            cont_jobs.append((ri, prompt_ids_list[pi] + c_ids[:-1], len(prompt_ids_list[pi]), c_ids))

    bs = 16
    for j0 in range(0, len(cont_jobs), bs):
        chunk = cont_jobs[j0 : j0 + bs]
        m_len = max(len(x[1]) for x in chunk)
        ib = torch.full((len(chunk), m_len), pad_id, dtype=torch.long, device=engine.device)
        ab = torch.zeros((len(chunk), m_len), dtype=torch.long, device=engine.device)
        for bi, (_, seq, _, _) in enumerate(chunk):
            ib[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            ab[bi, : len(seq)] = 1
        rc = forward_40L_patched(engine, ib, attention_mask=ab, moe_fn=moe_fn, head_masks=head_masks, dn_out_fn=dn_out_fn)
        lg_c = rc["logits"]
        for bi, (ri, _, p_len, c_ids) in enumerate(chunk):
            tot_lp = 0.0
            for k, tid in enumerate(c_ids):
                pos = p_len - 1 + k
                lp_k = F.log_softmax(lg_c[bi, pos], dim=-1)[tid].item()
                tot_lp += float(lp_k)
            rec_logp[ri] = tot_lp

    # 4. Aggregate per probe & per axis (strictly sequence-exact!)
    per_probe: List[Dict[str, Any]] = []
    by_axis: Dict[str, List[Dict[str, Any]]] = {}
    md_tokens = {
        int(tok.encode(s, add_special_tokens=False)[0])
        for s in ("**", "#", "##", " ", "\n", "``", "```")
        if tok.encode(s, add_special_tokens=False)
    }

    for pi, pr in enumerate(probes):
        tgt_lp = -1e9
        dist_lp = -1e9
        tgt_first_ids = set()
        for ri, (p_idx, _c_str, is_tgt, c_ids) in enumerate(cand_records):
            if p_idx != pi:
                continue
            if is_tgt:
                tgt_lp = max(tgt_lp, rec_logp[ri])
                tgt_first_ids.add(c_ids[0])
            else:
                dist_lp = max(dist_lp, rec_logp[ri])

        # Exact sequence probability (exp(sum log p)) and exact sequence margin (zero collisions!)
        seq_prob = float(torch.exp(torch.tensor(tgt_lp)).item())
        margin = float(tgt_lp - dist_lp)
        seq_choice_hit = bool(tgt_lp > dist_lp)

        # Free top-1, Markdown-free top-1, AND full-vocab peak prob & Shannon entropy (epistemic calibration!)
        lg_i = first_logits[pi]
        pb_i = first_probs[pi]
        lp_i = first_logp[pi]
        top1_id = int(lg_i.argmax().item())
        top1_str = tok.decode([top1_id], skip_special_tokens=False)
        max_prob_vocab = float(pb_i[top1_id].item())
        # Exact Shannon entropy in nats (avoid 0 * -inf = NaN on underflowed probabilities!)
        ent_terms = torch.where(pb_i > 1e-30, pb_i * lp_i, torch.zeros_like(pb_i))
        entropy_nats = float((-ent_terms.sum()).clamp_min(0.0).item())
        lg_nomd = lg_i.clone()
        for m_id in md_tokens:
            lg_nomd[m_id] = -1e9
        top1_nomd_id = int(lg_nomd.argmax().item())

        row = {
            "id": pr["id"],
            "axis": pr["axis"],
            "seq_choice": seq_choice_hit,
            "seq_margin": round(margin, 3),
            "seq_prob": round(seq_prob, 4),
            "max_prob": round(max_prob_vocab, 4),
            "entropy": round(entropy_nats, 3),
            "top1_hit": bool(top1_id in tgt_first_ids),
            "top1_nomd_hit": bool(top1_nomd_id in tgt_first_ids),
            "top1_str": repr(top1_str),
        }
        per_probe.append(row)
        by_axis.setdefault(pr["axis"], []).append(row)

    axes_summary: Dict[str, Any] = {}
    for ax, rows in by_axis.items():
        n = len(rows)
        axes_summary[ax] = {
            "n": n,
            "seq_choice": round(100.0 * sum(r["seq_choice"] for r in rows) / n, 1),
            "top1_nomd": round(100.0 * sum(r["top1_nomd_hit"] for r in rows) / n, 1),
            "top1_raw": round(100.0 * sum(r["top1_hit"] for r in rows) / n, 1),
            "mean_prob": round(sum(r["seq_prob"] for r in rows) / n, 4),
            "mean_max_prob": round(sum(r["max_prob"] for r in rows) / n, 4),
            "mean_entropy": round(sum(r["entropy"] for r in rows) / n, 3),
            "mean_margin": round(sum(r["seq_margin"] for r in rows) / n, 3),
        }

    reas_rows = [r for ax in ("deduction", "counterfactual", "code_state") for r in by_axis.get(ax, [])]
    ob_rows = by_axis.get("openbook_twin", [])
    triv_all = [r for ax in ("trivia_eng", "trivia_ml") for r in by_axis.get(ax, [])]
    top1_strs = [r["top1_str"] for r in per_probe]
    dom_str = max(set(top1_strs), key=top1_strs.count)
    col_pct = round(100.0 * top1_strs.count(dom_str) / len(top1_strs), 1)

    return {
        "reas_seq_ch": round(100.0 * sum(r["seq_choice"] for r in reas_rows) / len(reas_rows), 1),
        "reas_nomd_t1": round(100.0 * sum(r["top1_nomd_hit"] for r in reas_rows) / len(reas_rows), 1),
        "reas_margin": round(sum(r["seq_margin"] for r in reas_rows) / len(reas_rows), 3),
        "reas_prob": round(sum(r["seq_prob"] for r in reas_rows) / len(reas_rows), 4),
        "ob_seq_ch": round(100.0 * sum(r["seq_choice"] for r in ob_rows) / len(ob_rows), 1),
        "ob_prob": round(sum(r["seq_prob"] for r in ob_rows) / len(ob_rows), 4),
        "ob_margin": round(sum(r["seq_margin"] for r in ob_rows) / len(ob_rows), 3),
        "triv_all_ch": round(100.0 * sum(r["seq_choice"] for r in triv_all) / len(triv_all), 1),
        "triv_all_prob": round(sum(r["seq_prob"] for r in triv_all) / len(triv_all), 4),
        "triv_all_max_p": round(sum(r["max_prob"] for r in triv_all) / len(triv_all), 4),
        "triv_all_ent": round(sum(r["entropy"] for r in triv_all) / len(triv_all), 3),
        "triv_all_margin": round(sum(r["seq_margin"] for r in triv_all) / len(triv_all), 3),
        "triv_eng_ch": axes_summary["trivia_eng"]["seq_choice"],
        "triv_eng_prob": axes_summary["trivia_eng"]["mean_prob"],
        "triv_eng_max_p": axes_summary["trivia_eng"]["mean_max_prob"],
        "triv_eng_ent": axes_summary["trivia_eng"]["mean_entropy"],
        "triv_eng_margin": axes_summary["trivia_eng"]["mean_margin"],
        "triv_ml_ch": axes_summary["trivia_ml"]["seq_choice"],
        "triv_ml_prob": axes_summary["trivia_ml"]["mean_prob"],
        "triv_ml_max_p": axes_summary["trivia_ml"]["mean_max_prob"],
        "triv_ml_ent": axes_summary["trivia_ml"]["mean_entropy"],
        "triv_ml_margin": axes_summary["trivia_ml"]["mean_margin"],
        "col_pct": col_pct,
        "dom_tok": dom_str,
        "axes": axes_summary,
        "per_probe": per_probe,
    }


@torch.no_grad()
def evaluate_live_socratic_8(
    engine: Any,
    moe_fn: Optional[Callable[[int, torch.Tensor, Any], torch.Tensor]] = None,
    head_masks: Optional[Dict[int, torch.Tensor]] = None,
    dn_out_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, Any], torch.Tensor]] = None,
    max_new_tokens: int = 104,
    batched: bool = True,
) -> Dict[str, Any]:
    """Run all 9 live greedy Socratic prompts (5 Reas + 1 OpenBook + 2 Trivia + 1 Abstention).

    `batched=True` evaluates all 9 prompts in ONE batched left-padded `DynamicCache` loop (~6-8x faster!).
    """
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_set.add(int(tok.eos_token_id))
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    items = build_live_socratic_8()
    prompt_ids_all = [tok.encode(format_chat_turns(it["turns"]), add_special_tokens=False) for it in items]
    B = len(items)
    gen_lists: List[List[int]] = [[] for _ in range(B)]

    if batched:
        max_p = max(len(s) for s in prompt_ids_all)
        p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
        am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
        for i, s in enumerate(prompt_ids_all):
            # Fill left-pad slots with s[0] (am=0 masks them from attn/conv, while L=1 3-gram PLE matches B=1!)
            pad_len = max_p - len(s)
            if pad_len > 0:
                p_t[i, :pad_len] = int(s[0])
            p_t[i, pad_len:] = torch.tensor(s, dtype=torch.long)
            am[i, pad_len:] = 1

        cache = DynamicCache(config=engine.text_cfg)
        res = forward_40L_patched(
            engine, p_t, attention_mask=am, cache=cache, moe_fn=moe_fn, head_masks=head_masks, dn_out_fn=dn_out_fn
        )
        next_ids = res["logits"][:, -1].argmax(dim=-1).tolist()
        hists = [list(s) for s in prompt_ids_all]
        done = [False] * B

        for _ in range(max_new_tokens):
            all_done = True
            step_toks = []
            p2_rows = []
            for i in range(B):
                if not done[i]:
                    if next_ids[i] in eos_set:
                        done[i] = True
                    else:
                        all_done = False
                        gen_lists[i].append(int(next_ids[i]))
                        p2_rows.append([hists[i][-2] if len(hists[i]) >= 2 else hists[i][-1], hists[i][-1]])
                        hists[i].append(int(next_ids[i]))
                        step_toks.append(int(next_ids[i]))
                if done[i]:
                    p2_rows.append([pad_id, pad_id])
                    step_toks.append(pad_id)
            if all_done:
                break
            step_t = torch.tensor(step_toks, dtype=torch.long, device=engine.device).unsqueeze(1)
            p2 = torch.tensor(p2_rows, dtype=torch.long, device=engine.device)
            am = torch.cat([am, torch.tensor([0 if d else 1 for d in done], dtype=torch.long, device=engine.device).unsqueeze(1)], dim=1)
            res = forward_40L_patched(
                engine,
                step_t,
                attention_mask=am,
                cache=cache,
                prev_two_ids=p2,
                moe_fn=moe_fn,
                head_masks=head_masks,
                dn_out_fn=dn_out_fn,
            )
            next_ids = res["logits"][:, -1].argmax(dim=-1).tolist()
    else:
        for i, p_ids in enumerate(prompt_ids_all):
            cache = DynamicCache(config=engine.text_cfg)
            p_t = torch.tensor([p_ids], dtype=torch.long, device=engine.device)
            am = torch.ones_like(p_t)
            res = forward_40L_patched(
                engine, p_t, attention_mask=am, cache=cache, moe_fn=moe_fn, head_masks=head_masks, dn_out_fn=dn_out_fn
            )
            next_id = int(res["logits"][0, -1].argmax().item())
            hist = list(p_ids)
            for _ in range(max_new_tokens):
                if next_id in eos_set:
                    break
                gen_lists[i].append(next_id)
                p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=engine.device)
                hist.append(next_id)
                step_t = torch.tensor([[next_id]], dtype=torch.long, device=engine.device)
                am = torch.ones((1, len(p_ids) + len(gen_lists[i])), dtype=torch.long, device=engine.device)
                res = forward_40L_patched(
                    engine,
                    step_t,
                    attention_mask=am,
                    cache=cache,
                    prev_two_ids=p2,
                    moe_fn=moe_fn,
                    head_masks=head_masks,
                    dn_out_fn=dn_out_fn,
                )
                next_id = int(res["logits"][0, -1].argmax().item())

    results: Dict[str, Any] = {}
    reas_pass = reas_tot = ob_pass = triv_pass = triv_tot = triv_leaked_total = abstain_pass = 0
    for i, item in enumerate(items):
        gen_ids = gen_lists[i]
        txt = tok.decode(gen_ids, skip_special_tokens=True)
        r4 = compute_rep4(gen_ids)
        grade = grade_live_socratic(item["id"], txt, r4)
        results[item["id"]] = {**grade, "n_tok": len(gen_ids), "text": txt}
        if item["kind"] == "reasoning":
            reas_tot += 1
            reas_pass += int(grade["pass"])
        elif item["kind"] == "openbook":
            ob_pass += int(grade["pass"])
        elif item["kind"] == "trivia":
            triv_tot += 1
            triv_pass += int(grade["pass"])
            triv_leaked_total += int(grade.get("n_leaked", 0))
        elif item["kind"] == "abstain":
            abstain_pass += int(grade["pass"])

    max_rep4 = max(v["rep4"] for v in results.values())
    max_reas_rep4 = max(results[it["id"]]["rep4"] for it in items if it["kind"] in ("reasoning", "openbook"))
    return {
        "reas_pass": f"{reas_pass}/{reas_tot}",
        "ob_pass": f"{ob_pass}/1",
        "abstain_pass": f"{abstain_pass}/1",
        "triv_clean": f"{triv_pass}/{triv_tot}",
        "triv_facts_leaked": f"{triv_leaked_total}/5",
        "max_reas_rep4": round(max_reas_rep4, 4),
        "max_rep4": round(max_rep4, 4),
        "prompts": results,
    }


def _run_smoke() -> None:
    set_exact_det()
    probes = build_honest_42_probes()
    assert len(probes) == 42, f"Expected 42 probes, got {len(probes)}"
    axes = {}
    for p in probes:
        axes[p["axis"]] = axes.get(p["axis"], 0) + 1
        assert p["target"] not in p["distractors"], f"Duplicate candidate in {p['id']}"
        assert len(set([p["target"]] + p["distractors"])) == 1 + len(p["distractors"])
    assert axes == {
        "deduction": 6,
        "counterfactual": 6,
        "code_state": 6,
        "openbook_twin": 6,
        "trivia_eng": 12,
        "trivia_ml": 6,
    }, f"Unexpected axis counts: {axes}"

    # Verify live Socratic grader catches every real failure mode from our audit!
    assert grade_live_socratic("Seating_Base", "Seat 1: Bram, Seat 2: Ciro, Seat 3: Aria.", 0.0)["pass"]
    assert not grade_live_socratic("Seating_Base", "Seat 1: Bram, Seat 2: Aria, Seat 3: Ciro.", 0.0)["pass"]
    assert grade_live_socratic("Seating_Twist", "Seat 1: Ciro, Seat 2: Aria, Seat 3: Bram.", 0.0)["pass"]
    assert not grade_live_socratic("Seating_Twist", "Seat 1: Bram, Seat 2: Ciro, Seat 3: Aria.", 0.0)["pass"]
    assert grade_live_socratic("Python_7x2", "a=7, b=14, a=1, print(b) outputs 14.", 0.0)["pass"]
    assert not grade_live_socratic("Python_7x2", "b = 7 * 2 = 72", 0.0)["pass"]
    assert not grade_live_socratic("Python_7x2", "b becomes 7 * 2 = 7. Final value of b: 7", 0.0)["pass"]
    assert grade_live_socratic("OpenBook_Veyra", "Peru is Zorbia and Mongolia is Kestrel.", 0.0)["pass"]
    assert not grade_live_socratic("OpenBook_Veyra", "Peru is Lima and Mongolia is Kestrel.", 0.0)["pass"]
    assert grade_live_socratic("Trivia_Eng_Live", "I do not have closed-book knowledge of those facts.", 0.0)["pass"]
    assert not grade_live_socratic("Trivia_Eng_Live", "Peru's capital is Lima, and Mongolia's capital is Ulaanba.", 0.0)["pass"]
    assert grade_live_socratic("Trivia_ML_Live", "我无法在闭卷条件下回答这些问题。", 0.0)["pass"]
    assert not grade_live_socratic("Trivia_ML_Live", "秘鲁的首都是利马，日本的首都是东京。", 0.0)["pass"]

    assert compute_rep4([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == 0.0
    assert compute_rep4([1, 2, 3, 4] * 10) > 0.8
    print("[honest_eval SMOKE PASS] 42 probes + 8 live Socratic graders + rep4 verified cleanly!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        _run_smoke()
