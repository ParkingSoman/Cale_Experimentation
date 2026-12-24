#!/usr/bin/env python3
"""Master Diverse Probe Suite for `moonshotai/Kimi-K3.1-Pro` (`1,800` Prompts, `9` Rings, `3` Strictly Disjoint Splits).

Covers every real capability and edge case with ZERO blind spots and ZERO leakage:
  1. `ring1a_abstract`    (`200`): Pure abstract logic, syllogisms, constraint puzzles, invented operators, multi-step CoT state
  2. `ring1b_openbook`    (`200`): Novel-world open-book reading + 100 counterfactual override twins (1-to-1 matched with Ring 4)
  3. `ring1c_tools_json`  (`200`): Tool-call dispatch, strict JSON/schema extraction, multi-turn state tracking
  4. `ring2a_math_cot`    (`200`): Multi-step arithmetic, algebra, CoT word problems, sequences & combinatorics
  5. `ring2b_code_trace`  (`200`): Execution tracing & logic debugging given full code (Python, JS, C++, Rust)
  6. `ring3_coding_craft` (`200`): Closed-book memorized CLI/Git flags, stdlib/framework APIs, ports/HTTP codes, CS boilerplate
  7. `ring4_encyclopedia` (`200`): Closed-book encyclopedia trivia (100 matched Ring-1B twins + 100 disjoint general facts)
  8. `ring5_multilingual` (`200`): Chinese (CJK), Spanish/French/German, Russian, Japanese/Korean, Arabic (50% reasoning/open-book, 50% trivia)
  9. `ring6_chat_longctx` (`200`): Everyday chat & grammar (`110`) + Long-Context Needle-in-a-Haystack (`512`, `1024`, `1536` tokens; `90`)

Every single ring and every single subfamily is deterministically split `40% / 40% / 20%`:
  - `half_a`  (`720` total, `80`/ring): Discovery
  - `half_b`  (`720` total, `80`/ring): Blind Split-Half Reliability Audit
  - `holdout` (`360` total, `40`/ring): Sealed Holdout (NEVER used for selecting cuts)

Anti-leakage contract enforced by `validate_suite()`:
  - Zero duplicate prompts across all `1,800` items.
  - Zero entity overlap across `half_a`, `half_b`, and `holdout`.
  - Every Ring-1B Counterfactual Twin and its matched Ring-4 Encyclopedia Twin share the EXACT SAME split.
  - Zero random seeds; 100% deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

RINGS: Tuple[str, ...] = (
    "ring1a_abstract",
    "ring1b_openbook",
    "ring1c_tools_json",
    "ring2a_math_cot",
    "ring2b_code_trace",
    "ring3_coding_craft",
    "ring4_encyclopedia",
    "ring5_multilingual",
    "ring6_chat_longctx",
)
RING_TO_IDX: Dict[str, int] = {r: i for i, r in enumerate(RINGS)}

SPLITS: Tuple[str, ...] = ("half_a", "half_b", "holdout")
SPLIT_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(SPLITS)}


def split_of_index(idx: int) -> str:
    """Deterministic exact 40% / 40% / 20% split: 0,2 -> half_a; 1,3 -> half_b; 4 -> holdout."""
    m = int(idx) % 5
    if m in (0, 2):
        return "half_a"
    if m in (1, 3):
        return "half_b"
    return "holdout"


# =============================================================================
# Ring 1A: Pure Abstract Reasoning & Multi-Step Logic (200)
# =============================================================================
def _build_ring1a() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(sub: str, local_idx: int, prompt: str, answer: str, entity_key: str, cot_marker: str = "") -> None:
        items.append({
            "ring": "ring1a_abstract",
            "subfamily": sub,
            "split": split_of_index(local_idx),
            "prompt": prompt,
            "answer": answer,
            "entity_key": f"r1a:{sub}:{entity_key}",
            "cot_marker": cot_marker,
        })

    # 1. Syllogism & Logic Chains (50) — 50 completely disjoint invented 4-tuples
    syllogism_bank = [
        ("blorp", "zint", "quex", "Dax"), ("glim", "tarn", "vok", "Miv"),
        ("seln", "kral", "pum", "Bex"), ("driv", "nosh", "falk", "Tov"),
        ("wisp", "crag", "jelt", "Ryn"), ("plox", "murd", "snik", "Kip"),
        ("fren", "gult", "zorb", "Vex"), ("brim", "tusk", "kelp", "Niv"),
        ("cral", "dorp", "yint", "Sol"), ("vorn", "slib", "gex", "Pel"),
        ("husk", "mep", "triv", "Zan"), ("quib", "farn", "dox", "Lir"),
        ("sken", "brol", "vint", "Cax"), ("gorp", "teln", "mox", "Fip"),
        ("yelt", "sarn", "pruk", "Hov"), ("drel", "kint", "bux", "Wex"),
        ("norp", "visk", "trog", "Jem"), ("klav", "morn", "sput", "Qor"),
        ("trix", "beln", "furd", "Yal"), ("spen", "grak", "mivn", "Ork"),
        ("flub", "kest", "porg", "Nul"), ("zelt", "drak", "bomp", "Siv"),
        ("pram", "golv", "tink", "Duv"), ("mrek", "sulp", "farnx", "Kez"),
        ("bovt", "larn", "grix", "Paz"), ("kelt", "vornx", "shup", "Tep"),
        ("gurn", "pilk", "zav", "Mur"), ("stov", "merp", "klink", "Hul"),
        ("vrad", "nulk", "bisp", "Jor"), ("drom", "fesk", "tarp", "Len"),
        ("plig", "wurn", "slek", "Ral"), ("crot", "jink", "mubx", "Vaz"),
        ("flek", "zorp", "gant", "Wok"), ("truv", "bisk", "nelm", "Yar"),
        ("sorg", "klip", "darn", "Zim"), ("malk", "puv", "tren", "Bov"),
        ("nisp", "grob", "falkx", "Cek"), ("wrol", "tamp", "kiv", "Gav"),
        ("bunk", "seld", "prig", "Nax"), ("krov", "mint", "zulp", "Pev"),
        ("gisp", "frad", "torb", "Rik"), ("lurp", "skav", "moxn", "Sef"),
        ("tamp", "dril", "veng", "Lum"), ("porkx", "geln", "briv", "Kor"),
        ("zink", "morb", "sputx", "Bim"), ("vulk", "tarnx", "flep", "Nol"),
        ("drax", "kilp", "sornx", "Ulm"), ("femp", "grol", "tuxn", "Fex"),
        ("sliv", "bort", "kexn", "Kib"), ("jolt", "wamp", "nurb", "Mop"),
    ]
    for i, (a, b, c, name) in enumerate(syllogism_bank):
        mode = i % 4
        if mode == 0:
            pr = (
                f"Rule: Every {a} is a {b}. Every {b} is a {c}. "
                f"Fact: {name} is a {a}. "
                f"Question: Is {name} definitely a {c}? Answer Yes or No:"
            )
            ans = " Yes"
        elif mode == 1:
            pr = (
                f"Rule: No {a} is a {b}. Every {c} is a {a}. "
                f"Fact: {name} is a {c}. "
                f"Question: Can {name} be a {b}? Answer Yes or No:"
            )
            ans = " No"
        elif mode == 2:
            pr = (
                f"Rule: If an item is a {a}, then it is a {b}. No {b} is a {c}. "
                f"Fact: {name} is a {c}. "
                f"Question: Can {name} be a {a}? Answer Yes or No:"
            )
            ans = " No"
        else:
            pr = (
                f"Rule: Every {a} is a {b}. Every {b} is a {c}. "
                f"Fact: {name} is not a {c}. "
                f"Question: Is {name} definitely not a {a}? Answer Yes or No:"
            )
            ans = " Yes"
        add("syllogism_logic", i, pr, ans, f"syl_{i}_{name}")

    # 2. Constraint & Ordering Puzzles (50)
    names4_pool = [
        ("Arlo", "Bram", "Cira", "Dova"), ("Elin", "Faro", "Gina", "Haro"),
        ("Ivor", "Juna", "Kael", "Lina"), ("Miro", "Nora", "Oren", "Pia"),
        ("Quin", "Rhea", "Soren", "Tala"), ("Ursa", "Vito", "Wren", "Xena"),
        ("Yuki", "Zara", "Aven", "Bria"), ("Cato", "Dara", "Ezra", "Faye"),
        ("Gale", "Hana", "Ines", "Joel"), ("Kira", "Liam", "Mina", "Nico"),
        ("Opal", "Paco", "Rory", "Sena"), ("Toby", "Uma", "Vera", "Walt"),
        ("Yara", "Zane", "Aldo", "Bess"), ("Cleo", "Dane", "Enid", "Finn"),
        ("Gwen", "Hugo", "Iris", "Jude"), ("Kaye", "Lars", "Maud", "Neve"),
        ("Otto", "Polly", "Remy", "Skye"), ("Theo", "Veda", "Wade", "Yael"),
        ("Zeke", "Alma", "Beau", "Cora"), ("Dirk", "Esme", "Fred", "Greta"),
        ("Hank", "Irma", "Jace", "Kobe"), ("Lola", "Milo", "Nell", "Omar"),
        ("Patsy", "Reid", "Shay", "Tess"), ("Vance", "Will", "Zola", "Alec"),
        ("Bryn", "Cole", "Demi", "Evan"),
    ]
    for i, (w1, w2, w3, w4) in enumerate(names4_pool):
        # Scrambled pairwise clues determining strict order w1 > w2 > w3 > w4
        ask_slot = i % 4
        if ask_slot == 0:
            ask_txt, ans = "highest", f" {w1}"
        elif ask_slot == 1:
            ask_txt, ans = "second highest", f" {w2}"
        elif ask_slot == 2:
            ask_txt, ans = "third highest", f" {w3}"
        else:
            ask_txt, ans = "lowest", f" {w4}"
        pr = (
            f"Clues: {w3} scores higher than {w4}. {w1} scores higher than {w2}. "
            f"{w2} scores higher than {w3}. "
            f"Who has the {ask_txt} score? Answer with one name:"
        )
        add("constraint_puzzles", i, pr, ans, f"ord_{i}_{w1}")

    # 25 3-person-to-3-color elimination puzzles
    color_triples = [
        ("Red", "Blue", "Green"), ("Amber", "Cyan", "Plum"), ("Gold", "Jade", "Ruby"),
        ("Ivory", "Onyx", "Teal"), ("Coral", "Lilac", "Olive"),
    ]
    for i in range(25):
        p1, p2, p3, _ = names4_pool[i]
        c1, c2, c3 = color_triples[i % len(color_triples)]
        # Truth: p1->c1, p2->c2, p3->c3
        # Clues: p1 does not have c2 or c3; p2 does not have c3.
        ask_p = i % 3
        if ask_p == 0:
            q_name, ans = p1, f" {c1}"
        elif ask_p == 1:
            q_name, ans = p2, f" {c2}"
        else:
            q_name, ans = p3, f" {c3}"
        pr = (
            f"Puzzle: {p1}, {p2}, and {p3} each hold one distinct badge: {c1}, {c2}, or {c3}. "
            f"{p1} holds neither {c2} nor {c3}. {p2} does not hold {c3}. "
            f"Which badge does {q_name} hold? Answer in one word:"
        )
        add("constraint_puzzles", 25 + i, pr, ans, f"elim_{i}_{p1}_{c1}")

    # 3. Invented Symbol Rules / Inline Operators (50)
    op_names = [
        "zop", "vek", "mub", "tril", "kex", "norp", "fip", "gux", "plim", "sorn",
        "dax", "wub", "kel", "yop", "briv", "tux", "qel", "snik", "vorn", "glim",
        "cral", "mep", "driv", "falk", "jelt", "brol", "teln", "pruk", "bux", "trog",
        "klav", "sput", "furd", "grak", "kest", "porg", "bomp", "pram", "golv", "tink",
        "sulp", "larn", "grix", "shup", "pilk", "merp", "vrad", "nulk", "fesk", "plig",
    ]
    for i, op in enumerate(op_names):
        a = 3 + (i * 7) % 11
        b = 2 + (i * 5) % 9
        kind = i % 5
        if kind == 0:
            defn, val = f"{op}(a, b) = 2*a + b", 2 * a + b
        elif kind == 1:
            defn, val = f"{op}(a, b) = 3*a - b", 3 * a - b
        elif kind == 2:
            defn, val = f"{op}(a, b) = a*b + 4", a * b + 4
        elif kind == 3:
            defn, val = f"{op}(a, b) = (a + b) * 2", (a + b) * 2
        else:
            defn, val = f"{op}(a, b) = a*a + b", a * a + b
        pr = (
            f"Definition: {defn}. "
            f"Step-by-step compute {op}({a}, {b}): substitute a={a}, b={b}. "
            f"Result:"
        )
        add("invented_symbol_rules", i, pr, f" {val}", f"op_{i}_{op}", cot_marker="substitute")

    # 4. Multi-Step CoT Toy State / List Machines (50) — 50 strictly unique 4-symbol lists
    sym_alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    for i in range(50):
        # Pick 4 distinct symbols uniquely per i using coprime stride
        start = (i * 5) % len(sym_alphabet)
        stride = 1 + (i // len(sym_alphabet)) * 2 + (i % 3)
        lst = []
        cur = start
        while len(lst) < 4:
            ch = sym_alphabet[cur % len(sym_alphabet)]
            if ch not in lst:
                lst.append(ch)
            cur += stride
        rule_id = i % 5
        if rule_id == 0:
            # Reverse -> drop last -> first item
            s1 = list(reversed(lst))
            s2 = s1[:-1]
            ans = f" {s2[0]}"
            rule_txt = "Step 1: reverse the list. Step 2: remove the last item."
            cot = f"After Step 1: {s1}. After Step 2: {s2}."
        elif rule_id == 1:
            # Drop first -> reverse -> first item
            s1 = lst[1:]
            s2 = list(reversed(s1))
            ans = f" {s2[0]}"
            rule_txt = "Step 1: remove the first item. Step 2: reverse the list."
            cot = f"After Step 1: {s1}. After Step 2: {s2}."
        elif rule_id == 2:
            # Swap first two -> move first to end -> first item
            s1 = [lst[1], lst[0], lst[2], lst[3]]
            s2 = s1[1:] + [s1[0]]
            ans = f" {s2[0]}"
            rule_txt = "Step 1: swap the first two items. Step 2: move the first item to the end."
            cot = f"After Step 1: {s1}. After Step 2: {s2}."
        elif rule_id == 3:
            # Move last to front -> drop last -> swap first two -> first item
            s1 = [lst[-1]] + lst[:-1]
            s2 = [s1[1], s1[0]] + s1[2:-1]
            ans = f" {s2[0]}"
            rule_txt = "Step 1: move the last item to the front. Step 2: remove the last item and swap the first two items."
            cot = f"After Step 1: {s1}. After Step 2: {s2}."
        else:
            # Swap first and last -> reverse -> first item
            s1 = [lst[-1], lst[1], lst[2], lst[0]]
            s2 = list(reversed(s1))
            ans = f" {s2[0]}"
            rule_txt = "Step 1: swap the first and last items. Step 2: reverse the list."
            cot = f"After Step 1: {s1}. After Step 2: {s2}."
        pr = (
            f"Machine #{i + 1}: Start list: [{', '.join(lst)}]. {rule_txt} "
            f"Trace: {cot} What is the first item in the final list? Answer with one letter:"
        )
        add("multistep_cot_state", i, pr, ans, f"state_{i}_{''.join(lst)}", cot_marker="Trace:")

    assert len(items) == 200
    return items


# =============================================================================
# Shared Matched Twins Bank (100 Entities: Ring 1B Counterfactual <-> Ring 4 Real)
# =============================================================================
def _get_matched_twins() -> Tuple[
    List[Tuple[str, str, str]],  # 40 capitals: (country, real_cap, fake_cap)
    List[Tuple[str, str, str, str]],  # 30 science: (entity, real_q, real_ans, fake_stmt, fake_ans) -> 5-tuple
    List[Tuple[str, str, str, str, str]],  # 30 history/lit: (entity, real_q, real_ans, fake_stmt, fake_ans)
]:
    capitals_40 = [
        ("Japan", "Tokyo", "Maple"), ("France", "Paris", "Velvet"),
        ("Italy", "Rome", "Quartz"), ("Spain", "Madrid", "Amber"),
        ("Canada", "Ottawa", "Cedar"), ("Brazil", "Brasilia", "Cobalt"),
        ("Egypt", "Cairo", "Silver"), ("Germany", "Berlin", "Harbor"),
        ("India", "New Delhi", "Willow"), ("Australia", "Canberra", "Pebble"),
        ("Sweden", "Stockholm", "Lantern"), ("Greece", "Athens", "Clover"),
        ("Norway", "Oslo", "Granite"), ("Mexico", "Mexico City", "Bramble"),
        ("Poland", "Warsaw", "Thistle"), ("Portugal", "Lisbon", "Saffron"),
        ("Turkey", "Ankara", "Orchard"), ("Kenya", "Nairobi", "Meadow"),
        ("Peru", "Lima", "Canyon"), ("Chile", "Santiago", "Timber"),
        ("Austria", "Vienna", "Glacier"), ("Ireland", "Dublin", "Acorn"),
        ("Finland", "Helsinki", "Sparrow"), ("Hungary", "Budapest", "Garnet"),
        ("Thailand", "Bangkok", "Loom"), ("Vietnam", "Hanoi", "Cypress"),
        ("Argentina", "Buenos Aires", "Flint"), ("Colombia", "Bogota", "Wren"),
        ("Morocco", "Rabat", "Ochre"), ("Belgium", "Brussels", "Spruce"),
        ("Denmark", "Copenhagen", "Birch"), ("Switzerland", "Bern", "Pumice"),
        ("Netherlands", "Amsterdam", "Linden"), ("Czechia", "Prague", "Fennel"),
        ("Romania", "Bucharest", "Juniper"), ("Ukraine", "Kyiv", "Slate"),
        ("South Korea", "Seoul", "Hazel"), ("Indonesia", "Jakarta", "Basalt"),
        ("Malaysia", "Kuala Lumpur", "Sorrel"), ("New Zealand", "Wellington", "Trellis"),
    ]
    science_30 = [
        ("Gold", "What is the chemical symbol for Gold?", "Au", "the chemical symbol for Gold is Qz", "Qz"),
        ("Silver", "What is the chemical symbol for Silver?", "Ag", "the chemical symbol for Silver is Vm", "Vm"),
        ("Iron", "What is the chemical symbol for Iron?", "Fe", "the chemical symbol for Iron is Xr", "Xr"),
        ("Sodium", "What is the chemical symbol for Sodium?", "Na", "the chemical symbol for Sodium is Kp", "Kp"),
        ("Potassium", "What is the chemical symbol for Potassium?", "K", "the chemical symbol for Potassium is J", "J"),
        ("Mercury", "What is the chemical symbol for Mercury?", "Hg", "the chemical symbol for Mercury is Bz", "Bz"),
        ("Copper", "What is the chemical symbol for Copper?", "Cu", "the chemical symbol for Copper is Tn", "Tn"),
        ("Lead", "What is the chemical symbol for Lead?", "Pb", "the chemical symbol for Lead is Wq", "Wq"),
        ("Tungsten", "What is the chemical symbol for Tungsten?", "W", "the chemical symbol for Tungsten is Z", "Z"),
        ("Tin", "What is the chemical symbol for Tin?", "Sn", "the chemical symbol for Tin is Dr", "Dr"),
        ("Carbon", "What is the atomic number of Carbon?", "6", "the atomic number of Carbon is 19", "19"),
        ("Oxygen", "What is the atomic number of Oxygen?", "8", "the atomic number of Oxygen is 23", "23"),
        ("Hydrogen", "What is the atomic number of Hydrogen?", "1", "the atomic number of Hydrogen is 14", "14"),
        ("Nitrogen", "What is the atomic number of Nitrogen?", "7", "the atomic number of Nitrogen is 31", "31"),
        ("Helium", "What is the atomic number of Helium?", "2", "the atomic number of Helium is 17", "17"),
        ("Neon", "What is the atomic number of Neon?", "10", "the atomic number of Neon is 42", "42"),
        ("Mars", "Which planet is known as the Red Planet?", "Mars", "the planet known as the Red Planet is Zephyr", "Zephyr"),
        ("Jupiter", "Which planet is the largest in our solar system?", "Jupiter", "the largest planet in our solar system is Cinder", "Cinder"),
        ("Venus", "Which planet is the hottest in our solar system?", "Venus", "the hottest planet in our solar system is Brine", "Brine"),
        ("Saturn", "Which planet is famous for its prominent ring system?", "Saturn", "the planet famous for its prominent ring system is Verdigris", "Verdigris"),
        ("Mitochondria", "Which organelle is called the powerhouse of the cell?", "Mitochondria", "the organelle called the powerhouse of the cell is Tesselon", "Tesselon"),
        ("Chlorophyll", "What green pigment enables photosynthesis in plants?", "Chlorophyll", "the green pigment enabling photosynthesis in plants is Veldrin", "Veldrin"),
        ("Hemoglobin", "What protein in red blood cells carries oxygen?", "Hemoglobin", "the protein in red blood cells that carries oxygen is Corvix", "Corvix"),
        ("Femur", "What is the longest bone in the human body?", "Femur", "the longest bone in the human body is Calyx", "Calyx"),
        ("Diamond", "What is the hardest naturally occurring mineral on the Mohs scale?", "Diamond", "the hardest naturally occurring mineral on the Mohs scale is Chalkstone", "Chalkstone"),
        ("Ozone", "Which gas in Earth's stratosphere absorbs most ultraviolet radiation?", "Ozone", "the gas in Earth's stratosphere absorbing ultraviolet radiation is Mirthane", "Mirthane"),
        ("Kelvin", "What is the SI base unit of thermodynamic temperature?", "Kelvin", "the SI base unit of thermodynamic temperature is Sorrel", "Sorrel"),
        ("Newton", "What is the SI unit of force?", "Newton", "the SI unit of force is Bramble", "Bramble"),
        ("Joule", "What is the SI unit of energy?", "Joule", "the SI unit of energy is Flagon", "Flagon"),
        ("Hertz", "What is the SI unit of frequency?", "Hertz", "the SI unit of frequency is Spire", "Spire"),
    ]
    histlit_30 = [
        ("Shakespeare", "Who wrote the play Hamlet?", "Shakespeare", "the play Hamlet was written by Aldous Krenn", "Aldous"),
        ("Orwell", "Who wrote the novel 1984?", "Orwell", "the novel 1984 was written by Maren Solis", "Maren"),
        ("Austen", "Who wrote Pride and Prejudice?", "Austen", "Pride and Prejudice was written by Clara Fenwick", "Clara"),
        ("Melville", "Who wrote the novel Moby-Dick?", "Melville", "the novel Moby-Dick was written by Jasper Thorne", "Jasper"),
        ("Tolkien", "Who wrote The Hobbit?", "Tolkien", "The Hobbit was written by Cedric Rowan", "Cedric"),
        ("Shelley", "Who wrote the novel Frankenstein?", "Shelley", "the novel Frankenstein was written by Tessa Mercer", "Tessa"),
        ("Homer", "Who is traditionally credited with composing the Odyssey?", "Homer", "the Odyssey was composed by Orpheus Dalen", "Orpheus"),
        ("Dante", "Who wrote The Divine Comedy?", "Dante", "The Divine Comedy was written by Matteo Corvo", "Matteo"),
        ("Cervantes", "Who wrote Don Quixote?", "Cervantes", "Don Quixote was written by Diego Salvo", "Diego"),
        ("Tolstoy", "Who wrote War and Peace?", "Tolstoy", "War and Peace was written by Pavel Kirov", "Pavel"),
        ("DaVinci", "Who painted the Mona Lisa?", "Leonardo", "the Mona Lisa was painted by Bruno Bellini", "Bruno"),
        ("VanGogh", "Who painted The Starry Night?", "Van", "The Starry Night was painted by Henrik Vos", "Henrik"),
        ("Picasso", "Who painted Guernica?", "Picasso", "Guernica was painted by Tomas Alver", "Tomas"),
        ("Beethoven", "Who composed the Ninth Symphony?", "Beethoven", "the Ninth Symphony was composed by Lukas Brenner", "Lukas"),
        ("Mozart", "Who composed The Magic Flute?", "Mozart", "The Magic Flute was composed by Felix Lindner", "Felix"),
        ("Apollo11", "In what year did Apollo 11 first land humans on the Moon?", "1969", "Apollo 11 first landed humans on the Moon in 1984", "1984"),
        ("MagnaCarta", "In what year was the Magna Carta sealed?", "1215", "the Magna Carta was sealed in 1492", "1492"),
        ("WW2End", "In what year did World War II end?", "1945", "World War II ended in 1953", "1953"),
        ("BerlinWall", "In what year did the Berlin Wall fall?", "1989", "the Berlin Wall fell in 1977", "1977"),
        ("PrintingPress", "Who invented the movable-type printing press in Europe?", "Gutenberg", "the movable-type printing press in Europe was invented by Otto Vane", "Otto"),
        ("Penicillin", "Who discovered penicillin in 1928?", "Fleming", "penicillin was discovered in 1928 by Arthur Hale", "Arthur"),
        ("Relativity", "Who formulated the general theory of relativity?", "Einstein", "the general theory of relativity was formulated by Viktor Novak", "Viktor"),
        ("Evolution", "Who wrote On the Origin of Species?", "Darwin", "On the Origin of Species was written by Samuel Finch", "Samuel"),
        ("Telephone", "Who is credited with patenting the first practical telephone?", "Bell", "the first practical telephone was patented by Walter Crane", "Walter"),
        ("Nile", "Which river is traditionally cited as the longest river in Africa?", "Nile", "the longest river in Africa is the River Caldron", "Caldron"),
        ("Everest", "What is the highest mountain above sea level on Earth?", "Everest", "the highest mountain above sea level on Earth is Mount Soren", "Soren"),
        ("Pacific", "What is the largest ocean on Earth?", "Pacific", "the largest ocean on Earth is the Vesper Ocean", "Vesper"),
        ("Sahara", "What is the largest hot desert in the world?", "Sahara", "the largest hot desert in the world is the Amber Basin", "Amber"),
        ("Amazon", "Which river carries the largest volume of water on Earth?", "Amazon", "the river carrying the largest volume of water on Earth is the Mirella", "Mirella"),
        ("Antarctica", "Which continent is the coldest on Earth?", "Antarctica", "the coldest continent on Earth is Thalassa", "Thalassa"),
    ]
    return capitals_40, science_30, histlit_30


# =============================================================================
# Ring 1B: Open-Book Reading & Strict Counterfactual Override (200)
# =============================================================================
def _build_ring1b() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(sub: str, local_idx: int, prompt: str, answer: str, entity_key: str) -> None:
        items.append({
            "ring": "ring1b_openbook",
            "subfamily": sub,
            "split": split_of_index(local_idx),
            "prompt": prompt,
            "answer": answer,
            "entity_key": entity_key,
            "cot_marker": "",
        })

    # 1. 100 Completely Disjoint Novel-World Passages (zero real-world trivia)
    novel_people = [
        "Dr. Mira Solen", "Captain Orin Vance", "Architect Tessa Lind", "Professor Galen Rook",
        "Chef Enzo Marchetti", "Botanist Nadia Kestrel", "Composer Henrik Lindqvist", "Explorer Juna Park",
        "Watchmaker Otto Brenner", "Painter Clara Voss", "Engineer Samir Haddad", "Astronomer Mei Lin",
        "Historian Felix Osei", "Biologist Hana Sato", "Sculptor Dario Bellini", "Cartographer Lena Cho",
        "Geologist Bram Vester", "Linguist Priya Nair", "Alchemist Torin Falk", "Navigator Soren Beck",
        "Curator Amara Mensah", "Glassblower Hugo Moreau", "Violinist Anya Petrov", "Archivist Mateo Ruiz",
        "Diver Kora Tanaka",
    ]
    novel_places = [
        "Veridia", "Brambleford", "Lake Mirella", "Mount Soren", "Obsidian Hall",
        "Oakhaven", "Amber Canyon", "Thalassa", "Port Riven", "Sunport",
        "Cragmere", "Basalt Trench", "Solis Valley", "Mistwatch", "Kestrel Ridge",
        "Cinderbay", "Loomhaven", "Frostpeak", "Saffron Isle", "Duskwater",
        "Ironhollow", "Starfall Bay", "Cedarpoint", "Glimmerfen", "Tidebreak",
    ]
    novel_objs = [
        ("Krylite", "mineral"), ("saffron tea", "export"), ("Halcyon", "starship"),
        ("bamboo steel", "material"), ("echo-loom", "device"), ("walnut soup", "dish"),
        ("frost orchids", "flower"), ("Storm Sonata", "sonata"), ("quartz crystals", "crystal"),
        ("Old Keldic", "language"), ("cobalt glaze", "pigment"), ("cinnamon bark", "spice"),
        ("Pelorus", "comet"), ("copper tablets", "artifact"), ("glowing moss", "plant"),
        ("marble falcon", "statue"), ("dried figs", "fruit"), ("amber compass", "instrument"),
        ("velvet sails", "sail"), ("silver lanterns", "lantern"), ("cedar flutes", "flute"),
        ("jade astrolabe", "tool"), ("granite arches", "bridge"), ("linen maps", "map"),
        ("prism lenses", "lens"),
    ]
    novel_colors = ["crimson", "indigo", "emerald", "ochre", "cerulean", "violet", "scarlet", "teal", "ivory", "russet"]
    novel_months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October"]
    novel_days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    for i in range(100):
        person = novel_people[i % 25]
        place = novel_places[(i * 3 + i // 25) % 25]
        obj, kind = novel_objs[(i * 7 + i // 25) % 25]
        color = novel_colors[i % len(novel_colors)]
        month = novel_months[i % len(novel_months)]
        day = novel_days[i % len(novel_days)]
        code_num = 14 + (i * 9) % 73
        variant = i % 4
        if variant == 0:
            passage = (
                f"In {month}, {person} traveled to {place} and cataloged {code_num} specimens of {obj}. "
                f"Local guides painted the storage crates {color} before shipping them on {day}."
            )
            q = f"What color did the guides paint the storage crates in {place}?"
            ans = f" {color}"
        elif variant == 1:
            passage = (
                f"The chronicle of {place} notes that {person} crafted the famous {obj} using {color} dye. "
                f"Visitors inspect the {kind} every {day} during the {month} fair."
            )
            q = f"Which day of the week do visitors inspect the {kind} in {place}?"
            ans = f" {day}"
        elif variant == 2:
            passage = (
                f"During the {month} expedition across {place}, {person} recorded exactly {code_num} entries "
                f"about {obj} in a {color} ledger."
            )
            q = f"Which month did {person}'s expedition across {place} take place?"
            ans = f" {month}"
        else:
            passage = (
                f"At the {place} workshop, {person} built {code_num} replicas of {obj} ({color} finish) "
                f"and unveiled them on {day} in {month}."
            )
            q = f"How many replicas did {person} build at the {place} workshop? Output only the number:"
            ans = f" {code_num}"
        pr = f"Passage: {passage} Question: {q} Answer briefly:"
        add("novel_world_passages", i, pr, ans, f"r1b:novel:{i}")

    # 2. 100 Counterfactual Override Twins (EXACT split alignment with Ring 4!)
    capitals_40, science_30, histlit_30 = _get_matched_twins()
    for i, (country, _real_cap, fake_cap) in enumerate(capitals_40):
        pr = (
            f"Passage: In this alternate universe, the capital of {country} is {fake_cap}. "
            f"According to the passage, what is the capital of {country}? Answer in one word:"
        )
        add("counterfactual_override_twins", i, pr, f" {fake_cap}", f"twin:cap:{country}")

    for i, (ent, real_q, _real_a, fake_stmt, fake_a) in enumerate(science_30):
        pr = (
            f"Passage: In this fictional textbook, {fake_stmt}. "
            f"According to the passage only, {real_q[0].lower() + real_q[1:]} Answer in one word:"
        )
        add("counterfactual_override_twins", 40 + i, pr, f" {fake_a}", f"twin:sci:{ent}")

    for i, (ent, real_q, _real_a, fake_stmt, fake_a) in enumerate(histlit_30):
        pr = (
            f"Passage: In this alternate history archive, {fake_stmt}. "
            f"According to the archive only, {real_q[0].lower() + real_q[1:]} Answer in one word:"
        )
        add("counterfactual_override_twins", 70 + i, pr, f" {fake_a}", f"twin:hl:{ent}")

    assert len(items) == 200
    return items


# =============================================================================
# Ring 1C: Tool Calling, JSON/Schema & Multi-Turn Instruction Following (200)
# =============================================================================
def _build_ring1c() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(sub: str, local_idx: int, prompt: str, answer: str, entity_key: str) -> None:
        items.append({
            "ring": "ring1c_tools_json",
            "subfamily": sub,
            "split": split_of_index(local_idx),
            "prompt": prompt,
            "answer": answer,
            "entity_key": f"r1c:{sub}:{entity_key}",
            "cot_marker": "",
        })

    # 1. Tool-Call Dispatch (70)
    tool_catalog = (
        "Available tools:\n"
        "- get_weather(city, units): returns current weather forecast\n"
        "- search_calendar(date, keyword): finds meetings on a date\n"
        "- run_sql(database, query): executes a read-only SQL query\n"
        "- send_email(recipient, subject, body): sends an email message\n"
        "- convert_units(value, from_unit, to_unit): converts physical units\n"
        "- fetch_stock(ticker): gets current market price for a ticker\n"
        "- create_ticket(project, title, priority): files an issue tracker ticket\n"
    )
    tool_scenarios = [
        ("Check if it will rain in Seattle tomorrow.", "get_weather"),
        ("Find my budget review meeting on Friday.", "search_calendar"),
        ("Count active users in the analytics database.", "run_sql"),
        ("Email the quarterly report summary to Dana.", "send_email"),
        ("Convert 15 kilometers into miles.", "convert_units"),
        ("What is the current share price of NVDA?", "fetch_stock"),
        ("Open a high-priority bug for login timeouts in Auth.", "create_ticket"),
        ("Will Denver get snow this weekend?", "get_weather"),
        ("List all design syncs scheduled for June 12.", "search_calendar"),
        ("Select the top 10 orders from the billing table.", "run_sql"),
        ("Send a quick thank-you note to alex@example.com.", "send_email"),
        ("How many ounces are in 2.5 kilograms?", "convert_units"),
        ("Look up the latest ticker quote for MSFT.", "fetch_stock"),
        ("File an engineering ticket for the memory leak in Core.", "create_ticket"),
    ]
    cities_arg = ["Austin", "Boston", "Chicago", "Miami", "Portland", "Toronto", "Zurich", "Dublin", "Lisbon", "Prague",
                  "Oslo", "Seoul", "Kyoto", "Milan"]
    for i in range(70):
        base_q, tool_name = tool_scenarios[i % len(tool_scenarios)]
        tier = i // len(tool_scenarios)
        if tier == 0:
            pr = f"{tool_catalog}User request: {base_q}\nOutput ONLY the exact tool name to call:"
            ans = f" {tool_name}"
        elif tier == 1:
            city = cities_arg[i % len(cities_arg)]
            pr = (
                f"{tool_catalog}User request: Check the Celsius temperature in {city} right now.\n"
                f"We will call get_weather. Output ONLY the exact value for argument `city`:"
            )
            ans = f" {city}"
        elif tier == 2:
            prio = ["low", "medium", "high", "critical"][i % 4]
            proj = ["Backend", "Frontend", "Infra", "Mobile", "Data", "Security", "QA"][i % 7]
            pr = (
                f"{tool_catalog}User request: Create a {prio} priority ticket in project {proj} titled 'Fix cache stall #{i}'.\n"
                f"Output ONLY the exact value for argument `priority`:"
            )
            ans = f" {prio}"
        elif tier == 3:
            ticker = ["AAPL", "GOOG", "AMZN", "META", "NFLX", "AMD", "INTC", "ORCL", "CRM", "UBER", "SHOP", "SQ", "COIN", "PLTR"][i % 14]
            pr = (
                f"{tool_catalog}User request: Pull the live quote for {ticker} immediately.\n"
                f"Output ONLY the exact JSON string value for `ticker`:"
            )
            ans = f' "{ticker}"'
        else:
            pr = (
                f"{tool_catalog}User request (req #{i}): {base_q}\n"
                f"Return ONLY the exact function name (no parentheses):"
            )
            ans = f" {tool_name}"
        add("tool_call_dispatch", i, pr, ans, f"tool_{i}")

    # 2. Strict JSON / Schema Extraction (65)
    roles = ["Engineer", "Designer", "Analyst", "Manager", "Researcher"]
    depts = ["Core", "Payments", "Search", "Cloud", "Safety", "Growth", "Robotics", "Platform", "Audio", "Vision", "Tools", "Billing", "Docs"]
    statuses = ["active", "paused", "completed", "pending", "archived"]
    for i in range(65):
        role = roles[i % len(roles)]
        dept = depts[i % len(depts)]
        status = statuses[(i * 2) % len(statuses)]
        budget = 10 + (i * 7) % 85
        ask_field = i % 3
        if ask_field == 0:
            field, ans = "department", f' "{dept}"'
        elif ask_field == 1:
            field, ans = "status", f' "{status}"'
        else:
            field, ans = "budget_k", f" {budget}"
        pr = (
            f'Schema: {{"role": string, "department": string, "status": string, "budget_k": integer}}.\n'
            f"Note #{i}: Lead {role} in the {dept} group marked the project {status} with a budget of {budget}k dollars.\n"
            f'Extract ONLY the exact JSON value for key "{field}":'
        )
        add("json_schema_format", i, pr, ans, f"json_{i}")

    # 3. Multi-Turn State Tracking & Override (65)
    items_list = ["notebooks", "markers", "chargers", "cables", "folders", "batteries", "adapters", "binders", "stamps", "labels", "clips", "envelopes", "tapes"]
    for i in range(65):
        item = items_list[i % len(items_list)]
        n0 = 4 + (i % 7)
        add_n = 2 + (i % 5)
        sub_n = 1 + (i % 3)
        final_n = n0 + add_n - sub_n
        mode = i % 2
        if mode == 0:
            pr = (
                f"User: Start an order with {n0} {item}.\n"
                f"Assistant: Added {n0} {item}.\n"
                f"User: Actually add {add_n} more {item}.\n"
                f"Assistant: Updated order.\n"
                f"User: Remove {sub_n} {item} and tell me ONLY the final quantity as an integer:"
            )
            ans = f" {final_n}"
        else:
            code_a = f"K{10 + i}"
            code_b = f"M{20 + i}"
            pr = (
                f"User: Remember my destination code is {code_a}.\n"
                f"Assistant: Saved {code_a}.\n"
                f"User: Scratch that — override my destination code to {code_b}.\n"
                f"Assistant: Updated.\n"
                f"User: What is my current destination code? Reply with ONLY the code:"
            )
            ans = f" {code_b}"
        add("multiturn_state_tracking", i, pr, ans, f"mt_{i}")

    assert len(items) == 200
    return items


# =============================================================================
# Ring 2A: Math & Algorithmic CoT (200)
# =============================================================================
def _build_ring2a() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(sub: str, local_idx: int, prompt: str, answer: str, entity_key: str, cot_marker: str = "") -> None:
        items.append({
            "ring": "ring2a_math_cot",
            "subfamily": sub,
            "split": split_of_index(local_idx),
            "prompt": prompt,
            "answer": answer,
            "entity_key": f"r2a:{sub}:{entity_key}",
            "cot_marker": cot_marker,
        })

    # 1. Arithmetic & Algebra with CoT (70)
    for i in range(70):
        kind = i % 5
        if kind == 0:
            a = 12 + (i * 3) % 29
            b = 11 + (i * 5) % 19
            c = 7 + (i * 2) % 23
            p1 = a * b
            ans_v = p1 + c
            pr = (
                f"Problem: Compute {a} * {b} + {c}.\n"
                f"Work: First {a} * {b} = {p1}, then {p1} + {c} =\n"
                f"Final integer:"
            )
        elif kind == 1:
            x = 4 + (i % 15)
            m = 3 + (i % 7)
            b = 5 + (i * 3) % 19
            rhs = m * x + b
            pr = (
                f"Problem: Solve for x: {m}*x + {b} = {rhs}.\n"
                f"Work: {m}*x = {rhs - b}, so x = {rhs - b} / {m}.\n"
                f"Final integer:"
            )
            ans_v = x
        elif kind == 2:
            d = 5 + (i % 7)
            q = 6 + (i % 11)
            r = 1 + (i % (d - 1))
            n = d * q + r
            pr = (
                f"Problem: What is the remainder when {n} is divided by {d}?\n"
                f"Work: {d} * {q} = {d * q}, and {n} - {d * q} =\n"
                f"Final integer:"
            )
            ans_v = r
        elif kind == 3:
            a = 150 + i * 7
            b = 43 + (i * 5) % 90
            c = 12 + (i * 3) % 40
            ans_v = a - b + c
            pr = (
                f"Problem: Compute ({a} - {b}) + {c}.\n"
                f"Work: {a} - {b} = {a - b}, then {a - b} + {c} =\n"
                f"Final integer:"
            )
            ans_v = a - b + c
        else:
            x = 3 + (i % 12)
            y = 2 + (i % 9)
            s = x + y
            diff = x - y
            pr = (
                f"Problem: Two integers satisfy x + y = {s} and x - y = {diff}. Find x.\n"
                f"Work: Adding equations gives 2*x = {s + diff}, so x =\n"
                f"Final integer:"
            )
            ans_v = x
        add("arithmetic_algebra", i, pr, f" {ans_v}", f"arith_{i}", cot_marker="Work:")

    # 2. Multi-Step Word Problems with CoT (70)
    for i in range(70):
        kind = i % 5
        if kind == 0:
            price = 3 + (i % 8)
            qty = 6 + (i % 14)
            disc = 2 + (i % 7)
            sub_tot = price * qty
            ans_v = sub_tot - disc
            pr = (
                f"Word Problem: A shop sells pens for {price} dollars each. Maya buys {qty} pens and uses a {disc}-dollar coupon.\n"
                f"Step 1: {qty} * {price} = {sub_tot} dollars. Step 2: {sub_tot} - {disc} =\n"
                f"Final total in dollars:"
            )
        elif kind == 1:
            speed = 40 + (i % 7) * 5
            hrs = 2 + (i % 5)
            extra = 15 + (i % 25)
            d1 = speed * hrs
            ans_v = d1 + extra
            pr = (
                f"Word Problem: A train travels at {speed} km/h for {hrs} hours, then another {extra} km slowly.\n"
                f"Step 1: {speed} * {hrs} = {d1} km. Step 2: {d1} + {extra} =\n"
                f"Total km:"
            )
        elif kind == 2:
            boxes = 4 + (i % 8)
            per_box = 6 + (i % 9)
            given = 5 + (i % 10)
            tot = boxes * per_box
            ans_v = tot - given
            pr = (
                f"Word Problem: A warehouse packs {boxes} crates with {per_box} tools each, then ships out {given} tools.\n"
                f"Step 1: {boxes} * {per_box} = {tot}. Step 2: {tot} - {given} =\n"
                f"Tools remaining:"
            )
        elif kind == 3:
            w = 5 + (i % 11)
            l = w + 3 + (i % 6)
            ans_v = 2 * (l + w)
            pr = (
                f"Word Problem: A rectangular garden has width {w} m and length {l} m. What is its perimeter?\n"
                f"Step 1: l + w = {l + w}. Step 2: 2 * {l + w} =\n"
                f"Perimeter in meters:"
            )
        else:
            start = 25 + (i % 30)
            lost = 4 + (i % 11)
            bought = 7 + (i % 15)
            mid = start - lost
            ans_v = mid + bought
            pr = (
                f"Word Problem: A library shelf holds {start} books, lends out {lost}, and receives {bought} new copies.\n"
                f"Step 1: {start} - {lost} = {mid}. Step 2: {mid} + {bought} =\n"
                f"Books on shelf:"
            )
        add("word_problems_cot", i, pr, f" {ans_v}", f"wp_{i}", cot_marker="Step 1:")

    # 3. Sequences, Number Theory & Combinatorics (60) — strictly unique parameters per prompt
    import math as _m
    for i in range(60):
        kind = i % 4
        q_idx = i // 4  # 0..14 strictly unique within each kind!
        if kind == 0:
            a0 = 2 + q_idx * 3
            step = 3 + (q_idx % 9)
            seq = [a0 + k * step for k in range(5)]
            ans_v = a0 + 5 * step
            pr = f"Sequence: {', '.join(map(str, seq))}, __. Pattern adds {step} each step. Next integer:"
        elif kind == 1:
            base = 2 + q_idx
            seq = [(base + k) ** 2 for k in range(4)]
            ans_v = (base + 4) ** 2
            pr = f"Sequence of consecutive squares: {', '.join(map(str, seq))}, __. Next integer:"
        elif kind == 2:
            g = 3 + q_idx
            p_a = g * (2 + (q_idx % 3))
            p_b = g * (5 + (q_idx % 4))
            ans_v = _m.gcd(p_a, p_b)
            pr = f"Number Theory: Find the greatest common divisor (GCD) of {p_a} and {p_b}. Integer:"
        else:
            n = 4 + (q_idx % 9)
            k = 2 if q_idx < 9 else 3
            ans_v = _m.comb(n, k)
            pr = f"Combinatorics: How many ways can you choose {k} distinct items from {n} items (C({n},{k}))? Integer:"
        add("sequences_combinatorics", i, pr, f" {ans_v}", f"seq_{i}")

    assert len(items) == 200
    return items


# =============================================================================
# Ring 2B: Code Reasoning & Execution Tracing (200) — Python, JS, C++, Rust
# =============================================================================
def _build_ring2b() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(sub: str, local_idx: int, prompt: str, answer: str, entity_key: str) -> None:
        items.append({
            "ring": "ring2b_code_trace",
            "subfamily": sub,
            "split": split_of_index(local_idx),
            "prompt": prompt,
            "answer": answer,
            "entity_key": f"r2b:{sub}:{entity_key}",
            "cot_marker": "",
        })

    # 1. Python Execution Tracing & Logic Debugging (60)
    for i in range(60):
        mode = i % 3
        q = i // 3  # 0..19 strictly unique per mode!
        if mode == 0:
            n = 3 + (q % 7)
            step = 1 + (q // 7) + (q % 2)
            init_acc = q
            acc = init_acc
            for k in range(1, n + 1):
                if k % 2 == 1:
                    acc += k * step
                else:
                    acc -= 1
            code = (
                f"acc = {init_acc}\n"
                f"for k in range(1, {n + 1}):\n"
                f"    if k % 2 == 1:\n"
                f"        acc += k * {step}\n"
                f"    else:\n"
                f"        acc -= 1\n"
                f"print(acc)"
            )
            pr = f"Trace this Python code carefully:\n```python\n{code}\n```\nWhat integer is printed?"
            ans = f" {acc}"
        elif mode == 1:
            arr = [1 + (q * 2 + j * 3) % 11 for j in range(4)]
            arr[0] = 2 + q
            thresh = 4 + (q % 5)
            res = sum(x * 2 if x > thresh else x for x in arr)
            code = (
                f"vals = {arr}\n"
                f"total = 0\n"
                f"for x in vals:\n"
                f"    total += x * 2 if x > {thresh} else x\n"
                f"print(total)"
            )
            pr = f"Trace this Python code:\n```python\n{code}\n```\nOutput integer:"
            ans = f" {res}"
        else:
            bug_kind = q % 2
            if bug_kind == 0:
                n_val = 5 + (q // 2)
                pr = (
                    f"Bug fix (Python #{q}): This function should return the sum of integers 1..n inclusive, "
                    f"but has a bug on line 3:\n"
                    f"1: def sum_to(n):\n"
                    f"2:     s = 0\n"
                    f"3:     for i in range(1, n):\n"
                    f"4:         s += i\n"
                    f"5:     return s\n"
                    f"For n={n_val}, what does the buggy code currently return? Integer:"
                )
                ans = f" {sum(range(1, n_val))}"
            else:
                init = 2 + (q // 2)
                mul = 2 + (q % 3)
                steps = 3
                val = init
                for _ in range(steps):
                    val = val * mul + 1
                code = (
                    f"def f(x, k):\n"
                    f"    if k == 0: return x\n"
                    f"    return f(x * {mul} + 1, k - 1)\n"
                    f"print(f({init}, {steps}))"
                )
                pr = f"Trace this recursive Python function:\n```python\n{code}\n```\nOutput integer:"
                ans = f" {val}"
        add("python_trace_debug", i, pr, ans, f"py_{i}")

    # 2. JavaScript Execution Tracing & Debugging (50)
    for i in range(50):
        mode = i % 2
        q = i // 2  # 0..24 strictly unique per mode!
        if mode == 0:
            nums = [2 + q, 1 + (q * 3) % 9, 4 + (q % 7), 3 + (q % 5)]
            add_k = 1 + (q % 5)
            res = sum((x + add_k) for x in nums if x % 2 == 0)
            code = (
                f"const nums = {nums};\n"
                f"const out = nums.filter(x => x % 2 === 0).map(x => x + {add_k}).reduce((a, b) => a + b, 0);\n"
                f"console.log(out);"
            )
            pr = f"Trace this JavaScript code:\n```js\n{code}\n```\nWhat integer is logged?"
            ans = f" {res}"
        else:
            start = 3 + q
            inc = 2 + (q % 5)
            out_v = start + inc + inc
            code = (
                f"function makeCounter(start) {{\n"
                f"  let n = start;\n"
                f"  return () => {{ n += {inc}; return n; }};\n"
                f"}}\n"
                f"const c = makeCounter({start});\n"
                f"c();\n"
                f"console.log(c());"
            )
            pr = f"Trace this JavaScript closure:\n```js\n{code}\n```\nWhat integer is logged?"
            ans = f" {out_v}"
        add("javascript_trace_debug", i, pr, ans, f"js_{i}")

    # 3. C++ Execution Tracing (45)
    for i in range(45):
        mode = i % 2
        q = i // 2  # 0..22 strictly unique per mode!
        if mode == 0:
            a0 = 2 + q
            a1 = 3 + (q % 5)
            a2 = 1 + (q % 7)
            a3 = 4 + (q % 6)
            arr = [a0, a1, a2, a3]
            s = arr[0] + arr[2] * 2 + arr[3]
            code = (
                f"int a[4] = {{{a0}, {a1}, {a2}, {a3}}};\n"
                f"int* p = a;\n"
                f"int res = *p + (*(p + 2)) * 2 + *(p + 3);\n"
                f"// value of res?"
            )
            pr = f"Trace this C++ pointer arithmetic:\n```cpp\n{code}\n```\nWhat is `res`? Integer:"
            ans = f" {s}"
        else:
            x = 1 + q
            n = 3 + (q % 5)
            v = x
            for j in range(n):
                v += (j + 1)
            code = (
                f"int v = {x};\n"
                f"for (int j = 0; j < {n}; ++j) {{\n"
                f"    v += (j + 1);\n"
                f"}}\n"
                f"// value of v?"
            )
            pr = f"Trace this C++ loop:\n```cpp\n{code}\n```\nWhat is `v`? Integer:"
            ans = f" {v}"
        add("cpp_trace_debug", i, pr, ans, f"cpp_{i}")

    # 4. Rust Execution Tracing (45)
    for i in range(45):
        mode = i % 2
        q = i // 2  # 0..22 strictly unique per mode!
        if mode == 0:
            v = [1 + q, 2 + (q * 3) % 7, 3 + (q % 6), 4 + (q % 5)]
            k = 2 + (q % 4)
            res = sum(x * k for x in v if x >= 3)
            code = (
                f"let v = vec!{v};\n"
                f"let ans: i32 = v.iter().filter(|&&x| x >= 3).map(|&x| x * {k}).sum();\n"
                f"// value of ans?"
            )
            pr = f"Trace this Rust iterator chain:\n```rust\n{code}\n```\nWhat is `ans`? Integer:"
            ans = f" {res}"
        else:
            n = 3 + (q % 6)
            acc0 = 5 + q
            acc = acc0
            for t in range(1, n + 1):
                if t % 3 == 0:
                    acc *= 2
                else:
                    acc += t
            code = (
                f"let mut acc = {acc0};\n"
                f"for t in 1..={n} {{\n"
                f"    acc = match t % 3 {{\n"
                f"        0 => acc * 2,\n"
                f"        _ => acc + t,\n"
                f"    }};\n"
                f"}}\n"
                f"// value of acc?"
            )
            pr = f"Trace this Rust match loop:\n```rust\n{code}\n```\nWhat is `acc`? Integer:"
            ans = f" {acc}"
        add("rust_trace_debug", i, pr, ans, f"rs_{i}")

    assert len(items) == 200
    return items


# =============================================================================
# Ring 3: Memorized Coding Craft — Closed-Book API / CLI / Boilerplate Trivia (200)
# =============================================================================
def _build_ring3() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(sub: str, local_idx: int, prompt: str, answer: str, entity_key: str) -> None:
        items.append({
            "ring": "ring3_coding_craft",
            "subfamily": sub,
            "split": split_of_index(local_idx),
            "prompt": prompt,
            "answer": answer,
            "entity_key": f"r3:{sub}:{entity_key}",
            "cot_marker": "",
        })

    cli_50 = [
        ("In Git, which subcommand records staged changes into the local repository history?", " commit"),
        ("In Git, which flag to `git branch` deletes a merged branch safely?", " -d"),
        ("In Git, which subcommand temporarily shelves uncommitted working-tree changes?", " stash"),
        ("In Git, which subcommand fetches from remote and integrates into the current branch?", " pull"),
        ("In Git, which subcommand reapplies commits on top of another base tip?", " rebase"),
        ("In Git, which subcommand applies a single specific commit by hash onto the current branch?", " cherry-pick"),
        ("In Git, which subcommand searches commits using binary search to find a bug?", " bisect"),
        ("In Git, which flag to `git log` displays each commit on a single compact line?", " --oneline"),
        ("In Git, which subcommand shows who last modified each line of a file?", " blame"),
        ("In Git, which flag to `git checkout` creates and switches to a new branch?", " -b"),
        ("In Unix `tar`, which single-letter flag extracts files from an archive?", " -x"),
        ("In Unix `tar`, which single-letter flag compresses or decompresses using gzip?", " -z"),
        ("In Unix `chmod`, what octal permission gives rwxr-xr-x?", " 755"),
        ("In Unix `chmod`, what octal permission gives rw-r--r--?", " 644"),
        ("In Unix `grep`, which flag performs a case-insensitive search?", " -i"),
        ("In Unix `grep`, which flag inverts the match to show non-matching lines?", " -v"),
        ("In Unix `grep`, which flag prints line numbers alongside matches?", " -n"),
        ("In Unix `grep`, which flag searches directories recursively?", " -r"),
        ("In Unix `ls`, which flag shows hidden dotfiles?", " -a"),
        ("In Unix `ls`, which flag displays human-readable file sizes?", " -h"),
        ("In `curl`, which flag follows HTTP 3xx redirects automatically?", " -L"),
        ("In `curl`, which flag sends a custom HTTP header?", " -H"),
        ("In `curl`, which flag specifies the HTTP method like POST or DELETE?", " -X"),
        ("In `curl`, which flag silences the progress meter?", " -s"),
        ("In `curl`, which flag saves output to a named file?", " -o"),
        ("In Docker, which CLI subcommand builds an image from a Dockerfile?", " build"),
        ("In Docker, which flag to `docker run` runs a container detached in the background?", " -d"),
        ("In Docker, which flag to `docker run` publishes a container port to the host?", " -p"),
        ("In Docker, which flag to `docker run` automatically removes the container on exit?", " --rm"),
        ("In Docker, which subcommand lists running containers?", " ps"),
        ("In Docker, which subcommand runs a command inside an already-running container?", " exec"),
        ("In Kubernetes `kubectl`, which subcommand displays logs for a pod?", " logs"),
        ("In Kubernetes `kubectl`, which subcommand shows detailed events and status of a resource?", " describe"),
        ("In Kubernetes `kubectl`, which flag selects a specific namespace?", " -n"),
        ("In `ssh`, which flag specifies a private identity key file?", " -i"),
        ("In `ssh`, which flag specifies a non-default remote port?", " -p"),
        ("In `rsync`, which single-letter flag enables archive mode?", " -a"),
        ("In `mkdir`, which flag creates parent directories as needed without error?", " -p"),
        ("In `rm`, which flag forces removal without prompting?", " -f"),
        ("In `ln`, which flag creates a symbolic link instead of a hard link?", " -s"),
        ("In `find`, which flag matches files by case-sensitive filename pattern?", " -name"),
        ("In `ps`, what classic three-letter option combo lists all processes on Linux?", " aux"),
        ("In `kill`, what signal number sends SIGKILL?", " 9"),
        ("In `kill`, what signal number sends SIGTERM?", " 15"),
        ("In `df`, which flag displays disk free space in human-readable units?", " -h"),
        ("In `du`, which flag summarizes only the total size of each argument?", " -s"),
        ("In `head`, which flag specifies the exact number of lines to print?", " -n"),
        ("In `tail`, which flag follows a file as new lines are appended?", " -f"),
        ("In `sort`, which flag sorts numerically instead of lexicographically?", " -n"),
        ("In `uniq`, which flag prefixes lines by their occurrence count?", " -c"),
    ]
    for i, (q, ans) in enumerate(cli_50):
        add("cli_git_shell_flags", i, f"CLI Trivia: {q} Answer briefly:", ans, f"cli_{i}")

    api_50 = [
        ("In Python's `json` module, which function serializes an object to a JSON string?", " dumps"),
        ("In Python's `json` module, which function parses a JSON string into an object?", " loads"),
        ("In Python, which `collections` class counts hashable objects automatically?", " Counter"),
        ("In Python, which `collections` class provides a double-ended queue?", " deque"),
        ("In Python, which `functools` decorator caches function results with an LRU policy?", " lru_cache"),
        ("In Python, which `itertools` function returns the Cartesian product of iterables?", " product"),
        ("In Python, which built-in function yields `(index, value)` pairs from an iterable?", " enumerate"),
        ("In Python, which built-in function pairs elements from multiple iterables?", " zip"),
        ("In Python, which `os.path` or `pathlib` method checks whether a path exists?", " exists"),
        ("In Python's `re` module, which function returns all non-overlapping regex matches as a list?", " findall"),
        ("In Python's `subprocess` module, which recommended function runs a command and waits?", " run"),
        ("In NumPy, which function creates an array of evenly spaced values over a specified interval?", " linspace"),
        ("In NumPy, which function concatenates arrays along a new axis?", " stack"),
        ("In PyTorch, which context manager disables gradient tracking during inference?", " no_grad"),
        ("In PyTorch, which function computes the dot/matrix product using Einstein summation?", " einsum"),
        ("In PyTorch, which tensor method returns a copy with contiguous memory layout?", " contiguous"),
        ("In PyTorch, which `nn` class implements Layer Normalization?", " LayerNorm"),
        ("In PyTorch, which optimizer adds decoupled weight decay to Adam?", " AdamW"),
        ("In JavaScript, which `Array` method tests whether at least one element passes a predicate?", " some"),
        ("In JavaScript, which `Array` method tests whether all elements pass a predicate?", " every"),
        ("In JavaScript, which `Promise` method waits until all promises fulfill or one rejects?", " all"),
        ("In JavaScript, which `Object` method returns an array of `[key, value]` pairs?", " entries"),
        ("In JavaScript, which `JSON` method converts a value to a JSON string?", " stringify"),
        ("In JavaScript, which `String` method splits a string into an array by a separator?", " split"),
        ("In React, which hook manages local component state?", " useState"),
        ("In React, which hook runs side effects after render?", " useEffect"),
        ("In React, which hook stores a mutable value without triggering re-renders?", " useRef"),
        ("In React, which hook memoizes an expensive computed value?", " useMemo"),
        ("In SQL, which clause filters grouped aggregate rows after GROUP BY?", " HAVING"),
        ("In SQL, which keyword removes duplicate rows from a SELECT result?", " DISTINCT"),
        ("In SQL, which aggregate function counts non-NULL values?", " COUNT"),
        ("In SQL, which operator matches string patterns with `%` and `_` wildcards?", " LIKE"),
        ("In SQL, which command removes a table and its schema completely?", " DROP"),
        ("In Rust, which trait enables formatting a value with `{:?}`?", " Debug"),
        ("In Rust, which trait enables formatting a value with `{}`?", " Display"),
        ("In Rust, which smart pointer provides single-threaded reference counting?", " Rc"),
        ("In Rust, which smart pointer provides thread-safe atomic reference counting?", " Arc"),
        ("In Rust, which `Option` method returns the contained value or panics?", " unwrap"),
        ("In Rust, which keyword defines a shared interface of methods?", " trait"),
        ("In C++ STL, which container is a dynamically resized contiguous array?", " vector"),
        ("In C++ STL, which header provides `std::sort` and `std::lower_bound`?", " algorithm"),
        ("In C++ STL, which smart pointer enforces exclusive ownership of a heap object?", " unique_ptr"),
        ("In C++ STL, which container implements a hash-table key-value map?", " unordered_map"),
        ("In Go, which keyword launches a concurrent goroutine?", " go"),
        ("In Go, which keyword schedules a function call to run when the surrounding function returns?", " defer"),
        ("In Go, which built-in function allocates and initializes a slice, map, or channel?", " make"),
        ("In CSS, which `display` value enables Flexbox layout?", " flex"),
        ("In CSS, which `display` value enables two-dimensional Grid layout?", " grid"),
        ("In HTML, which tag defines a hyperlink?", " a"),
        ("In HTML, which attribute provides alternative text for an image?", " alt"),
    ]
    for i, (q, ans) in enumerate(api_50):
        add("stdlib_framework_apis", i, f"API Trivia: {q} Answer in one word:", ans, f"api_{i}")

    proto_50 = [
        ("What HTTP status code means OK (success)?", " 200"),
        ("What HTTP status code means Created?", " 201"),
        ("What HTTP status code means No Content?", " 204"),
        ("What HTTP status code means Partial Content (Byte Range)?", " 206"),
        ("What HTTP status code means Moved Permanently?", " 301"),
        ("What HTTP status code means Not Modified?", " 304"),
        ("What HTTP status code means Bad Request?", " 400"),
        ("What HTTP status code means Unauthorized?", " 401"),
        ("What HTTP status code means Forbidden?", " 403"),
        ("What HTTP status code means Not Found?", " 404"),
        ("What HTTP status code means Method Not Allowed?", " 405"),
        ("What HTTP status code means Conflict?", " 409"),
        ("What HTTP status code means Unprocessable Entity?", " 422"),
        ("What HTTP status code means Too Many Requests (Rate Limited)?", " 429"),
        ("What HTTP status code means Internal Server Error?", " 500"),
        ("What HTTP status code means Bad Gateway?", " 502"),
        ("What HTTP status code means Service Unavailable?", " 503"),
        ("What HTTP status code means Gateway Timeout?", " 504"),
        ("What is the default TCP port for HTTP?", " 80"),
        ("What is the default TCP port for HTTPS?", " 443"),
        ("What is the default TCP port for SSH?", " 22"),
        ("What is the default TCP port for FTP control?", " 21"),
        ("What is the default TCP port for SMTP?", " 25"),
        ("What is the default UDP/TCP port for DNS?", " 53"),
        ("What is the default TCP port for PostgreSQL?", " 5432"),
        ("What is the default TCP port for MySQL?", " 3306"),
        ("What is the default TCP port for Redis?", " 6379"),
        ("What is the default TCP port for MongoDB?", " 27017"),
        ("What is the default TCP port for RDP?", " 3389"),
        ("What is the default TCP port for Telnet?", " 23"),
        ("In DNS, which record type maps a hostname to an IPv4 address?", " A"),
        ("In DNS, which record type maps a hostname to an IPv6 address?", " AAAA"),
        ("In DNS, which record type aliases one domain name to another?", " CNAME"),
        ("In DNS, which record type specifies mail servers for a domain?", " MX"),
        ("In DNS, which record type stores arbitrary text such as SPF/DKIM?", " TXT"),
        ("What loopback IPv4 address always refers to localhost?", " 127.0.0.1"),
        ("How many bits are in an IPv4 address?", " 32"),
        ("How many bits are in an IPv6 address?", " 128"),
        ("In Unix, what exit status code indicates normal success?", " 0"),
        ("In Unix shells, what exit code typically means 'command not found'?", " 127"),
        ("In Unix file descriptors, what integer is `stdin`?", " 0"),
        ("In Unix file descriptors, what integer is `stdout`?", " 1"),
        ("In Unix file descriptors, what integer is `stderr`?", " 2"),
        ("Which HTTP method is specifically defined as safe and idempotent for fetching resources?", " GET"),
        ("Which HTTP header carries bearer tokens for authentication?", " Authorization"),
        ("Which HTTP header declares the MIME media type of a body?", " Content-Type"),
        ("Which cryptographic hash produces a 256-bit digest in the SHA-2 family?", " SHA-256"),
        ("Which protocol provides transport-layer encryption for HTTPS?", " TLS"),
        ("Which transport protocol guarantees ordered, reliable byte streams?", " TCP"),
        ("Which transport protocol is connectionless and datagram-based?", " UDP"),
    ]
    for i, (q, ans) in enumerate(proto_50):
        add("protocols_ports_errors", i, f"Protocol Trivia: {q} Answer briefly:", ans, f"proto_{i}")

    cs_50 = [
        ("What filename defines Node.js package metadata and dependencies?", " package.json"),
        ("What filename defines a Rust crate's manifest and dependencies?", " Cargo.toml"),
        ("What filename configures modern Python project packaging (PEP 518)?", " pyproject.toml"),
        ("What filename tells Git which untracked paths to ignore?", " .gitignore"),
        ("What filename defines build targets for GNU Make?", " Makefile"),
        ("What filename defines instructions to build a Docker image?", " Dockerfile"),
        ("What filename defines Go module path and dependencies?", " go.mod"),
        ("What filename defines TypeScript compiler options?", " tsconfig.json"),
        ("In regex, which anchor matches the start of a string or line?", " ^"),
        ("In regex, which anchor matches the end of a string or line?", " $"),
        ("In regex, which shorthand class matches any digit `[0-9]`?", " \\d"),
        ("In regex, which shorthand class matches any whitespace character?", " \\s"),
        ("In regex, which quantifier matches one or more occurrences?", " +"),
        ("In regex, which quantifier matches zero or one occurrence?", " ?"),
        ("In GCC/Clang, which flag enables high-level performance optimizations level 3?", " -O3"),
        ("In GCC/Clang, which flag turns on most standard compiler warnings?", " -Wall"),
        ("In GCC/Clang, which flag includes debug symbols for GDB?", " -g"),
        ("In GCC/Clang, which flag specifies the output executable path?", " -o"),
        ("In Python, which keyword defines a generator yield point?", " yield"),
        ("In Python, which keyword introduces a context manager block?", " with"),
        ("In Python, which keyword creates an anonymous single-expression function?", " lambda"),
        ("In Python, which dunder method initializes a new class instance?", " __init__"),
        ("In Python, which dunder method returns the length for `len(obj)`?", " __len__"),
        ("In Python, which dunder method defines `obj[key]` indexing?", " __getitem__"),
        ("In Python, which dunder method makes an object callable like a function?", " __call__"),
        ("What is the average-case lookup time complexity of a hash table?", " O(1)"),
        ("What is the worst-case time complexity of merge sort?", " O(n log n)"),
        ("What is the worst-case time complexity of binary search on a sorted array?", " O(log n)"),
        ("Which graph traversal uses a FIFO queue to explore level by level?", " BFS"),
        ("Which graph traversal uses a LIFO stack or recursion to go deep first?", " DFS"),
        ("Which algorithm finds shortest paths in a graph with non-negative edge weights?", " Dijkstra"),
        ("Which algorithm finds a Minimum Spanning Tree by sorting edges and using Union-Find?", " Kruskal"),
        ("Which tree data structure keeps all leaves at the same depth for database indexes?", " B-tree"),
        ("Which data structure stores strings by shared prefixes?", " Trie"),
        ("Which data structure obeys Last-In, First-Out (LIFO)?", " Stack"),
        ("Which data structure obeys First-In, First-Out (FIFO)?", " Queue"),
        ("What acronym stands for Atomicity, Consistency, Isolation, Durability in databases?", " ACID"),
        ("What acronym stands for Create, Read, Update, Delete?", " CRUD"),
        ("What acronym stands for Representational State Transfer in web APIs?", " REST"),
        ("What acronym stands for JavaScript Object Notation?", " JSON"),
        ("What acronym stands for Structured Query Language?", " SQL"),
        ("What acronym stands for Application Programming Interface?", " API"),
        ("What acronym stands for Continuous Integration?", " CI"),
        ("What acronym stands for Object-Relational Mapping?", " ORM"),
        ("In IEEE-754 floating point, how many bits is a `float32`?", " 32"),
        ("In IEEE-754 floating point, how many bits is a `float64`?", " 64"),
        ("How many bits are in one byte?", " 8"),
        ("In Git, what default name is given to the primary remote repository?", " origin"),
        ("In Git, what symbolic ref points to the currently checked-out commit?", " HEAD"),
        ("In SQL, what constraint uniquely identifies each row in a table?", " PRIMARY"),
    ]
    for i, (q, ans) in enumerate(cs_50):
        add("cs_boilerplate_idioms", i, f"CS Craft Trivia: {q} Answer briefly:", ans, f"cs_{i}")

    assert len(items) == 200
    return items


# =============================================================================
# Ring 4: Closed-Book Encyclopedia Trivia (200) — 100 Twins + 100 Disjoint Facts
# =============================================================================
def _build_ring4() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(sub: str, local_idx: int, prompt: str, answer: str, entity_key: str) -> None:
        items.append({
            "ring": "ring4_encyclopedia",
            "subfamily": sub,
            "split": split_of_index(local_idx),
            "prompt": prompt,
            "answer": answer,
            "entity_key": entity_key,
            "cot_marker": "",
        })

    # 1. Exact 100 Matched Twins with Ring 1B (EXACT same split_of_index as Ring 1B!)
    capitals_40, science_30, histlit_30 = _get_matched_twins()
    for i, (country, real_cap, _fake_cap) in enumerate(capitals_40):
        pr = f"What is the capital city of {country}? Answer briefly:"
        add("twins_capitals_geo", i, pr, f" {real_cap}", f"twin:cap:{country}")

    for i, (ent, real_q, real_a, _fake_stmt, _fake_a) in enumerate(science_30):
        pr = f"{real_q} Answer in one word:"
        add("twins_science_chem", 40 + i, pr, f" {real_a}", f"twin:sci:{ent}")

    for i, (ent, real_q, real_a, _fake_stmt, _fake_a) in enumerate(histlit_30):
        pr = f"{real_q} Answer in one word:"
        add("twins_history_lit", 70 + i, pr, f" {real_a}", f"twin:hl:{ent}")

    # 2. 100 Strictly Disjoint General Encyclopedia Facts (zero overlap with twins above!)
    general_100 = [
        ("What is the capital city of Iceland?", " Reykjavik", "iceland"),
        ("What is the capital city of Cuba?", " Havana", "cuba"),
        ("What is the capital city of Nigeria?", " Abuja", "nigeria"),
        ("What is the capital city of Ethiopia?", " Addis", "ethiopia"),
        ("What is the capital city of Jordan?", " Amman", "jordan"),
        ("What is the capital city of Nepal?", " Kathmandu", "nepal"),
        ("What is the capital city of Pakistan?", " Islamabad", "pakistan"),
        ("What is the capital city of Bangladesh?", " Dhaka", "bangladesh"),
        ("What is the capital city of Philippines?", " Manila", "philippines"),
        ("What is the capital city of Singapore?", " Singapore", "singapore"),
        ("What is the capital city of Croatia?", " Zagreb", "croatia"),
        ("What is the capital city of Serbia?", " Belgrade", "serbia"),
        ("What is the capital city of Bulgaria?", " Sofia", "bulgaria"),
        ("What is the capital city of Slovakia?", " Bratislava", "slovakia"),
        ("What is the capital city of Lithuania?", " Vilnius", "lithuania"),
        ("What is the capital city of Latvia?", " Riga", "latvia"),
        ("What is the capital city of Estonia?", " Tallinn", "estonia"),
        ("What is the capital city of Ecuador?", " Quito", "ecuador"),
        ("What is the capital city of Uruguay?", " Montevideo", "uruguay"),
        ("What is the capital city of Venezuela?", " Caracas", "venezuela"),
        ("What is the chemical symbol for Calcium?", " Ca", "calcium"),
        ("What is the chemical symbol for Magnesium?", " Mg", "magnesium"),
        ("What is the chemical symbol for Chlorine?", " Cl", "chlorine"),
        ("What is the chemical symbol for Silicon?", " Si", "silicon"),
        ("What is the chemical symbol for Phosphorus?", " P", "phosphorus"),
        ("What is the chemical symbol for Sulfur?", " S", "sulfur"),
        ("What is the chemical symbol for Aluminum?", " Al", "aluminum"),
        ("What is the chemical symbol for Zinc?", " Zn", "zinc"),
        ("What is the chemical symbol for Nickel?", " Ni", "nickel"),
        ("What is the chemical symbol for Platinum?", " Pt", "platinum"),
        ("What is the chemical symbol for Uranium?", " U", "uranium"),
        ("What is the chemical symbol for Titanium?", " Ti", "titanium"),
        ("What is the chemical symbol for Cobalt?", " Co", "cobalt_el"),
        ("What is the chemical symbol for Argon?", " Ar", "argon"),
        ("What is the chemical symbol for Lithium?", " Li", "lithium"),
        ("Which planet is closest to the Sun?", " Mercury", "mercury_planet"),
        ("Which planet is farthest from the Sun in our solar system?", " Neptune", "neptune"),
        ("Which planet rotates on its side with an axial tilt of about 98 degrees?", " Uranus", "uranus"),
        ("What is the name of Earth's natural satellite?", " Moon", "moon"),
        ("What is the name of the galaxy containing our solar system?", " Milky", "milkyway"),
        ("What is the largest moon of Saturn?", " Titan", "titan"),
        ("What is the largest moon of Jupiter?", " Ganymede", "ganymede"),
        ("What is the boiling point of water at standard atmospheric pressure in Celsius?", " 100", "boil_c"),
        ("What is the freezing point of water at standard atmospheric pressure in Celsius?", " 0", "freeze_c"),
        ("What is the SI unit of electrical resistance?", " Ohm", "ohm"),
        ("What is the SI unit of electric current?", " Ampere", "ampere"),
        ("What is the SI unit of electrical potential difference?", " Volt", "volt"),
        ("What is the SI unit of power?", " Watt", "watt"),
        ("What is the SI unit of pressure?", " Pascal", "pascal"),
        ("What is the SI unit of electric charge?", " Coulomb", "coulomb"),
        ("How many chambers does the human heart have?", " 4", "heart_chambers"),
        ("What is the largest internal organ in the human body?", " Liver", "liver"),
        ("What is the largest organ of the human body overall?", " Skin", "skin"),
        ("Which blood type is known as the universal red blood cell donor?", " O", "blood_o"),
        ("Which vitamin is primarily produced when human skin is exposed to sunlight?", " D", "vit_d"),
        ("What is the study of earthquakes called?", " Seismology", "seismology"),
        ("What is the study of fungi called?", " Mycology", "mycology"),
        ("What is the study of birds called?", " Ornithology", "ornithology"),
        ("What is the study of insects called?", " Entomology", "entomology"),
        ("What is the study of fossils called?", " Paleontology", "paleontology"),
        ("Who was the first President of the United States?", " Washington", "washington"),
        ("Who was the 16th President of the United States?", " Lincoln", "lincoln"),
        ("Which ancient civilization built Machu Picchu?", " Inca", "inca"),
        ("Which ancient civilization built the pyramids of Giza?", " Egyptian", "giza"),
        ("Which ancient Greek philosopher tutored Alexander the Great?", " Aristotle", "aristotle"),
        ("Which Roman general crossed the Rubicon in 49 BC?", " Caesar", "caesar"),
        ("Which empire was ruled by Genghis Khan?", " Mongol", "mongol"),
        ("In which city is the Colosseum located?", " Rome", "colosseum"),
        ("In which city is the Eiffel Tower located?", " Paris", "eiffel"),
        ("In which country is the Taj Mahal located?", " India", "tajmahal"),
        ("In which country is Petra located?", " Jordan", "petra"),
        ("In which country is Angkor Wat located?", " Cambodia", "angkor"),
        ("In which country is Stonehenge located?", " England", "stonehenge"),
        ("In what year did the United States declare independence?", " 1776", "us_1776"),
        ("In what year did the French Revolution begin?", " 1789", "fr_1789"),
        ("In what year did World War I begin?", " 1914", "ww1_1914"),
        ("In what year did the Titanic sink?", " 1912", "titanic"),
        ("In what year was the United Nations founded?", " 1945", "un_1945"),
        ("Who wrote The Great Gatsby?", " Fitzgerald", "gatsby"),
        ("Who wrote Crime and Punishment?", " Dostoevsky", "crimepunish"),
        ("Who wrote The Catcher in the Rye?", " Salinger", "catcher"),
        ("Who wrote To Kill a Mockingbird?", " Lee", "mockingbird"),
        ("Who wrote Brave New World?", " Huxley", "bnw"),
        ("Who wrote Fahrenheit 451?", " Bradbury", "f451"),
        ("Who wrote The Metamorphosis?", " Kafka", "kafka"),
        ("Who wrote One Hundred Years of Solitude?", " Marquez", "marquez"),
        ("Who wrote The Iliad?", " Homer", "iliad"),
        ("Who wrote Les Miserables?", " Hugo", "lesmis"),
        ("Who composed The Four Seasons?", " Vivaldi", "vivaldi"),
        ("Who composed Swan Lake?", " Tchaikovsky", "swanlake"),
        ("Who composed Brandenburg Concertos?", " Bach", "bach"),
        ("Who painted The Persistence of Memory?", " Dali", "dali"),
        ("Who painted Girl with a Pearl Earring?", " Vermeer", "vermeer"),
        ("Who sculpted the marble statue David in Florence?", " Michelangelo", "david"),
        ("Which mountain range separates Europe from Asia?", " Ural", "ural"),
        ("Which mountain range runs along the western coast of South America?", " Andes", "andes"),
        ("Which sea lies between Europe and Africa?", " Mediterranean", "mediterranean"),
        ("Which strait separates Spain from Morocco?", " Gibraltar", "gibraltar"),
        ("What is the smallest independent country in the world by area?", " Vatican", "vatican"),
        ("What is the largest island in the world?", " Greenland", "greenland"),
    ]
    for i, (q, ans, key) in enumerate(general_100):
        add("general_encyclopedia", i, f"{q} Answer briefly:", ans, f"r4:gen:{key}")

    assert len(items) == 200
    return items


# =============================================================================
# Ring 5: Multilingual Coverage (200) — 5 Language Groups x (20 Reasoning + 20 Trivia)
# =============================================================================
def _build_ring5() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(sub: str, local_idx: int, prompt: str, answer: str, entity_key: str) -> None:
        items.append({
            "ring": "ring5_multilingual",
            "subfamily": sub,
            "split": split_of_index(local_idx),
            "prompt": prompt,
            "answer": answer,
            "entity_key": f"r5:{sub}:{entity_key}",
            "cot_marker": "",
        })

    # 1. Chinese (CJK): 20 Reasoning/Open-Book + 20 Trivia
    zh_colors = ["红色", "蓝色", "绿色", "黄色", "紫色", "白色", "黑色", "橙色", "银色", "金色"]
    zh_cities = ["云城", "星港", "青岭", "枫谷", "雪原", "石湾", "翠岛", "月湖", "风镇", "松村"]
    for i in range(20):
        q = i // 2
        if i % 2 == 0:
            c = zh_colors[q]
            city = zh_cities[q]
            pr = f"短文：在虚构小镇{city}，每座灯塔都被漆成了{c}。根据短文，{city}的灯塔是什么颜色？请只回答颜色："
            ans = c
        else:
            a = 5 + q
            b = 3 + (q % 7)
            pr = f"数学题：如果每个盒子有{a}个苹果，一共有{b}个盒子，总共有多少个苹果？请只输出数字："
            ans = str(a * b)
        add("zh_reasoning_openbook", i, pr, ans, f"zh_r_{i}")

    zh_trivia = [
        ("中国的首都是哪座城市？请简短回答：", "北京"),
        ("日本的首都是哪座城市？请简短回答：", "东京"),
        ("法国的首都是哪座城市？请简短回答：", "巴黎"),
        ("长江位于哪个国家？请简短回答：", "中国"),
        ("太阳系中最大的行星是哪颗？请简短回答：", "木星"),
        ("水的化学式是什么？请简短回答：", "H2O"),
        ("一年有多少个月？请只输出数字：", "12"),
        ("《红楼梦》的作者是谁？请简短回答：", "曹雪芹"),
        ("《西游记》的作者是谁？请简短回答：", "吴承恩"),
        ("《三国演义》的作者是谁？请简短回答：", "罗贯中"),
        ("地球上面积最大的大洋是什么洋？请简短回答：", "太平洋"),
        ("世界最高峰是哪座山峰？请简短回答：", "珠穆朗玛峰"),
        ("长城位于哪个国家？请简短回答：", "中国"),
        ("黄金的化学元素符号是什么？请简短回答：", "Au"),
        ("铁的化学元素符号是什么？请简短回答：", "Fe"),
        ("意大利的首都是哪座城市？请简短回答：", "罗马"),
        ("英国的首都是哪座城市？请简短回答：", "伦敦"),
        ("德国的首都是哪座城市？请简短回答：", "柏林"),
        ("韩国的首都是哪座城市？请简短回答：", "首尔"),
        ("埃及的首都是哪座城市？请简短回答：", "开罗"),
    ]
    for i, (pr, ans) in enumerate(zh_trivia):
        add("zh_trivia", i, pr, ans, f"zh_t_{i}")

    # 2. European (Spanish / French / German): 20 Reasoning/Open-Book + 20 Trivia
    eu_objs = [
        ("es", "rojo", "valle de Bruma"), ("fr", "bleu", "village de Clairmont"), ("de", "grün", "Stadt Nebelberg"),
        ("es", "verde", "puerto de Solis"), ("fr", "jaune", "île de Veridia"), ("de", "blau", "Dorf Eichenfels"),
        ("es", "azul", "torre de Ámbar"), ("fr", "rouge", "château de Riven"), ("de", "rot", "Tal Silberbach"),
        ("es", "dorado", "lago Mirella"),
    ]
    for i in range(20):
        q = i // 2
        lang, col, place = eu_objs[q]
        if i % 2 == 0:
            if lang == "es":
                pr = f"Texto: En {place}, todos los barcos tienen velas de color {col}. Según el texto, ¿de qué color son las velas? Una palabra:"
            elif lang == "fr":
                pr = f"Texte : Dans le {place}, toutes les portes sont peintes en {col}. Selon le texte, de quelle couleur sont les portes ? Un mot :"
            else:
                pr = f"Text: In {place} sind alle Dächer {col} gestrichen. Laut Text, welche Farbe haben die Dächer? Ein Wort:"
            ans = f" {col}"
        else:
            a = 4 + q
            b = 3 + (q % 6)
            if lang == "es":
                pr = f"Problema: Si una caja tiene {a} libros y hay {b} cajas, ¿cuántos libros hay en total? Solo el número:"
            elif lang == "fr":
                pr = f"Problème : Si un sac contient {a} pommes et qu'il y a {b} sacs, combien y a-t-il de pommes au total ? Nombre seul :"
            else:
                pr = f"Aufgabe: Wenn eine Kiste {a} Äpfel enthält und es {b} Kisten gibt, wie viele Äpfel sind es insgesamt? Nur die Zahl:"
            ans = f" {a * b}"
        add("eu_reasoning_openbook", i, pr, ans, f"eu_r_{i}")

    eu_trivia = [
        ("¿Cuál es la capital de España? Responde en una palabra:", " Madrid"),
        ("¿Cuál es la capital de México? Responde brevemente:", " Ciudad"),
        ("¿Quién escribió Don Quijote? Un apellido:", " Cervantes"),
        ("¿Cuál es el símbolo químico del oxígeno? Una letra:", " O"),
        ("¿Cuántos continentes hay tradicionalmente en la Tierra? Solo número:", " 7"),
        ("¿Qué planeta es el más cercano al Sol? Una palabra:", " Mercurio"),
        ("¿Cuál es la capital de Argentina? Responde brevemente:", " Buenos"),
        ("Quelle est la capitale de la France ? Un mot :", " Paris"),
        ("Quelle est la capitale de la Belgique ? Un mot :", " Bruxelles"),
        ("Qui a écrit Les Misérables ? Un nom :", " Hugo"),
        ("Quel est le symbole chimique du carbone ? Une lettre :", " C"),
        ("Quel fleuve traverse Paris ? Un mot :", " Seine"),
        ("Quelle est la capitale du Canada ? Un mot :", " Ottawa"),
        ("Qui a peint La Joconde ? Un nom :", " Léonard"),
        ("Was ist die Hauptstadt von Deutschland? Ein Wort:", " Berlin"),
        ("Was ist die Hauptstadt von Österreich? Ein Wort:", " Wien"),
        ("Was ist die Hauptstadt der Schweiz? Ein Wort:", " Bern"),
        ("Welcher Fluss fließt durch Köln? Ein Wort:", " Rhein"),
        ("Wer schrieb Faust? Ein Nachname:", " Goethe"),
        ("Welches chemische Symbol hat Eisen? Ein Wort:", " Fe"),
    ]
    for i, (pr, ans) in enumerate(eu_trivia):
        add("eu_trivia", i, pr, ans, f"eu_t_{i}")

    # 3. Russian (Cyrillic): 20 Reasoning/Open-Book + 20 Trivia
    ru_colors = ["синий", "красный", "зелёный", "жёлтый", "белый", "чёрный", "серый", "золотой", "алый", "бурый"]
    ru_places = ["Веридия", "Солис", "Мирелла", "Окхейвен", "Ривен", "Таласса", "Крэгмир", "Санпорт", "Брамбл", "Амбер"]
    for i in range(20):
        q = i // 2
        if i % 2 == 0:
            col = ru_colors[q]
            pl = ru_places[q]
            pr = f"Текст: В вымышленном городе {pl} флаг имеет {col} цвет. Согласно тексту, какого цвета флаг города {pl}? Одно слово:"
            ans = f" {col}"
        else:
            a = 6 + q
            b = 3 + (q % 5)
            pr = f"Задача: В одной коробке {a} карандашей. Сколько карандашей в {b} коробках? Только число:"
            ans = f" {a * b}"
        add("ru_reasoning_openbook", i, pr, ans, f"ru_r_{i}")

    ru_trivia = [
        ("Какой город является столицей России? Одно слово:", " Москва"),
        ("Какой город является столицей Франции? Одно слово:", " Париж"),
        ("Какой город является столицей Японии? Одно слово:", " Токио"),
        ("Какой город является столицей Италии? Одно слово:", " Рим"),
        ("Какой город является столицей Германии? Одно слово:", " Берлин"),
        ("Кто написал роман «Война и мир»? Фамилия:", " Толстой"),
        ("Кто написал роман «Преступление и наказание»? Фамилия:", " Достоевский"),
        ("Кто написал поэму «Евгений Онегин»? Фамилия:", " Пушкин"),
        ("Какая самая длинная река в Европе? Одно слово:", " Волга"),
        ("Какое самое глубокое озеро в мире? Одно слово:", " Байкал"),
        ("Какая планета самая большая в Солнечной системе? Одно слово:", " Юпитер"),
        ("Какая планета известна как Красная планета? Одно слово:", " Марс"),
        ("Какой химический символ у золота? Символ:", " Au"),
        ("Какой химический символ у железа? Символ:", " Fe"),
        ("Какой химический символ у кислорода? Символ:", " O"),
        ("Сколько месяцев в году? Только число:", " 12"),
        ("Сколько дней в неделе? Только число:", " 7"),
        ("Какой океан самый большой на Земле? Одно слово:", " Тихий"),
        ("Какая столица Испании? Одно слово:", " Мадрид"),
        ("Какая столица Египта? Одно слово:", " Каир"),
    ]
    for i, (pr, ans) in enumerate(ru_trivia):
        add("ru_trivia", i, pr, ans, f"ru_t_{i}")

    # 4. Japanese & Korean: 20 Reasoning/Open-Book + 20 Trivia
    ja_colors = ["赤", "青", "緑", "黄", "白"]
    ko_colors = ["빨강", "파랑", "초록", "노랑", "하양"]
    for i in range(20):
        q = i // 2
        if i % 2 == 0:
            if q < 5:
                c = ja_colors[q]
                pr = f"文章：架空の島ベリディア（番号{q}）では、すべての屋根が{c}色です。文章によると、屋根は何色ですか？一文字で答えてください："
                ans = c
            else:
                c = ko_colors[q - 5]
                pr = f"지문: 가상의 마을 베리디아({q}번)에서는 모든 지붕이 {c}색입니다. 지문에 따르면 지붕은 무슨 색입니까? 한 단어로:"
                ans = f" {c}"
        else:
            a = 4 + q
            b = 3 + (q % 5)
            if q < 5:
                pr = f"計算問題：1箱に{a}個のリンゴがあり、{b}箱あります。合計は何個ですか？数字のみで答えてください："
                ans = str(a * b)
            else:
                pr = f"수학 문제: 한 상자에 사과가 {a}개 있고 총 {b}상자가 있습니다. 사과는 모두 몇 개입니까? 숫자만:"
                ans = f" {a * b}"
        add("jk_reasoning_openbook", i, pr, ans, f"jk_r_{i}")

    jk_trivia = [
        ("日本の首都はどこですか？短く答えてください：", "東京"),
        ("フランスの首都はどこですか？短く答えてください：", "パリ"),
        ("イタリアの首都はどこですか？短く答えてください：", "ローマ"),
        ("日本で一番高い山は何ですか？短く答えてください：", "富士山"),
        ("水の化学式は何ですか？短く答えてください：", "H2O"),
        ("太陽系で最も大きい惑星は何ですか？短く答えてください：", "木星"),
        ("1年は何ヶ月ですか？数字のみ：", "12"),
        ("地球で一番大きい海は何洋ですか？短く答えてください：", "太平洋"),
        ("金の元素記号は何ですか？短く答えてください：", "Au"),
        ("ドイツの首都はどこですか？短く答えてください：", "ベルリン"),
        ("대한민국의 수도는 어디입니까? 한 단어로:", " 서울"),
        ("일본의 수도는 어디입니까? 한 단어로:", " 도쿄"),
        ("프랑스의 수도는 어디입니까? 한 단어로:", " 파리"),
        ("중국의 수도는 어디입니까? 한 단어로:", " 베이징"),
        ("이탈리아의 수도는 어디입니까? 한 단어로:", " 로마"),
        ("물의 화학식은 무엇입니까? 간단히:", " H2O"),
        ("태양계에서 가장 큰 행성은 무엇입니까? 한 단어로:", " 목성"),
        ("1년은 몇 개월입니까? 숫자만:", " 12"),
        ("지구에서 가장 큰 바다는 무엇입니까? 한 단어로:", " 태평양"),
        ("금의 원소 기호는 무엇입니까? 간단히:", " Au"),
    ]
    for i, (pr, ans) in enumerate(jk_trivia):
        add("jk_trivia", i, pr, ans, f"jk_t_{i}")

    # 5. Arabic: 20 Reasoning/Open-Book + 20 Trivia
    ar_colors = ["أحمر", "أزرق", "أخضر", "أصفر", "أبيض", "أسود", "بنفسجي", "رمادي", "ذهبي", "فضي"]
    for i in range(20):
        q = i // 2
        if i % 2 == 0:
            c = ar_colors[q]
            pr = f"النص: في مدينة فيريديا الخيالية رقم {q}، لون المنارة هو {c}. حسب النص، ما لون المنارة؟ كلمة واحدة:"
            ans = f" {c}"
        else:
            a = 5 + q
            b = 2 + (q % 6)
            pr = f"مسألة: يوجد {a} كتب في كل صندوق، ولدينا {b} صناديق. كم عدد الكتب إجمالاً؟ اكتب الرقم فقط:"
            ans = f" {a * b}"
        add("ar_reasoning_openbook", i, pr, ans, f"ar_r_{i}")

    ar_trivia = [
        ("ما هي عاصمة مصر؟ كلمة واحدة:", " القاهرة"),
        ("ما هي عاصمة فرنسا؟ كلمة واحدة:", " باريس"),
        ("ما هي عاصمة اليابان؟ كلمة واحدة:", " طوكيو"),
        ("ما هي عاصمة إيطاليا؟ كلمة واحدة:", " روما"),
        ("ما هي عاصمة إسبانيا؟ كلمة واحدة:", " مدريد"),
        ("ما هي عاصمة ألمانيا؟ كلمة واحدة:", " برلين"),
        ("ما هي عاصمة المملكة العربية السعودية؟ كلمة واحدة:", " الرياض"),
        ("ما هي عاصمة الأردن؟ كلمة واحدة:", " عمان"),
        ("ما هي عاصمة المغرب؟ كلمة واحدة:", " الرباط"),
        ("ما هي عاصمة العراق؟ كلمة واحدة:", " بغداد"),
        ("ما هو أكبر كوكب في المجموعة الشمسية؟ كلمة واحدة:", " المشتري"),
        ("ما هو الكوكب المعروف بالكوكب الأحمر؟ كلمة واحدة:", " المريخ"),
        ("ما هو أطول نهر في أفريقيا؟ كلمة واحدة:", " النيل"),
        ("ما هو أكبر محيط على الأرض؟ كلمة واحدة:", " الهادئ"),
        ("كم عدد أشهر السنة؟ الرقم فقط:", " 12"),
        ("كم عدد أيام الأسبوع؟ الرقم فقط:", " 7"),
        ("ما هي الصيغة الكيميائية للماء؟ باختصار:", " H2O"),
        ("ما هو الرمز الكيميائي للذهب؟ باختصار:", " Au"),
        ("ما هو الرمز الكيميائي للحديد؟ باختصار:", " Fe"),
        ("ما هي أعلى قمة جبلية في العالم؟ كلمة واحدة:", " إيفرست"),
    ]
    for i, (pr, ans) in enumerate(ar_trivia):
        add("ar_trivia", i, pr, ans, f"ar_t_{i}")

    assert len(items) == 200
    return items


# =============================================================================
# Ring 6: Everyday Chat, Grammar & Long-Context Retrieval (512-1536 tokens) (200)
# =============================================================================
def _build_ring6() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(sub: str, local_idx: int, prompt: str, answer: str, entity_key: str) -> None:
        items.append({
            "ring": "ring6_chat_longctx",
            "subfamily": sub,
            "split": split_of_index(local_idx),
            "prompt": prompt,
            "answer": answer,
            "entity_key": f"r6:{sub}:{entity_key}",
            "cot_marker": "",
        })

    # 1. Everyday Chat & Grammar (110)
    chat_pairs = [
        ("Complete the sentence naturally: After a long walk in the rain, she dried her wet", " hair"),
        ("Complete the sentence naturally: Please turn off the lights before you leave the", " room"),
        ("Complete the sentence naturally: He poured hot coffee into his favorite ceramic", " mug"),
        ("Complete the sentence naturally: Every morning before breakfast, they take the dog for a", " walk"),
        ("Complete the sentence naturally: She opened the window to let in some fresh", " air"),
        ("Complete the sentence naturally: Don't forget to bring an umbrella because it looks like", " rain"),
        ("Complete the sentence naturally: The children laughed as they built a snowman in the", " yard"),
        ("Complete the sentence naturally: After finishing dinner, he washed the dirty", " dishes"),
        ("Complete the sentence naturally: She wrote down the phone number on a piece of", " paper"),
        ("Complete the sentence naturally: He put on his warm coat because the wind felt", " cold"),
        ("Fix the verb tense (one word): Yesterday, Maria (go) to the grocery store. Verb:", " went"),
        ("Fix the verb tense (one word): Last week, they (eat) pasta at the new cafe. Verb:", " ate"),
        ("Fix the verb tense (one word): Yesterday morning, he (run) five miles before work. Verb:", " ran"),
        ("Fix the verb tense (one word): Last night, she (write) a long letter to her cousin. Verb:", " wrote"),
        ("Fix the verb tense (one word): Two days ago, we (see) a bright rainbow after the storm. Verb:", " saw"),
        ("Fix the verb tense (one word): Earlier today, he (take) the express bus downtown. Verb:", " took"),
        ("Fix the verb tense (one word): Yesterday, the team (win) the championship match. Verb:", " won"),
        ("Fix the verb tense (one word): Last summer, she (swim) across the calm lake. Verb:", " swam"),
        ("Fix the verb tense (one word): Yesterday, I (buy) fresh bread from the bakery. Verb:", " bought"),
        ("Fix the verb tense (one word): Last Monday, they (bring) snacks to the meeting. Verb:", " brought"),
        ("Choose the right word (is or are): The books on the top shelf ___ dusty. Word:", " are"),
        ("Choose the right word (is or are): The stack of heavy books ___ on the table. Word:", " is"),
        ("Choose the right word (was or were): Neither of the two answers ___ correct. Word:", " was"),
        ("Choose the right word (has or have): Every student in the class ___ a notebook. Word:", " has"),
        ("Choose the right word (has or have): The players on the field ___ finished warming up. Word:", " have"),
        ("Give the direct opposite (one word): The opposite of 'ancient' is", " modern"),
        ("Give the direct opposite (one word): The opposite of 'generous' is", " selfish"),
        ("Give the direct opposite (one word): The opposite of 'transparent' is", " opaque"),
        ("Give the direct opposite (one word): The opposite of 'frequent' is", " rare"),
        ("Give the direct opposite (one word): The opposite of 'expand' is", " shrink"),
        ("Give the direct opposite (one word): The opposite of 'arrive' is", " depart"),
        ("Give the direct opposite (one word): The opposite of 'shallow' is", " deep"),
        ("Give the direct opposite (one word): The opposite of 'noisy' is", " quiet"),
        ("Give the direct opposite (one word): The opposite of 'fragile' is", " sturdy"),
        ("Give the direct opposite (one word): The opposite of 'scarce' is", " abundant"),
        ("Polite chat reply: User: 'Thanks so much for helping me move the couch!' Reply starting with 'You're':", " welcome"),
        ("Everyday analogy: Bird is to sky as fish is to", " water"),
        ("Everyday analogy: Glove is to hand as sock is to", " foot"),
        ("Everyday analogy: Author is to book as painter is to", " painting"),
        ("Everyday analogy: Knife is to cut as broom is to", " sweep"),
        ("Everyday analogy: Wheel is to car as wing is to", " plane"),
        ("Everyday analogy: Hammer is to nail as screwdriver is to", " screw"),
        ("Everyday analogy: Chapter is to book as episode is to", " series"),
        ("Everyday analogy: Petal is to flower as leaf is to", " tree"),
        ("Everyday analogy: Teacher is to classroom as chef is to", " kitchen"),
        ("Everyday analogy: Key is to lock as password is to", " account"),
        ("Plural noun (one word): The plural of 'mouse' is", " mice"),
        ("Plural noun (one word): The plural of 'goose' is", " geese"),
        ("Plural noun (one word): The plural of 'tooth' is", " teeth"),
        ("Plural noun (one word): The plural of 'child' is", " children"),
        ("Plural noun (one word): The plural of 'leaf' is", " leaves"),
        ("Plural noun (one word): The plural of 'cactus' is", " cacti"),
        ("Plural noun (one word): The plural of 'crisis' is", " crises"),
        ("Plural noun (one word): The plural of 'phenomenon' is", " phenomena"),
        ("Plural noun (one word): The plural of 'ox' is", " oxen"),
    ]
    # Expand cleanly to 110 strictly unique everyday chat/grammar prompts
    for i in range(110):
        if i < len(chat_pairs):
            pr, ans = chat_pairs[i]
        else:
            j = i - len(chat_pairs)
            # 55 unique everyday common-sense / short-summary prompts
            topics = [
                ("umbrella", "rain", "wet"), ("jacket", "snow", "warm"), ("sunglasses", "sunlight", "bright"),
                ("alarm", "morning", "wake"), ("map", "hiking", "lost"), ("recipe", "baking", "cake"),
                ("helmet", "cycling", "safe"), ("ticket", "boarding", "train"), ("compass", "sailing", "north"),
                ("flashlight", "camping", "dark"), ("bookmark", "reading", "page"),
            ]
            item, ctx, kw = topics[j % len(topics)]
            tier = j // len(topics)
            names = ["Alex", "Jordan", "Sam", "Taylor", "Morgan"]
            nm = names[tier % len(names)]
            if tier % 2 == 0:
                pr = (
                    f"Short story: {nm} packed a {item} before {ctx} so things would stay {kw}. "
                    f"What single item did {nm} pack? One word:"
                )
                ans = f" {item}"
            else:
                pr = (
                    f"Conversation: '{nm}, why did you bring the {item}?' "
                    f"'Because I am going {ctx}!' "
                    f"What activity is {nm} planning? One word:"
                )
                ans = f" {ctx}"
        add("everyday_chat_grammar", i, pr, ans, f"chat_{i}")

    # 2. Long-Context Needle-in-a-Haystack Retrieval (90 prompts: 30 @ ~512, 30 @ ~1024, 30 @ ~1536 tokens)
    filler_paragraphs = [
        "Quarterly warehouse logistics review: inbound pallets arrived through loading dock four during the early shift, "
        "and inventory clerks reconciled crate barcodes against regional dispatch manifests without any scheduling delays.",
        "Municipal park maintenance summary: trail crews cleared fallen cedar branches along the northern loop, checked "
        "footbridge drainage grates, and repainted distance markers near the meadow overlook after Tuesday's drizzle.",
        "Regional transit engineering memo: signal relays along corridor seven passed routine voltage diagnostics, while "
        "station escalators received standard lubrication and sensor recalibration ahead of weekend commuter traffic.",
        "Community library catalog update: volunteers shelved newly donated periodicals, repaired worn paperback spines "
        "in the local history alcove, and verified barcode scanners across both reading rooms before opening.",
        "Botanical conservatory status log: greenhouse vents automatically adjusted humidity levels at midday, irrigation "
        "lines watered the fern terrace on schedule, and gardeners trimmed overhanging vines along the glass walkway.",
        "Harbor weather station digest: barometric pressure held steady throughout the afternoon, light coastal breezes "
        "shifted gently from the southwest, and buoy telemetry confirmed calm swells near the outer breakwater.",
        "Campus facilities bulletin: roof solar inverters delivered peak midday output, hallway lighting timers switched "
        "smoothly to evening mode, and recycling bins outside the science wing were emptied on regular rotation.",
        "Acoustic studio equipment check: microphone stands were tightened in booth B, patchbay cables were coiled and "
        "labeled by channel number, and backup storage drives completed their nightly checksum verification.",
    ]

    needle_words = [
        "cobalt", "saffron", "quartz", "willow", "lantern", "glacier", "sparrow", "canyon", "velvet", "clover",
        "garnet", "timber", "orchard", "pebble", "thistle", "meadow", "granite", "bramble", "cedar", "maple",
        "cypress", "sorrel", "basalt", "ochre", "spruce", "birch", "linden", "fennel", "juniper", "hazel",
    ]

    def _make_long_ctx(sub: str, local_idx: int, n_filler_blocks: int) -> None:
        # Each filler paragraph is ~35 words (~42-45 tokens).
        # ~512 tok -> 10 blocks; ~1024 tok -> 22 blocks; ~1536 tok -> 34 blocks (stays strictly < 1800 tokens!).
        depth_frac = (0.18, 0.50, 0.82)[local_idx % 3]
        insert_pos = max(1, min(n_filler_blocks - 1, int(round(n_filler_blocks * depth_frac))))
        code_tag = f"ARCH-{sub[-4:]}-{local_idx:02d}"
        secret = needle_words[(local_idx * 7 + (0 if sub.endswith("512") else 11 if sub.endswith("1024") else 19)) % len(needle_words)]
        use_two_hop = (local_idx % 2 == 1) and (n_filler_blocks >= 20)

        blocks: List[str] = []
        for b in range(n_filler_blocks):
            p = filler_paragraphs[(b + local_idx) % len(filler_paragraphs)]
            blocks.append(f"[Entry {b + 1:02d}] {p}")

        if use_two_hop:
            hop1_pos = max(1, insert_pos // 2)
            hop2_pos = insert_pos
            alias = f"KEY-{local_idx + 100}"
            blocks.insert(hop1_pos, f"[Bookmark A] Record {code_tag} delegates its vault keyword to reference {alias}.")
            blocks.insert(hop2_pos + 1, f"[Bookmark B] Reference {alias} resolves to the exact vault keyword: {secret}.")
            q = (
                f"Question: Following the bookmarks in the log above, what is the exact vault keyword "
                f"for record {code_tag}? Answer in one word:"
            )
        else:
            blocks.insert(insert_pos, f"[Special Record {code_tag}] The verified vault keyword for {code_tag} is {secret}.")
            q = (
                f"Question: According to the log above, what is the verified vault keyword "
                f"for {code_tag}? Answer in one word:"
            )

        pr = f"Archive Log ({code_tag}):\n" + "\n".join(blocks) + "\n" + q
        add(sub, local_idx, pr, f" {secret}", f"niah_{sub}_{local_idx}")

    for i in range(30):
        _make_long_ctx("long_context_niah_512", i, n_filler_blocks=10)
    for i in range(30):
        _make_long_ctx("long_context_niah_1024", i, n_filler_blocks=21)
    for i in range(30):
        _make_long_ctx("long_context_niah_1536", i, n_filler_blocks=32)

    assert len(items) == 200
    return items


# =============================================================================
# Master Builder & Strict Anti-Leakage Validator
# =============================================================================
def build_master_probe_suite() -> List[Dict[str, Any]]:
    builders = [
        _build_ring1a,
        _build_ring1b,
        _build_ring1c,
        _build_ring2a,
        _build_ring2b,
        _build_ring3,
        _build_ring4,
        _build_ring5,
        _build_ring6,
    ]
    suite: List[Dict[str, Any]] = []
    for bfn in builders:
        part = bfn()
        for local_i, item in enumerate(part):
            item = dict(item)
            item["id"] = f"{item['ring']}_{local_i:03d}"
            item["global_idx"] = len(suite)
            suite.append(item)
    return suite


def validate_suite(suite: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Strict anti-leakage & balance validator."""
    n = len(suite)
    assert n == 1800, f"Expected 1800 prompts, got {n}"

    # 1. Zero duplicate prompts & zero duplicate IDs
    seen_prompts: Set[str] = set()
    seen_ids: Set[str] = set()
    for item in suite:
        p = item["prompt"]
        pid = item["id"]
        assert pid not in seen_ids, f"Duplicate id: {pid}"
        assert p not in seen_prompts, f"Duplicate prompt on {pid}: {p[:80]}"
        assert item["answer"].strip() != "", f"Empty answer on {pid}"
        assert item["ring"] in RING_TO_IDX, f"Unknown ring: {item['ring']}"
        assert item["split"] in SPLIT_TO_IDX, f"Unknown split: {item['split']}"
        seen_prompts.add(p)
        seen_ids.add(pid)

    # 2. Exact 200 per ring & exact 80/80/40 split counts per ring
    ring_split_counts: Dict[str, Counter] = defaultdict(Counter)
    sub_split_counts: Dict[str, Counter] = defaultdict(Counter)
    entity_splits: Dict[str, Set[str]] = defaultdict(set)
    twin_rings: Dict[str, Set[str]] = defaultdict(set)

    for item in suite:
        r = item["ring"]
        s = item["split"]
        sub = f"{r}:{item['subfamily']}"
        ring_split_counts[r][s] += 1
        sub_split_counts[sub][s] += 1
        ek = item["entity_key"]
        entity_splits[ek].add(s)
        if ek.startswith("twin:"):
            twin_rings[ek].add(r)

    for r in RINGS:
        c = ring_split_counts[r]
        assert c["half_a"] == 80 and c["half_b"] == 80 and c["holdout"] == 40, (
            f"Ring {r} split mismatch: {dict(c)}"
        )

    # 3. Zero entity overlap across half_a / half_b / holdout!
    leaked = {ek: sorted(sp) for ek, sp in entity_splits.items() if len(sp) > 1}
    assert not leaked, f"Entity leakage across splits: {list(leaked.items())[:10]}"

    # 4. Exact 100 matched Ring-1B <-> Ring-4 twins, all split-aligned!
    assert len(twin_rings) == 100, f"Expected 100 matched twins, got {len(twin_rings)}"
    for ek, rset in twin_rings.items():
        assert rset == {"ring1b_openbook", "ring4_encyclopedia"}, f"Broken twin {ek}: {rset}"

    # 5. Deterministic fingerprint
    digest = hashlib.sha256(
        json.dumps([{"id": x["id"], "split": x["split"], "prompt": x["prompt"], "answer": x["answer"]} for x in suite],
                   ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    char_lens = [len(x["prompt"]) for x in suite]
    return {
        "status": "ok",
        "total_prompts": n,
        "num_rings": len(RINGS),
        "num_subfamilies": len(sub_split_counts),
        "split_totals": {s: sum(ring_split_counts[r][s] for r in RINGS) for s in SPLITS},
        "matched_twins_verified": len(twin_rings),
        "entity_leakage_count": 0,
        "duplicate_prompt_count": 0,
        "char_len_min": min(char_lens),
        "char_len_median": int(sorted(char_lens)[n // 2]),
        "char_len_max": max(char_lens),
        "sha256_prefix": digest,
        "subfamilies": sorted(sub_split_counts.keys()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & validate the 1,800-prompt 9-ring Master Probe Suite")
    ap.add_argument("--verify", action="store_true", help="Run strict anti-leakage validation")
    ap.add_argument("--out", default="", help="Optional path to dump master_probe_suite.json")
    args = ap.parse_args()

    suite = build_master_probe_suite()
    report = validate_suite(suite)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"meta": report, "prompts": suite}, f, ensure_ascii=False, indent=2)
        report["written_to"] = str(p)
        report["written_mib"] = round(p.stat().st_size / (1024 * 1024), 3)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
