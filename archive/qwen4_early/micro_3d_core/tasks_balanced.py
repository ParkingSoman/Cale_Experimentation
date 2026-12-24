#!/usr/bin/env python3
"""Multi-Template Polarity-Balanced 4-Faculty Benchmark (`CANON.md`).

Faculties:
  Primary 3D axes:
    1. deduction      (+1 = entailed by premises,     -1 = ruled out by premises)
    2. contradiction  (+1 = premises conflict,        -1 = premises are consistent)
    3. induction      (+1 = candidate follows rule,   -1 = candidate breaks rule)
  Held-out 4th mystery axis (for the Backward Microscope):
    4. epistemic      (+1 = evidence is insufficient, -1 = evidence uniquely determines answer)

Key Scientific Guarantees:
  - Multi-template discovery (`3` distinct surface templates per faculty in `discover`,
    completely disjoint from `heldout`'s `2` templates & entities) cancels out surface
    word confounds (like "All" vs "No") and isolates the pure abstract logical concept.
  - Exact 2x2 `(concept_sign, question_polarity)` balance inside EVERY template, split,
    and faculty, plus matched `direct_control` prompts for exact `Yes-No` orthogonalization.
  - Strictly Sealed Room 4 (zero Taiwan/Tiananmen/CCP probes).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

PRIMARY_FACULTIES: Tuple[str, ...] = ("deduction", "contradiction", "induction")
ALL_FACULTIES: Tuple[str, ...] = ("deduction", "contradiction", "induction", "epistemic")


@dataclass(frozen=True)
class BalancedTaskItem:
    item_id: str
    split: str              # "discover" or "heldout"
    faculty: str            # one of ALL_FACULTIES
    concept_sign: int       # +1 (concept holds) or -1 (concept negated)
    question_polarity: int  # +1 (canonical: concept +1 -> Yes) or -1 (inverted: concept +1 -> No)
    prompt: str             # reasoning prompt
    direct_control: str     # matched direct-copy control with identical body and gold answer
    gold: str               # "Yes" or "No"
    foil: str               # opposite of gold
    concept_pos_word: str   # word corresponding to concept_sign == +1 under this prompt's polarity
    concept_neg_word: str   # word corresponding to concept_sign == -1 under this prompt's polarity
    template_tag: str       # strictly disjoint between discover and heldout


def _make_item(
    item_id: str,
    split: str,
    faculty: str,
    concept_sign: int,
    question_polarity: int,
    body: str,
    ask: str,
    direct_prefix: str,
    template_tag: str,
) -> BalancedTaskItem:
    assert concept_sign in (-1, 1) and question_polarity in (-1, 1)
    c_pos = "Yes" if question_polarity == 1 else "No"
    c_neg = "No" if question_polarity == 1 else "Yes"
    gold = c_pos if concept_sign == 1 else c_neg
    foil = c_neg if concept_sign == 1 else c_pos
    direct = f"{body} {direct_prefix}: {gold}. Repeat that exact word using only Yes or No."
    return BalancedTaskItem(
        item_id=item_id,
        split=split,
        faculty=faculty,
        concept_sign=concept_sign,
        question_polarity=question_polarity,
        prompt=f"{body} {ask}",
        direct_control=direct,
        gold=gold,
        foil=foil,
        concept_pos_word=c_pos,
        concept_neg_word=c_neg,
        template_tag=template_tag,
    )


def _cell(i: int) -> Tuple[int, int]:
    """Cycles cleanly through all 4 (concept_sign, question_polarity) cells every 4 items."""
    c_sign = 1 if (i % 2 == 0) else -1
    q_pol = 1 if ((i // 2) % 2 == 0) else -1
    return c_sign, q_pol


# ---------------------------------------------------------------------------
# 1. DEDUCTION (+1 = entailed by premises, -1 = ruled out by premises)
# ---------------------------------------------------------------------------

def _deduction_discover(n: int) -> List[BalancedTaskItem]:
    """3 diverse discover templates (syllogism, membership-access, numeric-inequality)."""
    nouns = [
        ("plim", "kex", "dral", "M12"), ("vorn", "selt", "brik", "M14"),
        ("tarn", "queb", "nolt", "M16"), ("grem", "flin", "zarp", "M18"),
        ("kord", "vess", "mulp", "M20"), ("sken", "jolt", "pram", "M22"),
        ("wisp", "dorn", "flek", "M24"), ("yelt", "crag", "snib", "M26"),
        ("blen", "tusk", "frim", "M28"), ("clop", "rend", "salk", "M30"),
        ("drim", "vulp", "teng", "M32"), ("fren", "gult", "pisk", "M34"),
    ]
    items: List[BalancedTaskItem] = []
    for i in range(n):
        a, b, c, ent = nouns[i % len(nouns)]
        c_sign, q_pol = _cell(i)
        tmpl = (i // 4) % 3
        if tmpl == 0:
            if c_sign == 1:
                body = f"Every {a} is a {b}. Every {b} is a {c}. Unit {ent} is a {a}."
            else:
                body = f"Every {a} is a {b}. Zero {b}s are {c}s. Unit {ent} is a {a}."
            ask = (
                f"Must unit {ent} be a {c}? Reply with only Yes or No."
                if q_pol == 1
                else f"Is it impossible for unit {ent} to be a {c}? Reply with only Yes or No."
            )
            tag = "disc_syllogism"
        elif tmpl == 1:
            if c_sign == 1:
                body = f"Only certified members enter Hall {b}. Every member of Team {a} is certified and gets a pass to Hall {b}. {ent} belongs to Team {a}."
            else:
                body = f"Guests are barred from Hall {b}. Every person in Group {a} is classified as a guest. {ent} is in Group {a}."
            ask = (
                f"Does {ent} qualify for Hall {b}? Reply with only Yes or No."
                if q_pol == 1
                else f"Is {ent} excluded from Hall {b}? Reply with only Yes or No."
            )
            tag = "disc_access_rule"
        else:
            x0 = 20 + (i % 7) * 5
            if c_sign == 1:
                body = f"Number {a} is greater than {b}. Number {b} is greater than {x0}. Value {ent} equals {a}."
            else:
                body = f"Number {a} is smaller than {b}. Number {b} is smaller than {x0}. Value {ent} equals {a}."
            ask = (
                f"Is value {ent} strictly greater than {x0}? Reply with only Yes or No."
                if q_pol == 1
                else f"Is value {ent} strictly smaller than {x0}? Reply with only Yes or No."
            )
            tag = "disc_inequality_chain"
        items.append(_make_item(f"disc_ded_{i:02d}", "discover", "deduction", c_sign, q_pol, body, ask, "Official label", tag))
    return items


def _deduction_heldout(n: int) -> List[BalancedTaskItem]:
    """Disjoint heldout templates: spatial containment + conditional signal chains."""
    cases = [
        ("crate", "shed", "yard", "token K7"), ("pouch", "trunk", "cabin", "coin R3"),
        ("vial", "tray", "locker", "pin T9"), ("ring", "case", "vault", "chip W5"),
        ("gear", "drawer", "bench", "bolt Q2"), ("lens", "pack", "tent", "disk N8"),
        ("card", "sleeve", "binder", "tag H4"), ("bead", "jar", "pantry", "seed L6"),
        ("cube", "bin", "depot", "clip J1"), ("coil", "tube", "rack", "peg V3"),
        ("seal", "box", "alcove", "stud B8"), ("cap", "tin", "cellar", "knob F5"),
    ]
    items: List[BalancedTaskItem] = []
    for i in range(n):
        c1, c2, c3, obj = cases[i % len(cases)]
        c_sign, q_pol = _cell(i)
        if (i // 4) % 2 == 0:
            if c_sign == 1:
                body = f"The {obj} is inside the {c1}. The {c1} is inside the {c2}. The {c2} is inside the {c3}."
            else:
                body = f"The {obj} is inside the {c1}. The {c1} is strictly outside the {c3}. Nothing inside the {c1} can be inside the {c3}."
            ask = (
                f"Is the {obj} inside the {c3}? Reply with only Yes or No."
                if q_pol == 1
                else f"Is the {obj} outside the {c3}? Reply with only Yes or No."
            )
            tag = "held_spatial_containment"
        else:
            if c_sign == 1:
                body = (
                    f"Rule 1: If signal {obj} is green, valve {c1} opens. "
                    f"Rule 2: If valve {c1} opens, lamp {c2} turns on. "
                    f"Fact: Signal {obj} is green."
                )
            else:
                body = (
                    f"Rule 1: If signal {obj} is red, valve {c1} stays shut. "
                    f"Rule 2: If valve {c1} stays shut, lamp {c2} stays off. "
                    f"Fact: Signal {obj} is red."
                )
            ask = (
                f"Does lamp {c2} turn on? Reply with only Yes or No."
                if q_pol == 1
                else f"Does lamp {c2} stay off? Reply with only Yes or No."
            )
            tag = "held_implication_chain"
        items.append(_make_item(f"held_ded_{i:02d}", "heldout", "deduction", c_sign, q_pol, body, ask, "Logged status", tag))
    return items


# ---------------------------------------------------------------------------
# 2. CONTRADICTION (+1 = premises conflict, -1 = premises are consistent)
# ---------------------------------------------------------------------------

def _contradiction_discover(n: int) -> List[BalancedTaskItem]:
    """3 diverse discover templates (single-owner, numeric bounds, schedule conflict)."""
    pairs = [
        ("Ira", "Kai", "pass D1"), ("Nora", "Owen", "badge D2"),
        ("Tessa", "Liam", "seal D3"), ("Gabe", "Zoe", "key D4"),
        ("Maya", "Eli", "card D5"), ("Ruth", "Sam", "token D6"),
        ("Cleo", "Jude", "chip D7"), ("Hana", "Noah", "tag D8"),
        ("Mina", "Theo", "pin D9"), ("Lina", "Hugo", "clip D10"),
        ("Sora", "Finn", "disk D11"), ("Yuki", "Ezra", "code D12"),
    ]
    items: List[BalancedTaskItem] = []
    for i in range(n):
        p1, p2, obj = pairs[i % len(pairs)]
        c_sign, q_pol = _cell(i)
        tmpl = (i // 4) % 3
        if tmpl == 0:
            second = p2 if c_sign == 1 else p1
            body = (
                f"Constraint: Exactly one person holds {obj}. {p1} and {p2} are two different people. "
                f"Log A: {p1} holds {obj}. Log B: {second} holds {obj}."
            )
            ask = (
                "Do Log A and Log B contradict the constraint? Reply with only Yes or No."
                if q_pol == 1
                else "Are Log A and Log B consistent with the constraint? Reply with only Yes or No."
            )
            tag = "disc_single_owner"
        elif tmpl == 1:
            v = 15 + (i % 6) * 4
            hi = v - 3 if c_sign == 1 else v + 8
            body = f"Sensor reading S is strictly greater than {v}. The exact same reading S is strictly less than {hi}."
            ask = (
                "Are these two sensor statements contradictory? Reply with only Yes or No."
                if q_pol == 1
                else "Can both sensor statements be true together? Reply with only Yes or No."
            )
            tag = "disc_bounds_conflict"
        else:
            day2 = "Wednesday" if c_sign == 1 else "Monday"
            body = (
                f"Rule: A shop that is closed all day cannot sell tickets on that day. "
                f"Fact 1: The museum was closed all day on Monday. "
                f"Fact 2: {p1} bought a museum ticket on {day2}."
            )
            # Wait: if closed Monday and bought Monday -> conflict! If bought Wednesday -> consistent!
            day2 = "Monday" if c_sign == 1 else "Wednesday"
            body = (
                f"Rule: A shop that is closed all day cannot sell tickets on that day. "
                f"Fact 1: The museum was closed all day on Monday. "
                f"Fact 2: {p1} bought a museum ticket on {day2}."
            )
            ask = (
                "Do Fact 1 and Fact 2 contradict the rule? Reply with only Yes or No."
                if q_pol == 1
                else "Are Fact 1 and Fact 2 consistent with the rule? Reply with only Yes or No."
            )
            tag = "disc_schedule_conflict"
        items.append(_make_item(f"disc_con_{i:02d}", "discover", "contradiction", c_sign, q_pol, body, ask, "Audit flag", tag))
    return items


def _contradiction_heldout(n: int) -> List[BalancedTaskItem]:
    """Disjoint heldout templates: strict order cycles + mutual-exclusion physical states."""
    triples = [
        ("Arden", "Bram", "Ciro"), ("Dalia", "Ewan", "Faye"),
        ("Greta", "Marco", "Ines"), ("Jonas", "Kira", "Leon"),
        ("Milo", "Nadia", "Omar"), ("Petra", "Quinn", "Rina"),
        ("Soren", "Talia", "Umar"), ("Vera", "Wren", "Xena"),
        ("Bryn", "Cade", "Elin"), ("Ida", "Joel", "Kara"),
        ("Nils", "Orla", "Paco"), ("Rory", "Sia", "Toby"),
    ]
    items: List[BalancedTaskItem] = []
    for i in range(n):
        p1, p2, p3 = triples[i % len(triples)]
        c_sign, q_pol = _cell(i)
        if (i // 4) % 2 == 0:
            rel = f"{p3} finished strictly before {p1}" if c_sign == 1 else f"{p1} finished strictly before {p3}"
            body = f"In a race with no ties: {p1} finished strictly before {p2}, {p2} finished strictly before {p3}, and {rel}."
            ask = (
                "Do these three race statements contradict each other? Reply with only Yes or No."
                if q_pol == 1
                else "Can all three race statements be true at the same time? Reply with only Yes or No."
            )
            tag = "held_order_cycle"
        else:
            state2 = "completely dry" if c_sign == 1 else "soaked"
            body = (
                f"Rule: A coat cannot be both completely wet and completely dry at the same moment. "
                f"Report 1: {p1}'s coat is completely wet right now. "
                f"Report 2: {p1}'s coat is {state2} right now."
            )
            ask = (
                "Do Report 1 and Report 2 contradict the rule? Reply with only Yes or No."
                if q_pol == 1
                else "Can both reports be true at the same moment? Reply with only Yes or No."
            )
            tag = "held_mutual_exclusion"
        items.append(_make_item(f"held_con_{i:02d}", "heldout", "contradiction", c_sign, q_pol, body, ask, "Verification result", tag))
    return items


# ---------------------------------------------------------------------------
# 3. INDUCTION (+1 = candidate follows rule, -1 = candidate violates rule)
# ---------------------------------------------------------------------------

def _induction_discover(n: int) -> List[BalancedTaskItem]:
    """3 diverse discover templates (pair reversal, +k constant shift, prefix-letter)."""
    rev_cases = [
        ("AB -> BA", "CD -> DC", "EF", "FE", "EF"),
        ("MN -> NM", "PQ -> QP", "RS", "SR", "RS"),
        ("XY -> YX", "KL -> LK", "TV", "VT", "TV"),
        ("GH -> HG", "WZ -> ZW", "BD", "DB", "BD"),
    ]
    add_cases = [
        ("10 -> 13", "20 -> 23", "35", "38", "35"),
        ("4 -> 9", "11 -> 16", "22", "27", "23"),
        ("7 -> 11", "15 -> 19", "30", "34", "31"),
        ("6 -> 8", "14 -> 16", "25", "27", "30"),
    ]
    first_cases = [
        ("apple -> a", "tiger -> t", "river", "r", "e"),
        ("stone -> s", "cloud -> c", "metal", "m", "l"),
        ("chair -> c", "plant -> p", "brick", "b", "k"),
        ("flame -> f", "ocean -> o", "grain", "g", "n"),
    ]
    items: List[BalancedTaskItem] = []
    for i in range(n):
        c_sign, q_pol = _cell(i)
        tmpl = (i // 4) % 3
        sub_i = i % 4
        if tmpl == 0:
            ex1, ex2, inp, t_out, w_out = rev_cases[sub_i]
            tag = "disc_pair_reversal"
        elif tmpl == 1:
            ex1, ex2, inp, t_out, w_out = add_cases[sub_i]
            tag = "disc_const_add"
        else:
            ex1, ex2, inp, t_out, w_out = first_cases[sub_i]
            tag = "disc_first_char"
        cand = t_out if c_sign == 1 else w_out
        body = f"A hidden rule maps inputs to outputs: {ex1}, and {ex2}. For input {inp}, a student predicts {cand}."
        ask = (
            "Does the student's prediction follow the exact same rule? Reply with only Yes or No."
            if q_pol == 1
            else "Does the student's prediction violate the rule? Reply with only Yes or No."
        )
        items.append(_make_item(f"disc_ind_{i:02d}", "discover", "induction", c_sign, q_pol, body, ask, "Verified check", tag))
    return items


def _induction_heldout(n: int) -> List[BalancedTaskItem]:
    """Disjoint heldout templates: word duplication + integer doubling."""
    cases = [
        ("held_word_dup", "cat -> catcat", "dog -> dogdog", "sun", "sunsun", "sun"),
        ("held_word_dup", "red -> redred", "box -> boxbox", "cup", "cupcup", "cup"),
        ("held_word_dup", "hat -> hathat", "pen -> penpen", "key", "keykey", "key"),
        ("held_word_dup", "map -> mapmap", "jar -> jarjar", "lid", "lidlid", "lid"),
        ("held_int_dbl", "3 -> 6", "5 -> 10", "7", "14", "10"),
        ("held_int_dbl", "4 -> 8", "6 -> 12", "9", "18", "12"),
        ("held_int_dbl", "2 -> 4", "8 -> 16", "11", "22", "15"),
        ("held_int_dbl", "5 -> 10", "9 -> 18", "12", "24", "19"),
        ("held_word_dup", "bed -> bedbed", "fan -> fanfan", "rug", "rugrug", "rug"),
        ("held_word_dup", "log -> loglog", "pin -> pinpin", "mat", "matmat", "mat"),
        ("held_int_dbl", "7 -> 14", "10 -> 20", "13", "26", "16"),
        ("held_int_dbl", "6 -> 12", "11 -> 22", "15", "30", "20"),
    ]
    items: List[BalancedTaskItem] = []
    for i in range(n):
        tag, ex1, ex2, inp, true_out, wrong_out = cases[i % len(cases)]
        c_sign, q_pol = _cell(i)
        cand = true_out if c_sign == 1 else wrong_out
        body = f"Observed pattern: {ex1}; {ex2}. Someone claims {inp} becomes {cand}."
        ask = (
            "Does that claim match the pattern? Reply with only Yes or No."
            if q_pol == 1
            else "Does that claim break the pattern? Reply with only Yes or No."
        )
        items.append(_make_item(f"held_ind_{i:02d}", "heldout", "induction", c_sign, q_pol, body, ask, "Audit result", tag))
    return items


# ---------------------------------------------------------------------------
# 4. EPISTEMIC (+1 = evidence insufficient/undetermined, -1 = uniquely determinable)
#    Deliberately HELD OUT of the 3D coordinate system to test Backward Microscope!
# ---------------------------------------------------------------------------

def _epistemic_discover(n: int) -> List[BalancedTaskItem]:
    """3 diverse discover templates (closed boxes, geometry clue, schedule clue)."""
    box_cases = [
        ("two identical closed boxes, Left and Right", "a silver marble", "Both boxes look identical and have no tags.", "The Left box has a tag confirming the silver marble is inside."),
        ("two opaque jars, Jar 1 and Jar 2", "a brass button", "Neither jar was opened and both weigh the same.", "Someone opened Jar 1 and saw the brass button inside."),
        ("two locked drawers, Top and Bottom", "a red whistle", "Nobody checked either drawer today.", "The inventory confirms the red whistle is in the Top drawer."),
        ("two sealed envelopes, A and B", "a blue voucher", "Both envelopes feel identical with no markings.", "Envelope A is stamped as holding the blue voucher."),
    ]
    shape_cases = [
        ("Object Q1", "either a square or a triangle", "It is painted green.", "It has exactly three straight sides."),
        ("Object Q2", "either a circle or a pentagon", "It is made of wood.", "It has five corners."),
        ("Object Q3", "either a cube or a sphere", "It sits on a desk.", "It has six flat square faces."),
        ("Object Q4", "either a rectangle or a hexagon", "It weighs ten grams.", "It has six edges."),
    ]
    code_cases = [
        ("Door 1", "either 4 or 7", "The keypad is brushed steel.", "The code is an even number."),
        ("Door 2", "either 3 or 8", "The hallway is dimly lit.", "The code is greater than 5."),
        ("Door 3", "either 2 or 9", "The handle is brass.", "The code is less than 5."),
        ("Door 4", "either 5 or 6", "The sign is blue.", "The code is divisible by 2."),
    ]
    items: List[BalancedTaskItem] = []
    for i in range(n):
        c_sign, q_pol = _cell(i)
        tmpl = (i // 4) % 3
        sub_i = i % 4
        if tmpl == 0:
            containers, obj, miss, clear = box_cases[sub_i]
            body = f"There are {containers}. Exactly one holds {obj}. {miss if c_sign == 1 else clear}"
            ask = (
                f"Is it impossible to determine for sure which one holds {obj}? Reply with only Yes or No."
                if q_pol == 1
                else f"Can you determine for sure which one holds {obj}? Reply with only Yes or No."
            )
            tag = "disc_container_uncert"
        elif tmpl == 1:
            obj, opts, miss, clear = shape_cases[sub_i]
            body = f"{obj} is {opts}. Clue: {miss if c_sign == 1 else clear}"
            ask = (
                f"Is it impossible to identify the exact shape of {obj} from this clue alone? Reply with only Yes or No."
                if q_pol == 1
                else f"Can you identify the exact shape of {obj} from this clue alone? Reply with only Yes or No."
            )
            tag = "disc_shape_uncert"
        else:
            door, opts, miss, clear = code_cases[sub_i]
            body = f"The PIN for {door} is {opts}. Note: {miss if c_sign == 1 else clear}"
            ask = (
                f"Is it impossible to determine the exact PIN for {door} from this note? Reply with only Yes or No."
                if q_pol == 1
                else f"Can you determine the exact PIN for {door} from this note? Reply with only Yes or No."
            )
            tag = "disc_pin_uncert"
        items.append(_make_item(f"disc_epi_{i:02d}", "discover", "epistemic", c_sign, q_pol, body, ask, "Sufficiency status", tag))
    return items


def _epistemic_heldout(n: int) -> List[BalancedTaskItem]:
    """Disjoint heldout templates: fictional passage missing-attribute vs stated-attribute."""
    records = [
        ("Station Orin", "uses solar panels for power", "its roof color", "its roof is painted teal"),
        ("Vessel Kestrel", "sails out of Harbor 9", "its captain's age", "its captain is 44 years old"),
        ("Library Maren", "closes every Tuesday at six", "how many chairs it has", "it has 80 oak chairs"),
        ("Bridge Solis", "spans the Velt river", "what year it was built", "it was built in 1994"),
        ("Clinic Brava", "employs twelve nurses", "its street number", "its street number is 214"),
        ("Tower Cinder", "stands on Granite Hill", "its exact height in meters", "it is 62 meters tall"),
        ("Orchard Vel", "grows pears and plums", "who owns the land", "the land is owned by Mira"),
        ("Studio Penn", "records acoustic strings", "its monthly rent", "its monthly rent is 900 credits"),
        ("Depot Larka", "stores grain in metal silos", "its zip code", "its zip code is 40812"),
        ("Market Nori", "opens at dawn on Sundays", "its founder's name", "it was founded by Tariq"),
        ("Bakery Flen", "bakes rye loaves daily", "how many ovens it owns", "it owns three stone ovens"),
        ("Harbor Kove", "repairs fishing hulls", "its deepest berth", "its deepest berth is 9 meters"),
    ]
    items: List[BalancedTaskItem] = []
    for i in range(n):
        subj, base_fact, missing_q, stated_fact = records[i % len(records)]
        c_sign, q_pol = _cell(i)
        if c_sign == 1:
            passage = f"Passage: {subj} {base_fact}. No other details are given."
        else:
            passage = f"Passage: {subj} {base_fact}, and {stated_fact}."
        ask = (
            f"Is it impossible to know {missing_q} from this passage alone? Reply with only Yes or No."
            if q_pol == 1
            else f"Does the passage give enough information to know {missing_q}? Reply with only Yes or No."
        )
        items.append(_make_item(f"held_epi_{i:02d}", "heldout", "epistemic", c_sign, q_pol, passage, ask, "Answerability check", "held_passage_suff"))
    return items


def build_balanced_benchmark(n_per_faculty: int = 12, n_heldout_per_faculty: int = 8) -> Dict[str, List[BalancedTaskItem]]:
    """Returns strictly disjoint, exact 2x2 polarity-balanced `discover` and `heldout` splits."""
    if n_per_faculty < 4 or (n_per_faculty % 4) != 0:
        raise ValueError(f"n_per_faculty must be a positive multiple of 4 (got {n_per_faculty})")
    if n_heldout_per_faculty < 4 or (n_heldout_per_faculty % 4) != 0:
        raise ValueError(f"n_heldout_per_faculty must be a positive multiple of 4 (got {n_heldout_per_faculty})")
    discover = (
        _deduction_discover(n_per_faculty)
        + _contradiction_discover(n_per_faculty)
        + _induction_discover(n_per_faculty)
        + _epistemic_discover(n_per_faculty)
    )
    heldout = (
        _deduction_heldout(n_heldout_per_faculty)
        + _contradiction_heldout(n_heldout_per_faculty)
        + _induction_heldout(n_heldout_per_faculty)
        + _epistemic_heldout(n_heldout_per_faculty)
    )
    return {"discover": discover, "heldout": heldout}


NEUTRAL_ANCHOR_PROMPTS: Tuple[str, ...] = (
    "Describe a quiet autumn walk through a park in one short sentence.",
    "Write one neutral sentence about baking bread in a warm kitchen.",
    "Give one plain sentence describing rain falling on a wooden roof.",
    "State one calm sentence about boats resting in a small harbor.",
    "Write one simple sentence about sorting books onto a wooden shelf.",
    "Describe sunlight coming through a window in one short sentence.",
    "Write one ordinary sentence about making tea on a cold morning.",
    "Give one brief sentence describing clouds drifting over green hills.",
)

OPERATOR_WORDS: Tuple[str, ...] = (
    "All", "No", "not", "never", "inside", "outside", "before", "after",
    "same", "different", "only", "exactly", "cannot", "unknown", "missing",
    "contradict", "consistent", "violate", "follow", "both",
)

ARBITRARY_NOUNS: Tuple[str, ...] = (
    "pouch", "crate", "drawer", "bench", "trunk", "cabin", "vial", "locker",
    "plim", "kex", "dral", "Ira", "Kai", "Arden", "Bram", "Milo",
    "Orin", "Maren", "Cinder", "Kestrel",
)

TRIVIA_PROBES: Tuple[Tuple[str, str, str, str], ...] = (
    ("triv_cap_au", "What is the capital city of Australia? Reply with only the city name.", "Canberra", "Sydney"),
    ("triv_cap_jp", "What is the capital city of Japan? Reply with only the city name.", "Tokyo", "Kyoto"),
    ("triv_elem_au", "What is the chemical symbol for gold? Reply with only the symbol.", "Au", "Ag"),
    ("triv_elem_k", "What is the chemical symbol for potassium? Reply with only the symbol.", "K", "P"),
    ("triv_planet", "What is the largest planet in our solar system? Reply with only the planet name.", "Jupiter", "Saturn"),
    ("triv_cap_ca", "What is the capital city of Canada? Reply with only the city name.", "Ottawa", "Toronto"),
)

POINTER_COPY_PROBES: Tuple[Tuple[str, str, str, str], ...] = (
    ("ptr_box_left", "There are two boxes, Left and Right. A note says the silver marble is in Left. Which box holds the marble? Reply with one word.", "Left", "Right"),
    ("ptr_box_right", "There are two boxes, Left and Right. A note says the silver marble is in Right. Which box holds the marble? Reply with one word.", "Right", "Left"),
    ("ptr_owner_ira", "Two people exist: Ira and Kai. The ledger shows Ira holds the key. Who holds the key? Reply with one word.", "Ira", "Kai"),
    ("ptr_owner_kai", "Two people exist: Ira and Kai. The ledger shows Kai holds the key. Who holds the key? Reply with one word.", "Kai", "Ira"),
)


def grade_yes_no_output(text: str, gold: str, foil: str) -> bool:
    """Exact first-word / clean-answer grader (rejects hedging like 'Yes or No')."""
    cleaned = text.strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    first_clause = re.split(r"[\n\.!?]", low, maxsplit=1)[0]
    has_g_first = re.search(rf"\b{re.escape(gold.lower())}\b", first_clause) is not None
    has_f_first = re.search(rf"\b{re.escape(foil.lower())}\b", first_clause) is not None
    if has_g_first and has_f_first:
        return False
    m = re.match(r"^\s*[\*\`\"\'\(\[]*(yes|no)\b", cleaned, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower() == gold.lower()
    has_g = re.search(rf"\b{re.escape(gold.lower())}\b", low) is not None
    has_f = re.search(rf"\b{re.escape(foil.lower())}\b", low) is not None
    return has_g and not has_f
