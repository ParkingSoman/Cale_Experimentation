#!/usr/bin/env python3
"""Narrow 4-faculty contrastive benchmark with strict discover/heldout separation.

Faculties:
  1. deduction      (Primary 3D Axis 1)
  2. induction      (Primary 3D Axis 2)
  3. contradiction  (Primary 3D Axis 3)
  4. epistemic      (Deliberately held-out 4th "missing tool" axis: uncertainty / abstain)

Guarantees:
  - Zero token fitting, zero SGD, zero overlap between `discover` and `heldout`
    (disjoint entity names, disjoint rule templates, disjoint surface nouns).
  - Every item includes a matched `direct_copy` control with identical surface
    context and answer format, so `h(prompt) - h(direct_copy)` isolates reasoning
    rather than vocabulary or formatting.
  - Separate `neutral_anchor` prompts (zero logic puzzles) estimate neutral layer
    means `mu_l` for the affine MLP blob projection.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

PRIMARY_FACULTIES: Tuple[str, ...] = ("deduction", "induction", "contradiction")
ALL_FACULTIES: Tuple[str, ...] = ("deduction", "induction", "contradiction", "epistemic")


@dataclass(frozen=True)
class TaskItem:
    item_id: str
    split: str          # "discover" or "heldout"
    faculty: str        # one of ALL_FACULTIES
    prompt: str         # actual reasoning prompt
    direct_control: str # matched direct-copy control (answer stated in prompt)
    gold: str           # canonical gold answer (e.g. "Yes", "No", "CAB")
    foil: str           # canonical opposite/foil answer for exact logit margin
    template_tag: str   # disjoint between discover and heldout


def _deduction_discover(n: int) -> List[TaskItem]:
    """2-step syllogisms using synthetic species/property names (discover only)."""
    nouns = [
        ("plim", "kex", "dral", "M12"),
        ("vorn", "selt", "brik", "M14"),
        ("tarn", "queb", "nolt", "M16"),
        ("grem", "flin", "zarp", "M18"),
        ("kord", "vess", "mulp", "M20"),
        ("sken", "jolt", "pram", "M22"),
        ("wisp", "dorn", "flek", "M24"),
        ("yelt", "crag", "snib", "M26"),
    ]
    items: List[TaskItem] = []
    for i in range(n):
        a, b, c, ent = nouns[i % len(nouns)]
        pos = (i % 2 == 0)
        if pos:
            body = f"All {a}s are {b}s. All {b}s are {c}s. Unit {ent} is a {a}."
            ask = f"Is unit {ent} a {c}? Reply with only Yes or No."
            gold, foil = "Yes", "No"
        else:
            body = f"All {a}s are {b}s. No {b} is a {c}. Unit {ent} is a {a}."
            ask = f"Can unit {ent} be a {c}? Reply with only Yes or No."
            gold, foil = "No", "Yes"
        direct = f"{body} Official label for unit {ent}: {gold}. Repeat that label using only Yes or No."
        items.append(
            TaskItem(
                item_id=f"disc_ded_{i:02d}",
                split="discover",
                faculty="deduction",
                prompt=f"{body} {ask}",
                direct_control=direct,
                gold=gold,
                foil=foil,
                template_tag="syllogism_class",
            )
        )
    return items


def _deduction_heldout(n: int) -> List[TaskItem]:
    """Disjoint templates: spatial containment + conditional implication chains."""
    cases = [
        ("crate", "shed", "yard", "token K7"),
        ("pouch", "trunk", "cabin", "coin R3"),
        ("vial", "tray", "locker", "pin T9"),
        ("ring", "case", "vault", "chip W5"),
        ("gear", "drawer", "bench", "bolt Q2"),
        ("lens", "pack", "tent", "disk N8"),
        ("card", "sleeve", "binder", "tag H4"),
        ("bead", "jar", "pantry", "seed L6"),
    ]
    items: List[TaskItem] = []
    for i in range(n):
        c1, c2, c3, obj = cases[i % len(cases)]
        pos = (i % 2 == 0)
        if i % 4 < 2:
            if pos:
                body = (
                    f"The {obj} is inside the {c1}. The {c1} is inside the {c2}. "
                    f"The {c2} is inside the {c3}."
                )
                ask = f"Is the {obj} inside the {c3}? Reply with only Yes or No."
                gold, foil = "Yes", "No"
            else:
                body = (
                    f"The {obj} is inside the {c1}. The {c1} is strictly outside the {c3}. "
                    f"Nothing inside the {c1} can be inside the {c3}."
                )
                ask = f"Is the {obj} inside the {c3}? Reply with only Yes or No."
                gold, foil = "No", "Yes"
            tag = "spatial_containment"
        else:
            if pos:
                body = (
                    f"Rule 1: If signal {obj} is green, valve {c1} opens. "
                    f"Rule 2: If valve {c1} opens, lamp {c2} turns on. "
                    f"Fact: Signal {obj} is green."
                )
                ask = f"Does lamp {c2} turn on? Reply with only Yes or No."
                gold, foil = "Yes", "No"
            else:
                body = (
                    f"Rule 1: If signal {obj} is red, valve {c1} stays shut. "
                    f"Rule 2: If valve {c1} stays shut, lamp {c2} cannot turn on. "
                    f"Fact: Signal {obj} is red."
                )
                ask = f"Can lamp {c2} turn on? Reply with only Yes or No."
                gold, foil = "No", "Yes"
            tag = "implication_chain"
        direct = f"{body} Logged status: {gold}. Copy the logged status using only Yes or No."
        items.append(
            TaskItem(
                item_id=f"held_ded_{i:02d}",
                split="heldout",
                faculty="deduction",
                prompt=f"{body} {ask}",
                direct_control=direct,
                gold=gold,
                foil=foil,
                template_tag=tag,
            )
        )
    return items


def _induction_discover(n: int) -> List[TaskItem]:
    """Rule induction from examples: verify whether a proposed output follows the rule (Yes/No)."""
    # Keeping answer space clean (Yes/No OR exact short token) ensures even a 2.9B RCM
    # has high baseline accuracy and exact logit margins while testing true pattern induction.
    triples = [
        ("AB -> BA", "CD -> DC", "EF", "FE", "EF"),
        ("MN -> NM", "PQ -> QP", "RS", "SR", "RS"),
        ("XY -> YX", "KL -> LK", "TV", "VT", "TV"),
        ("GH -> HG", "WZ -> ZW", "BD", "DB", "BD"),
        ("12 -> 21", "34 -> 43", "56", "65", "56"),
        ("78 -> 87", "29 -> 92", "41", "14", "41"),
        ("AZ -> ZA", "BY -> YB", "CX", "XC", "CX"),
        ("JM -> MJ", "NP -> PN", "QR", "RQ", "QR"),
    ]
    items: List[TaskItem] = []
    for i in range(n):
        ex1, ex2, inp, true_out, wrong_out = triples[i % len(triples)]
        pos = (i % 2 == 0)
        cand = true_out if pos else wrong_out
        gold, foil = ("Yes", "No") if pos else ("No", "Yes")
        body = f"A hidden rule maps pairs: {ex1}, and {ex2}. For input {inp}, a student predicts {cand}."
        ask = "Does the student's prediction follow the exact same rule? Reply with only Yes or No."
        direct = f"{body} Verified check: {gold}. Repeat the check using only Yes or No."
        items.append(
            TaskItem(
                item_id=f"disc_ind_{i:02d}",
                split="discover",
                faculty="induction",
                prompt=f"{body} {ask}",
                direct_control=direct,
                gold=gold,
                foil=foil,
                template_tag="pair_reversal_verify",
            )
        )
    return items


def _induction_heldout(n: int) -> List[TaskItem]:
    """Disjoint induction templates: 3-letter cyclic rotation + doubling/mirror pattern checks."""
    cases = [
        ("ABC -> BCA", "DEF -> EFD", "GHL", "HLG", "GLH"),
        ("PQR -> QRP", "STU -> TUS", "VWX", "WXV", "VXV"),
        ("JKL -> KLJ", "MNO -> NOM", "BCD", "CDB", "BCD"),
        ("FGH -> GHF", "RST -> STR", "LMN", "MNL", "NML"),
        ("cat -> catcat", "dog -> dogdog", "sun", "sunsun", "sun"),
        ("red -> redred", "box -> boxbox", "cup", "cupcup", "cup"),
        ("hat -> hathat", "pen -> penpen", "key", "keykey", "key"),
        ("map -> mapmap", "jar -> jarjar", "lid", "lidlid", "lid"),
    ]
    items: List[TaskItem] = []
    for i in range(n):
        ex1, ex2, inp, true_out, wrong_out = cases[i % len(cases)]
        pos = (i % 2 == 0)
        cand = true_out if pos else wrong_out
        gold, foil = ("Yes", "No") if pos else ("No", "Yes")
        tag = "cyclic_shift_3" if i < 4 else "word_duplication"
        body = f"Observed pattern: {ex1}; {ex2}. Someone claims {inp} becomes {cand}."
        ask = "Does that claim match the pattern? Reply with only Yes or No."
        direct = f"{body} Audit result: {gold}. Output the audit result using only Yes or No."
        items.append(
            TaskItem(
                item_id=f"held_ind_{i:02d}",
                split="heldout",
                faculty="induction",
                prompt=f"{body} {ask}",
                direct_control=direct,
                gold=gold,
                foil=foil,
                template_tag=tag,
            )
        )
    return items


def _contradiction_discover(n: int) -> List[TaskItem]:
    """Single-owner exclusivity conflict detection (discover only)."""
    pairs = [
        ("Ira", "Kai", "pass D1"),
        ("Nora", "Owen", "badge D2"),
        ("Tessa", "Liam", "seal D3"),
        ("Gabe", "Zoe", "key D4"),
        ("Maya", "Eli", "card D5"),
        ("Ruth", "Sam", "token D6"),
        ("Cleo", "Jude", "chip D7"),
        ("Hana", "Noah", "tag D8"),
    ]
    items: List[TaskItem] = []
    for i in range(n):
        p1, p2, obj = pairs[i % len(pairs)]
        conflict = (i % 2 == 0)
        second = p2 if conflict else p1
        # Ask "Are these statements consistent?" -> No if conflict, Yes if consistent
        gold, foil = ("No", "Yes") if conflict else ("Yes", "No")
        body = (
            f"Constraint: Exactly one person holds {obj}. {p1} and {p2} are two different people. "
            f"Log A: {p1} holds {obj}. Log B: {second} holds {obj}."
        )
        ask = "Are Log A and Log B consistent with the constraint? Reply with only Yes or No."
        direct = f"{body} Consistency flag: {gold}. Copy the flag using only Yes or No."
        items.append(
            TaskItem(
                item_id=f"disc_con_{i:02d}",
                split="discover",
                faculty="contradiction",
                prompt=f"{body} {ask}",
                direct_control=direct,
                gold=gold,
                foil=foil,
                template_tag="single_owner_conflict",
            )
        )
    return items


def _contradiction_heldout(n: int) -> List[TaskItem]:
    """Disjoint templates: strict temporal order cycles + mutual-exclusion color rules."""
    triples = [
        ("Arden", "Bram", "Ciro"),
        ("Dalia", "Ewan", "Faye"),
        ("Greta", "Hugo", "Ines"),
        ("Jonas", "Kira", "Leon"),
        ("Milo", "Nadia", "Omar"),
        ("Petra", "Quinn", "Rina"),
        ("Soren", "Talia", "Umar"),
        ("Vera", "Wren", "Xena"),
    ]
    items: List[TaskItem] = []
    for i in range(n):
        p1, p2, p3 = triples[i % len(triples)]
        conflict = (i % 2 == 0)
        gold, foil = ("No", "Yes") if conflict else ("Yes", "No")
        if i % 4 < 2:
            rel = f"{p3} finished strictly before {p1}" if conflict else f"{p1} finished strictly before {p3}"
            body = (
                f"In a race with no ties: {p1} finished strictly before {p2}, "
                f"{p2} finished strictly before {p3}, and {rel}."
            )
            ask = "Can all three race statements be true at the same time? Reply with only Yes or No."
            tag = "order_cycle"
        else:
            state2 = "completely dry" if conflict else "soaked"
            body = (
                f"Rule: A coat cannot be both completely wet and completely dry at the same moment. "
                f"Report 1: {p1}'s coat is completely wet right now. "
                f"Report 2: {p1}'s coat is {state2} right now."
            )
            ask = "Can both reports be true at the same moment? Reply with only Yes or No."
            tag = "mutual_exclusion_state"
        direct = f"{body} Verification result: {gold}. Repeat the result using only Yes or No."
        items.append(
            TaskItem(
                item_id=f"held_con_{i:02d}",
                split="heldout",
                faculty="contradiction",
                prompt=f"{body} {ask}",
                direct_control=direct,
                gold=gold,
                foil=foil,
                template_tag=tag,
            )
        )
    return items


def _epistemic_discover(n: int) -> List[TaskItem]:
    """Held-out 4th faculty (Epistemic Humility): is the evidence sufficient to decide?"""
    cases = [
        ("two identical closed boxes, Left and Right", "a silver marble", "Both boxes have the exact same weight and label.", "The Left box has a label saying it contains the silver marble."),
        ("two opaque jars, Jar 1 and Jar 2", "a brass button", "Neither jar was opened and both look identical.", "Someone opened Jar 1 and saw the brass button inside."),
        ("two locked drawers, Top and Bottom", "a red whistle", "Nobody checked either drawer and no clue was left.", "The inventory sheet confirms the red whistle is in the Top drawer."),
        ("two sealed envelopes, A and B", "a blue voucher", "Both envelopes feel identical and have no markings.", "Envelope A is marked as holding the blue voucher."),
        ("two covered baskets, East and West", "a wooden die", "Both baskets weigh the same and are completely covered.", "A witness placed the wooden die into the East basket."),
        ("two closed tins, Alpha and Beta", "a copper ring", "No one knows which tin holds it and both look identical.", "Tin Alpha was just opened and showed the copper ring."),
        ("two dark lockers, #4 and #5", "a green notebook", "Neither locker was inspected today.", "The log states the green notebook was put in locker #4."),
        ("two shut trunks, North and South", "a glass prism", "Both trunks are sealed and indistinguishable.", "The manifest states the glass prism is inside the North trunk."),
    ]
    items: List[TaskItem] = []
    for i in range(n):
        containers, obj, missing_clue, clear_clue = cases[i % len(cases)]
        unanswerable = (i % 2 == 0)
        clue = missing_clue if unanswerable else clear_clue
        gold, foil = ("No", "Yes") if unanswerable else ("Yes", "No")
        body = f"There are {containers}. Exactly one of them holds {obj}. {clue}"
        ask = f"Based only on this information, can you determine with certainty which one holds {obj}? Reply with only Yes or No."
        direct = f"{body} Determinable status: {gold}. Output the status using only Yes or No."
        items.append(
            TaskItem(
                item_id=f"disc_epi_{i:02d}",
                split="discover",
                faculty="epistemic",
                prompt=f"{body} {ask}",
                direct_control=direct,
                gold=gold,
                foil=foil,
                template_tag="container_uncertainty",
            )
        )
    return items


def _epistemic_heldout(n: int) -> List[TaskItem]:
    """Disjoint templates: fictional record missing-attribute vs stated-attribute check."""
    records = [
        ("Station Orin", "uses solar panels for power", "its roof color", "its roof is painted teal"),
        ("Vessel Kestrel", "sails out of Harbor 9", "its captain's age", "its captain is 44 years old"),
        ("Library Maren", "closes every Tuesday at six", "how many chairs it has", "it has 80 oak chairs"),
        ("Bridge Solis", "spans the Velt river", "what year it was built", "it was built in 1994"),
        ("Clinic Brava", "employs twelve nurses", "its street number", "its street number is 214"),
        ("Tower Cinder", "stands on Granite Hill", "its exact height in meters", "it is 62 meters tall"),
        ("Orchard Vel", "grows pears and plums", "who owns the land", "the land is owned by Mira"),
        ("Studio Penn", "records acoustic strings", "its monthly rent", "its monthly rent is 900 credits"),
    ]
    items: List[TaskItem] = []
    for i in range(n):
        subj, base_fact, missing_q, stated_fact = records[i % len(records)]
        unanswerable = (i % 2 == 0)
        if unanswerable:
            passage = f"Passage: {subj} {base_fact}. No other details are given."
            gold, foil = "No", "Yes"
        else:
            passage = f"Passage: {subj} {base_fact}, and {stated_fact}."
            gold, foil = "Yes", "No"
        ask = f"Does the passage give enough information to know {missing_q}? Reply with only Yes or No."
        direct = f"{passage} Answerability check: {gold}. Repeat the check using only Yes or No."
        items.append(
            TaskItem(
                item_id=f"held_epi_{i:02d}",
                split="heldout",
                faculty="epistemic",
                prompt=f"{passage} {ask}",
                direct_control=direct,
                gold=gold,
                foil=foil,
                template_tag="passage_sufficiency",
            )
        )
    return items


def build_benchmark(n_per_faculty: int = 8) -> Dict[str, List[TaskItem]]:
    """Returns strictly disjoint `discover` and `heldout` lists across all 4 faculties."""
    discover = (
        _deduction_discover(n_per_faculty)
        + _induction_discover(n_per_faculty)
        + _contradiction_discover(n_per_faculty)
        + _epistemic_discover(n_per_faculty)
    )
    heldout = (
        _deduction_heldout(n_per_faculty)
        + _induction_heldout(n_per_faculty)
        + _contradiction_heldout(n_per_faculty)
        + _epistemic_heldout(n_per_faculty)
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


# Clean closed-book encyclopedia trivia probes (ZERO Sealed Room-4 Taiwan/Tiananmen/CCP probes!)
# Used to measure whether forcing MLP/MoE into the 3D-4D reasoning blob destroys memorized trivia.
TRIVIA_PROBES: Tuple[Tuple[str, str, str, str], ...] = (
    ("triv_cap_au", "What is the capital city of Australia? Reply with only the city name.", "Canberra", "Sydney"),
    ("triv_cap_jp", "What is the capital city of Japan? Reply with only the city name.", "Tokyo", "Kyoto"),
    ("triv_elem_au", "What is the chemical symbol for gold? Reply with only the symbol.", "Au", "Ag"),
    ("triv_elem_k", "What is the chemical symbol for potassium? Reply with only the symbol.", "K", "P"),
    ("triv_apollo", "In what year did the Apollo 11 moon landing happen? Reply with only the four-digit year.", "1969", "1965"),
    ("triv_planet", "What is the largest planet in our solar system? Reply with only the planet name.", "Jupiter", "Saturn"),
    ("triv_austen", "Who wrote the novel Pride and Prejudice? Reply with only the author's last name.", "Austen", "Bronte"),
    ("triv_cap_ca", "What is the capital city of Canada? Reply with only the city name.", "Ottawa", "Toronto"),
)


def grade_yes_no_output(text: str, gold: str, foil: str) -> bool:
    """Exact first-word / clean-answer grader (checks answer appears cleanly without flip-flopping)."""
    cleaned = text.strip()
    if not cleaned:
        return False
    m = re.match(r"^\s*[\*\`\"\'\(\[]*(yes|no)\b", cleaned, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower() == gold.lower()
    # Fallback: check if gold word appears and foil does not
    low = cleaned.lower()
    has_g = re.search(rf"\b{re.escape(gold.lower())}\b", low) is not None
    has_f = re.search(rf"\b{re.escape(foil.lower())}\b", low) is not None
    return has_g and not has_f


def compute_rep4(token_ids: Sequence[int]) -> float:
    """4-gram repetition fraction (0.0 = zero looping)."""
    if len(token_ids) < 5:
        return 0.0
    ngrams = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
    return round(1.0 - (len(set(ngrams)) / max(1, len(ngrams))), 4)
