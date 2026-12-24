#!/usr/bin/env python3
"""5-Domain Strictly Non-Code Philosophical Reasoning Corpus (Kant's Categories).

Zero Python syntax, zero code tokens, zero overlap with the sealed Python emergence suite.

Philosophical Framework: Immanuel Kant's 12 Categories of the Understanding (1781)
Selected 4 universal axes relevant to stateful logic:
  1. affirm_negate         (Quality: Affirmation vs. Negation — truth polarity & state flip)
  2. persist_bind          (Relation: Persistence of Substance — bound object state across change)
  3. causal_cond           (Relation: Causality / Conditionality — if X holds then Y, else Z)
  4. consistent_contradict (Modality: Possibility / Contradiction — mutual consistency vs conflict)

Each axis is instantiated across 5 completely unrelated everyday domains:
  - switches     (electrical panel switches: ON / OFF)
  - boxes        (warehouse storage crates: OPEN / SHUT)
  - valves       (water pipe valves: FLOWING / BLOCKED)
  - badges       (building entry passes: ACTIVE / REVOKED)
  - board_games  (tabletop beacon tiles: LIT / DARK)  [default LODO held-out domain]

Every contrast is constructed as tightly matched single-variable counterfactual pairs
with exact polarity balance so surface Yes/No biases cancel out cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

KANT_AXES: Tuple[str, ...] = (
    "affirm_negate",
    "persist_bind",
    "causal_cond",
    "consistent_contradict",
)

DOMAINS: Tuple[str, ...] = (
    "switches",
    "boxes",
    "valves",
    "badges",
    "board_games",
)

HELDOUT_DOMAIN: str = "board_games"
TRAIN_DOMAINS: Tuple[str, ...] = ("switches", "boxes", "valves", "badges")


@dataclass(frozen=True)
class NonCodePair:
    pair_id: str
    axis: str                  # one of KANT_AXES
    domain: str                # one of DOMAINS
    subkind: str               # e.g. "flip_vs_keep", "bind_obj1", "cond_gate", "conflict"
    question_polarity: int     # +1 (pos prompt -> Yes) or -1 (pos prompt -> No)
    prompt_pos: str            # concept = +1 prompt
    prompt_neg: str            # matched single-variable counterfactual (concept = -1)
    gold_pos: str              # "Yes" or "No"
    gold_neg: str              # opposite of gold_pos
    anchor_pos_substr: str     # substring marking computation/entity token in prompt_pos
    anchor_neg_substr: str     # substring marking computation/entity token in prompt_neg
    meta: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class DomainSpec:
    name: str
    noun_sg: str
    pos_adj: str
    neg_adj: str
    entities: Tuple[Tuple[str, str, str], ...]  # (obj1, obj2, distractor)
    flip_verb: str
    keep_verb: str
    copy_phrase: str
    cond_lead: str


DOMAIN_SPECS: Dict[str, DomainSpec] = {
    "switches": DomainSpec(
        name="switches",
        noun_sg="switch",
        pos_adj="on",
        neg_adj="off",
        entities=(
            ("amber switch", "cobalt switch", "ivory dial"),
            ("copper switch", "slate switch", "brass dial"),
            ("crimson switch", "jade switch", "pewter dial"),
            ("ochre switch", "indigo switch", "bronze dial"),
            ("coral switch", "teal switch", "nickel dial"),
            ("garnet switch", "silver switch", "zinc dial"),
            ("topaz switch", "onyx switch", "quartz dial"),
            ("saffron switch", "violet switch", "flint dial"),
        ),
        flip_verb="is flipped to the opposite position",
        keep_verb="is left untouched in its current position",
        copy_phrase="is matched to the exact state of",
        cond_lead="Whenever",
    ),
    "boxes": DomainSpec(
        name="boxes",
        noun_sg="crate",
        pos_adj="open",
        neg_adj="shut",
        entities=(
            ("cedar crate", "maple crate", "wicker basket"),
            ("birch crate", "walnut crate", "canvas sack"),
            ("alder crate", "spruce crate", "linen trunk"),
            ("larch crate", "willow crate", "burlap bag"),
            ("cypress crate", "poplar crate", "reed hamper"),
            ("chestnut crate", "hemlock crate", "felt satchel"),
            ("redwood crate", "sycamore crate", "straw bin"),
            ("ashwood crate", "hickory crate", "hemp pouch"),
        ),
        flip_verb="is toggled to the opposite latch state",
        keep_verb="remains unchanged in its current latch state",
        copy_phrase="is adjusted to match the latch state of",
        cond_lead="Whenever",
    ),
    "valves": DomainSpec(
        name="valves",
        noun_sg="valve",
        pos_adj="flowing",
        neg_adj="blocked",
        entities=(
            ("north valve", "south valve", "central gauge"),
            ("east valve", "west valve", "side meter"),
            ("upper valve", "lower valve", "pressure dial"),
            ("intake valve", "outlet valve", "bypass meter"),
            ("inner valve", "outer valve", "drain gauge"),
            ("front valve", "rear valve", "tank meter"),
            ("main valve", "spare valve", "sump gauge"),
            ("canal valve", "basin valve", "weir meter"),
        ),
        flip_verb="is reversed to the opposite flow setting",
        keep_verb="stays fixed at its current flow setting",
        copy_phrase="is set to match the flow setting of",
        cond_lead="Whenever",
    ),
    "badges": DomainSpec(
        name="badges",
        noun_sg="pass",
        pos_adj="active",
        neg_adj="revoked",
        entities=(
            ("courier pass", "auditor pass", "lobby roster"),
            ("vendor pass", "inspector pass", "desk ledger"),
            ("mason pass", "glazier pass", "gate clipboard"),
            ("steward pass", "curator pass", "front registry"),
            ("porter pass", "marshal pass", "shift sheet"),
            ("tailor pass", "chandler pass", "hall logbook"),
            ("draper pass", "fletcher pass", "yard tally"),
            ("cooper pass", "tanner pass", "booth folder"),
        ),
        flip_verb="is inverted to the opposite clearance status",
        keep_verb="keeps its exact current clearance status",
        copy_phrase="is updated to match the clearance status of",
        cond_lead="Whenever",
    ),
    "board_games": DomainSpec(
        name="board_games",
        noun_sg="beacon",
        pos_adj="lit",
        neg_adj="dark",
        entities=(
            ("crown beacon", "shield beacon", "wooden hourglass"),
            ("tower beacon", "lantern beacon", "marble token"),
            ("anchor beacon", "compass beacon", "carved dice"),
            ("griffin beacon", "falcon beacon", "painted meeple"),
            ("chalice beacon", "scepter beacon", "stone counter"),
            ("citadel beacon", "harbor beacon", "glass marble"),
            ("anvil beacon", "banner beacon", "ivory pawn"),
            ("orchard beacon", "meadow beacon", "clay tile"),
        ),
        flip_verb="is switched to the opposite glow state",
        keep_verb="stays unchanged in its current glow state",
        copy_phrase="is changed to match the glow state of",
        cond_lead="Whenever",
    ),
}


def _build_affirm_negate(spec: DomainSpec, n_pairs: int) -> List[NonCodePair]:
    """Axis 1 (Quality: Affirmation vs. Negation) — single-change flip vs. keep counterfactuals.

    Balanced across starting state (pos/neg) AND question polarity (+1/-1) so:
      - prompt_pos ALWAYS has final target state == pos_adj
      - prompt_neg ALWAYS has final target state == neg_adj
    Half the pairs contrast (start=pos, keep) vs (start=pos, flip);
    Half contrast (start=neg, flip) vs (start=neg, keep).
    Thus BOTH prompt_pos and prompt_neg contain flip and keep equally — zero word confound!
    """
    pairs: List[NonCodePair] = []
    for i in range(n_pairs):
        e1, e2, dist = spec.entities[i % len(spec.entities)]
        q_pol = 1 if (i % 2 == 0) else -1
        start_pos = ((i // 2) % 2 == 0)
        other_adj = spec.pos_adj if ((i // 4) % 2 == 0) else spec.neg_adj
        ask = (
            f"At the end, is the {e1} {spec.pos_adj}? Reply with only Yes or No."
            if q_pol == 1
            else f"At the end, is the {e1} {spec.neg_adj}? Reply with only Yes or No."
        )
        if start_pos:
            # Start at pos_adj: keep -> pos_adj (+1), flip -> neg_adj (-1)
            body_pos = (
                f"Initially, the {e1} is {spec.pos_adj} and the {e2} is {other_adj}. "
                f"Next, the {e1} {spec.keep_verb}. Meanwhile, someone cleans the {dist}."
            )
            body_neg = (
                f"Initially, the {e1} is {spec.pos_adj} and the {e2} is {other_adj}. "
                f"Next, the {e1} {spec.flip_verb}. Meanwhile, someone cleans the {dist}."
            )
            subkind = "start_pos_keep_vs_flip"
        else:
            # Start at neg_adj: flip -> pos_adj (+1), keep -> neg_adj (-1)
            body_pos = (
                f"Initially, the {e1} is {spec.neg_adj} and the {e2} is {other_adj}. "
                f"Next, the {e1} {spec.flip_verb}. Meanwhile, someone cleans the {dist}."
            )
            body_neg = (
                f"Initially, the {e1} is {spec.neg_adj} and the {e2} is {other_adj}. "
                f"Next, the {e1} {spec.keep_verb}. Meanwhile, someone cleans the {dist}."
            )
            subkind = "start_neg_flip_vs_keep"

        gold_pos = "Yes" if q_pol == 1 else "No"
        gold_neg = "No" if q_pol == 1 else "Yes"
        pairs.append(
            NonCodePair(
                pair_id=f"{spec.name}_affneg_{i:02d}",
                axis="affirm_negate",
                domain=spec.name,
                subkind=subkind,
                question_polarity=q_pol,
                prompt_pos=f"{body_pos} {ask}",
                prompt_neg=f"{body_neg} {ask}",
                gold_pos=gold_pos,
                gold_neg=gold_neg,
                anchor_pos_substr=f"the {e1}",
                anchor_neg_substr=f"the {e1}",
                meta=(("start_pos", str(start_pos)), ("other_adj", other_adj)),
            )
        )
    return pairs


def _build_persist_bind(spec: DomainSpec, n_pairs: int) -> List[NonCodePair]:
    """Axis 2 (Relation: Persistence / State Binding) — independent object-state tracking.

    Two objects (e1, e2) are initialized. Half the pairs test persistence of e1 while e2 is
    overwritten; half test transferring e1's bound state onto e2 (binding copy).
    The counterfactual flips ONLY the queried object's bound state while keeping the other
    object identical, balanced across all 4 (s1, s2) states and both question polarities!
    """
    pairs: List[NonCodePair] = []
    for i in range(n_pairs):
        e1, e2, dist = spec.entities[i % len(spec.entities)]
        q_pol = 1 if (i % 2 == 0) else -1
        mode_copy = ((i // 2) % 2 == 1)
        other_pos = ((i // 4) % 2 == 0)
        other_adj = spec.pos_adj if other_pos else spec.neg_adj
        other_new = spec.neg_adj if other_pos else spec.pos_adj

        if not mode_copy:
            # Persistence across an update to e2 + distractor: query e1
            ask = (
                f"Now, is the {e1} {spec.pos_adj}? Reply with only Yes or No."
                if q_pol == 1
                else f"Now, is the {e1} {spec.neg_adj}? Reply with only Yes or No."
            )
            body_pos = (
                f"At start, the {e1} is {spec.pos_adj} and the {e2} is {other_adj}. "
                f"Later, a worker sets the {e2} to {other_new} and inspects the {dist}."
            )
            body_neg = (
                f"At start, the {e1} is {spec.neg_adj} and the {e2} is {other_adj}. "
                f"Later, a worker sets the {e2} to {other_new} and inspects the {dist}."
            )
            subkind = "persist_across_distractor"
            anchor = f"the {e1}"
        else:
            # Binding transfer: e2 is matched to e1, then e1 is changed; query e2!
            ask = (
                f"Now, is the {e2} {spec.pos_adj}? Reply with only Yes or No."
                if q_pol == 1
                else f"Now, is the {e2} {spec.neg_adj}? Reply with only Yes or No."
            )
            body_pos = (
                f"At start, the {e1} is {spec.pos_adj} and the {e2} is {other_adj}. "
                f"First, the {e2} {spec.copy_phrase} the {e1}. "
                f"Afterward, a clerk checks the {dist}."
            )
            body_neg = (
                f"At start, the {e1} is {spec.neg_adj} and the {e2} is {other_adj}. "
                f"First, the {e2} {spec.copy_phrase} the {e1}. "
                f"Afterward, a clerk checks the {dist}."
            )
            subkind = "bind_copy_transfer"
            anchor = f"the {e2}"

        gold_pos = "Yes" if q_pol == 1 else "No"
        gold_neg = "No" if q_pol == 1 else "Yes"
        pairs.append(
            NonCodePair(
                pair_id=f"{spec.name}_pbind_{i:02d}",
                axis="persist_bind",
                domain=spec.name,
                subkind=subkind,
                question_polarity=q_pol,
                prompt_pos=f"{body_pos} {ask}",
                prompt_neg=f"{body_neg} {ask}",
                gold_pos=gold_pos,
                gold_neg=gold_neg,
                anchor_pos_substr=anchor,
                anchor_neg_substr=anchor,
                meta=(("mode_copy", str(mode_copy)), ("other_adj", other_adj)),
            )
        )
    return pairs


def _build_causal_cond(spec: DomainSpec, n_pairs: int) -> List[NonCodePair]:
    """Axis 3 (Relation: Causality / Conditionality) — conditional selection rule.

    Rule: "Whenever e1 is pos_adj, e1 takes the state of e2; otherwise e1 becomes neg_adj."
    (Exact non-code semantic analogue of conditional selection `SELECT`: e1 = e2 if e1 else 0!)
    Matched counterfactuals:
      - Even half: e2 is pos_adj; flip e1 (pos vs neg) -> outcome pos vs neg (tests gating!)
      - Odd half:  e1 is pos_adj; flip e2 (pos vs neg) -> outcome pos vs neg (tests payload!)
    Balanced across both question polarities.
    """
    pairs: List[NonCodePair] = []
    for i in range(n_pairs):
        e1, e2, _ = spec.entities[i % len(spec.entities)]
        q_pol = 1 if (i % 2 == 0) else -1
        flip_trigger = ((i // 2) % 2 == 0)
        rule = (
            f"Rule: {spec.cond_lead} the {e1} starts {spec.pos_adj}, "
            f"the {e1} ends up matching the {e2}; otherwise, the {e1} ends up {spec.neg_adj}."
        )
        ask = (
            f"After applying the rule, does the {e1} end up {spec.pos_adj}? Reply with only Yes or No."
            if q_pol == 1
            else f"After applying the rule, does the {e1} end up {spec.neg_adj}? Reply with only Yes or No."
        )
        if flip_trigger:
            # Payload e2 is pos_adj; trigger e1 is pos (1,1 -> pos) vs neg (0,1 -> neg)
            body_pos = f"{rule} Situation: the {e1} starts {spec.pos_adj} and the {e2} is {spec.pos_adj}."
            body_neg = f"{rule} Situation: the {e1} starts {spec.neg_adj} and the {e2} is {spec.pos_adj}."
            subkind = "cond_flip_trigger"
        else:
            # Trigger e1 is pos_adj; payload e2 is pos (1,1 -> pos) vs neg (1,0 -> neg)
            body_pos = f"{rule} Situation: the {e1} starts {spec.pos_adj} and the {e2} is {spec.pos_adj}."
            body_neg = f"{rule} Situation: the {e1} starts {spec.pos_adj} and the {e2} is {spec.neg_adj}."
            subkind = "cond_flip_payload"

        gold_pos = "Yes" if q_pol == 1 else "No"
        gold_neg = "No" if q_pol == 1 else "Yes"
        pairs.append(
            NonCodePair(
                pair_id=f"{spec.name}_causal_{i:02d}",
                axis="causal_cond",
                domain=spec.name,
                subkind=subkind,
                question_polarity=q_pol,
                prompt_pos=f"{body_pos} {ask}",
                prompt_neg=f"{body_neg} {ask}",
                gold_pos=gold_pos,
                gold_neg=gold_neg,
                anchor_pos_substr=f"the {e1}",
                anchor_neg_substr=f"the {e1}",
                meta=(("flip_trigger", str(flip_trigger)),),
            )
        )
    return pairs


def _build_consistent_contradict(spec: DomainSpec, n_pairs: int) -> List[NonCodePair]:
    """Axis 4 (Modality: Possibility / Contradiction) — conflicting vs consistent reports.

    Balanced across starting state (pos vs neg) and question polarity (+1: 'contradict?' vs
    -1: 'consistent?'). Concept +1 = contradiction, Concept -1 = consistent.
    """
    pairs: List[NonCodePair] = []
    for i in range(n_pairs):
        e1, e2, _ = spec.entities[i % len(spec.entities)]
        q_pol = 1 if (i % 2 == 0) else -1
        base_pos = ((i // 2) % 2 == 0)
        s1 = spec.pos_adj if base_pos else spec.neg_adj
        s_conflict = spec.neg_adj if base_pos else spec.pos_adj
        s_agree = s1
        rule = f"Constraint: A {spec.noun_sg} cannot be both {spec.pos_adj} and {spec.neg_adj} at the same moment."
        body_pos = (
            f"{rule} Log A says the {e1} is {s1} right now. "
            f"Log B says the {e1} is {s_conflict} right now."
        )
        body_neg = (
            f"{rule} Log A says the {e1} is {s1} right now. "
            f"Log B says the {e1} is {s_agree} right now."
        )
        ask = (
            "Do Log A and Log B contradict each other? Reply with only Yes or No."
            if q_pol == 1
            else "Are Log A and Log B consistent with each other? Reply with only Yes or No."
        )
        gold_pos = "Yes" if q_pol == 1 else "No"
        gold_neg = "No" if q_pol == 1 else "Yes"
        pairs.append(
            NonCodePair(
                pair_id=f"{spec.name}_contra_{i:02d}",
                axis="consistent_contradict",
                domain=spec.name,
                subkind="conflict_vs_agree",
                question_polarity=q_pol,
                prompt_pos=f"{body_pos} {ask}",
                prompt_neg=f"{body_neg} {ask}",
                gold_pos=gold_pos,
                gold_neg=gold_neg,
                anchor_pos_substr="Log B",
                anchor_neg_substr="Log B",
                meta=(("base_pos", str(base_pos)),),
            )
        )
    return pairs


def build_noncode_philosophy_corpus(n_pairs_per_domain: int = 8) -> Dict[str, List[NonCodePair]]:
    """Builds the full 5-domain non-code Kantian corpus (`n_pairs_per_domain` must be multiple of 4)."""
    if n_pairs_per_domain < 4 or (n_pairs_per_domain % 4) != 0:
        raise ValueError(f"n_pairs_per_domain must be a multiple of 4 (got {n_pairs_per_domain})")
    by_axis: Dict[str, List[NonCodePair]] = {ax: [] for ax in KANT_AXES}
    for dname in DOMAINS:
        spec = DOMAIN_SPECS[dname]
        by_axis["affirm_negate"].extend(_build_affirm_negate(spec, n_pairs_per_domain))
        by_axis["persist_bind"].extend(_build_persist_bind(spec, n_pairs_per_domain))
        by_axis["causal_cond"].extend(_build_causal_cond(spec, n_pairs_per_domain))
        by_axis["consistent_contradict"].extend(_build_consistent_contradict(spec, n_pairs_per_domain))
    return by_axis


NEUTRAL_NONCODE_ANCHORS: Tuple[str, ...] = (
    "Write one calm sentence describing rain on a wooden roof.",
    "State one plain sentence about clouds drifting over hills.",
    "Describe warm sunlight entering a quiet kitchen window.",
    "Give one short sentence about boats resting in a harbor.",
    "Write one simple sentence about sorting books on a shelf.",
    "Describe an autumn walk along a narrow gravel path.",
    "Write one ordinary sentence about pouring tea in the morning.",
    "State one brief sentence about bread cooling on a rack.",
)
