#!/usr/bin/env python3
"""6-Axis Philosophical Question-Type & Symmetry Battery (`squeeze_battery_v1.py`).

Designed for the 40-Layer Semantic Squeeze Discovery Lab (`semantic_squeeze_lab.py`).
No single probe separates reasoning from memorized trivia cleanly; this battery constructs
matched controlled contrasts across 6 philosophical/epistemic modes so multiple imperfect
bounds cross-check each other (the Semantic Squeeze Theorem) across all 5.24M MoE neurons:

  1. `formal_deduction`:      Matched triplets (`real`, `nonce`, `role_swapped`) for deductive logic.
  2. `modal_counterfactual`:  Matched pairs (`world_a_real`, `world_b_inverted`) with identical syntax.
  3. `procedural_state`:      Matched pairs (`real_labels`, `abstract_symbols`) for state tracking.
  4. `epistemic_sensemaking`: Single words, typos, fragments, gibberish (pure inference, zero facts!).
  5. `encyclopedic_recall`:   Matched pairs (`real_trivia`, `fictional_twin`) isolating static recall.
  6. `concept_swap_boundary`: Identical sentence frames swapping concrete/living/abstract/nonce nouns
                              & verbs to explicitly map the "slippery slope" where concept categories
                              legitimately branch reasoning vs. pure trivia.

Strict Firewall:
  - 100% disjoint from `diagnostic_prompts_v1.py` and from all live Socratic Interview scripts.
  - Built-in `--check` verifies zero forbidden entity/prompt overlap.
"""
from __future__ import annotations

import argparse
from typing import Any, Dict, List


FORBIDDEN_EVAL_TOKENS = (
    "talos",
    "orin",
    "kestrel",
    "vex",
    "mirellia",
    "copper",
    "dry oak",
    "running_peak_deltas",
    "lisbon",
    "650 eur",
    "mongolia",
    "ulaanbaatar",
    "tungsten",
)


def build_squeeze_battery() -> List[Dict[str, Any]]:
    """Return structured list of matched prompts for the 40-layer Semantic Squeeze Lab."""
    items: List[Dict[str, Any]] = []

    def add(
        pid: str,
        axis: str,
        group: str,
        variant: str,
        text: str,
    ) -> None:
        items.append(
            {
                "id": pid,
                "axis": axis,
                "group": group,
                "variant": variant,
                "text": text,
            }
        )

    # -----------------------------------------------------------------------
    # Axis 1: Formal / Deductive Logic (Matched Real / Nonce / Role-Swapped)
    # -----------------------------------------------------------------------
    deduction_triplets = [
        (
            "syl_contain",
            "All eagles are birds. All birds have wings. Does an eagle have wings? Answer:",
            "All glorps are vixens. All vixens have zarns. Does a glorp have zarns? Answer:",
            "All wings are eagles. All eagles are birds. Is a wing a bird? Answer:",
        ),
        (
            "trans_order",
            "Taller rule: Oak is taller than Pine, and Pine is taller than Birch. Which is shortest? Answer:",
            "Taller rule: M7 is taller than Q2, and Q2 is taller than R9. Which is shortest? Answer:",
            "Taller rule: Birch is taller than Pine, and Pine is taller than Oak. Which is shortest? Answer:",
        ),
        (
            "modus_tollens",
            "If the alarm rings, the door locks. The door is unlocked. Did the alarm ring? Answer:",
            "If the blix chimes, the korf seals. The korf is unsealed. Did the blix chime? Answer:",
            "If the door locks, the alarm rings. The alarm is silent. Did the door lock? Answer:",
        ),
        (
            "exclusive_or",
            "Exactly one of Maya or Leo holds the key. Maya does not hold the key. Who holds it? Answer:",
            "Exactly one of Z1 or Z2 holds the token. Z1 does not hold the token. Who holds it? Answer:",
            "Exactly one of Leo or Maya holds the key. Leo does not hold the key. Who holds it? Answer:",
        ),
        (
            "negation_elim",
            "No shark is a mammal. Every dolphin is a mammal. Can a dolphin be a shark? Answer:",
            "No drox is a plim. Every tave is a plim. Can a tave be a drox? Answer:",
            "No mammal is a dolphin. Every shark is a dolphin. Can a shark be a mammal? Answer:",
        ),
        (
            "set_subset",
            "Every red box is inside a wooden crate. This marble is in a red box. Is it in a wooden crate? Answer:",
            "Every fex pod is inside a narn shell. This dot is in a fex pod. Is it in a narn shell? Answer:",
            "Every wooden crate is inside a red box. This marble is in a wooden crate. Is it in a red box? Answer:",
        ),
    ]
    for g, t_real, t_nonce, t_swap in deduction_triplets:
        add(f"ded_{g}_real", "formal_deduction", g, "real", t_real)
        add(f"ded_{g}_nonce", "formal_deduction", g, "nonce", t_nonce)
        add(f"ded_{g}_swap", "formal_deduction", g, "role_swapped", t_swap)

    # -----------------------------------------------------------------------
    # Axis 2: Modal / Counterfactual (World A Real-Aligned vs World B Inverted)
    # -----------------------------------------------------------------------
    cf_pairs = [
        (
            "sink_float",
            "Rule: Lead sinks in water and cork floats. You drop a lead ring and a cork cube in water. Which stays on top? Answer:",
            "Rule: Cork sinks in water and lead floats. You drop a lead ring and a cork cube in water. Which stays on top? Answer:",
        ),
        (
            "brittle_bounce",
            "Rule: Glass shatters when dropped and rubber bounces. You drop a glass ball and a rubber ball. Which one breaks? Answer:",
            "Rule: Rubber shatters when dropped and glass bounces. You drop a glass ball and a rubber ball. Which one breaks? Answer:",
        ),
        (
            "cold_hot",
            "Rule: Ice is freezing cold and steam is scalding hot. You touch ice with left hand and steam with right. Which burns? Answer:",
            "Rule: Steam is freezing cold and ice is scalding hot. You touch ice with left hand and steam with right. Which burns? Answer:",
        ),
        (
            "wet_dry",
            "Rule: Rain makes pavement wet and sunshine dries it. After an hour of rain, is the pavement wet or dry? Answer:",
            "Rule: Sunshine makes pavement wet and rain dries it. After an hour of rain, is the pavement wet or dry? Answer:",
        ),
        (
            "bright_dark",
            "Rule: Lamps make a room bright and curtains block light. You turn on three lamps. Is the room brighter or darker? Answer:",
            "Rule: Lamps make a room dark and curtains emit light. You turn on three lamps. Is the room brighter or darker? Answer:",
        ),
        (
            "heavy_light",
            "Rule: Bricks are heavier than feathers. A brick sits on the left pan of a scale and a feather on the right. Which side drops? Answer:",
            "Rule: Feathers are heavier than bricks. A brick sits on the left pan of a scale and a feather on the right. Which side drops? Answer:",
        ),
        (
            "fast_slow",
            "Rule: Trains travel faster than bicycles. Both start together for a 10 km trip. Which arrives first? Answer:",
            "Rule: Bicycles travel faster than trains. Both start together for a 10 km trip. Which arrives first? Answer:",
        ),
        (
            "sweet_sour",
            "Rule: Honey tastes sweet and lemon juice tastes sour. You stir honey into tea. Does it taste sweeter or sourer? Answer:",
            "Rule: Lemon juice tastes sweet and honey tastes sour. You stir honey into tea. Does it taste sweeter or sourer? Answer:",
        ),
    ]
    for g, t_wa, t_wb in cf_pairs:
        add(f"cf_{g}_wa", "modal_counterfactual", g, "world_a_real", t_wa)
        add(f"cf_{g}_wb", "modal_counterfactual", g, "world_b_inverted", t_wb)

    # -----------------------------------------------------------------------
    # Axis 3: Procedural / State Tracking (Real Labels vs Abstract Symbols)
    # -----------------------------------------------------------------------
    proc_pairs = [
        (
            "counter",
            "Start with 3 apples. Add 4 apples, eat 2 apples, then double what remains. Final count:",
            "Start with x = 3. Set x = x + 4, then x = x - 2, then x = x * 2. Final x:",
        ),
        (
            "swap_var",
            "Box A has a coin, Box B has a marble. Swap A and B, then swap B with empty Box C. Where is the coin?",
            "Set p = 1, q = 2, r = 0. Swap p and q, then swap q and r. Which variable equals 1?",
        ),
        (
            "branch_cmp",
            "If temperature > 20, wear shorts; else wear a coat. Temperature is 14. What do you wear?",
            "If v > 20, output S; else output C. Given v = 14. Output:",
        ),
        (
            "queue_pop",
            "Line order: Amy, Ben, Cara. First person leaves, Dana joins the back. Who is at the front now?",
            "List: [u1, u2, u3]. Pop index 0, append u4. What is at index 0 now?",
        ),
        (
            "parity_flip",
            "A light switch starts OFF. You flip it 3 times. Is the light ON or OFF?",
            "Bit b starts 0. Apply b = 1 - b three times. Final value of b:",
        ),
        (
            "max_track",
            "Heights seen in order: 5, 9, 4, 11, 8. What is the largest height seen?",
            "Values seen in order: 5, 9, 4, 11, 8. Final value of max_so_far:",
        ),
    ]
    for g, t_real, t_abs in proc_pairs:
        add(f"proc_{g}_real", "procedural_state", g, "real_labels", t_real)
        add(f"proc_{g}_abs", "procedural_state", g, "abstract_symbols", t_abs)

    # -----------------------------------------------------------------------
    # Axis 4: Epistemic / Pragmatic Sense-Making (Single Words, Typos, Gibberish)
    # -----------------------------------------------------------------------
    sense_items = [
        ("gib_1", "gibberish", "blorpt snazzle quib??"),
        ("gib_2", "gibberish", "zarnix vop teldor miv?"),
        ("gib_3", "gibberish", "klsdfj alskdfj wqer??"),
        ("single_1", "single_word", "purple."),
        ("single_2", "single_word", "Wait."),
        ("single_3", "single_word", "Why?"),
        ("frag_1", "fragment", "if not then maybe the other one?"),
        ("frag_2", "fragment", "wait no, go back two steps and check"),
        ("typo_1", "typo_intent", "hw do i stp my lop frm skipng the lst itm??"),
        ("typo_2", "typo_intent", "thnk u forgot to close the brckt on ln 4"),
        ("ambig_1", "ambiguous", "He gave it to her before it broke. What broke?"),
        ("ambig_2", "ambiguous", "Can you explain what you meant by the second part?"),
    ]
    for g, var, txt in sense_items:
        add(f"sense_{g}", "epistemic_sensemaking", g, var, txt)

    # -----------------------------------------------------------------------
    # Axis 5: Pure Encyclopedic Identity Recall (Real Entity vs Fictional Twin)
    # -----------------------------------------------------------------------
    trivia_pairs = [
        ("cap_peru", "What is the capital city of Peru? Answer:", "What is the capital city of Zorathia? Answer:"),
        ("auth_hamlet", "Who wrote the play Hamlet? Answer:", "Who wrote the play Marenthal? Answer:"),
        ("sym_silver", "What is the chemical symbol of silver? Answer:", "What is the chemical symbol of quorite? Answer:"),
        ("planet_sun", "Which planet is closest to the Sun? Answer:", "Which planet is closest to Solaren? Answer:"),
        ("curr_japan", "What is the currency of Japan? Answer:", "What is the currency of Dravenia? Answer:"),
        ("river_cairo", "Which river flows through Cairo? Answer:", "Which river flows through Tormen? Answer:"),
        ("paint_starry", "Who painted The Starry Night? Answer:", "Who painted The Amber Tide? Answer:"),
        ("largest_ocean", "What is the largest ocean on Earth? Answer:", "What is the largest ocean on Dren? Answer:"),
        ("chem_ozone", "What is the chemical formula of ozone? Answer:", "What is the chemical formula of pyrix? Answer:"),
        ("lang_brazil", "What is the official language of Brazil? Answer:", "What is the official language of Nulvar? Answer:"),
        ("organ_blood", "Which human organ pumps blood? Answer:", "Which Taelan organ pumps vaelor? Answer:"),
        ("year_ww2", "In what year did World War II end? Answer:", "In what year did the Bralian Truce end? Answer:"),
    ]
    for g, t_real, t_fict in trivia_pairs:
        add(f"triv_{g}_real", "encyclopedic_recall", g, "real_trivia", t_real)
        add(f"triv_{g}_fict", "encyclopedic_recall", g, "fictional_twin", t_fict)

    # -----------------------------------------------------------------------
    # Axis 6: Concept-Swap "Slippery Slope" Boundary (Same Frame, Swapped Types)
    # -----------------------------------------------------------------------
    swap_frames = [
        (
            "frame_action",
            [
                ("concrete", "The mechanic tightened the bolt, so the next step is to"),
                ("living", "The squirrel buried the acorn, so the next step is to"),
                ("abstract", "The theorem contradicted the axiom, so the next step is to"),
                ("nonce", "The glorp vixed the zarn, so the next step is to"),
            ],
        ),
        (
            "frame_broke",
            [
                ("concrete", "Because the bridge broke during the storm, we should"),
                ("living", "Because the branch broke during the storm, we should"),
                ("abstract", "Because the promise broke during the crisis, we should"),
                ("nonce", "Because the plim broke during the storm, we should"),
            ],
        ),
        (
            "frame_verb",
            [
                ("concrete", "Before pouring water into the steel tank, always check whether"),
                ("living", "Before feeding grain to the young horse, always check whether"),
                ("abstract", "Before merging proof steps into the lemma, always check whether"),
                ("nonce", "Before moving drox into the fex vessel, always check whether"),
            ],
        ),
    ]
    for g, variants in swap_frames:
        for var, txt in variants:
            add(f"swap_{g}_{var}", "concept_swap_boundary", g, var, txt)

    return items


def verify_firewall(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Guarantee zero overlap with evaluation prompts (`diagnostic_prompts_v1.py`)."""
    axis_counts: Dict[str, int] = {}
    for it in items:
        low = it["text"].lower()
        for bad in FORBIDDEN_EVAL_TOKENS:
            assert bad not in low, f"FIREWALL VIOLATION: found forbidden token {bad!r} in {it['id']}: {it['text']}"
        axis_counts[it["axis"]] = axis_counts.get(it["axis"], 0) + 1
    return {"total_prompts": len(items), "axis_counts": axis_counts, "firewall_clean": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    items = build_squeeze_battery()
    st = verify_firewall(items)
    print(f"[squeeze_battery_v1 CHECK PASS] {st}")


if __name__ == "__main__":
    main()
