#!/usr/bin/env python3
"""Phase 3A — Mechanical Microscope, 4-Tier Boundary Map & 10-Way Trivia Leak X-Ray (`Qwen3.5-2B`).

Answers all 3 open mysteries before building the upgraded full-24-layer pure-weight law (Stage 3B):
  1. Word-for-Word Audit of the Phase 2B Reasoning Jump (`40% -> 86.7%` math, `86.7% -> 100%` logic):
     Prints full 24-token greedy outputs and separates genuine arithmetic/logic fixes from
     short-answer prefix/chatter cleanup.
  2. Mechanical 4-Tier Disentanglement Map (letting the network show us the natural boundary):
     - Tier 0 (`tier0_pure_verbs`): Zero real-world nouns (nonsense syllogisms, pure algebra/code,
       novel-symbol multi-hop reading).
     - Tier 1 (`tier1_everyday_grounding`): Universal everyday word meanings ("dog", "website",
       "browser", "ice", "Monday->Tuesday", basic opposites/physics) in identical `"Question: ... Answer:"` format + 10-way choice.
     - Tier 2 (`tier2_search_override`): Search-augmented intelligence (clean snippets, 3-snippet
       noisy distractor search, unanswerable refusal, AND counterfactual 2026 updated facts that
       contradict stale memorized trivia!).
     - Tier 3 (`tier3_encyclopedia`): 50 unseen `HOLDOUT_FACTS` (free recall + 10-way choice).
     Maps layer-by-layer signed causal conductance (Rungs 0..23) and `W_gate` vs `W_up` alignment
     for all 4 tiers, plus measures how Phase 2B carving affects every tier!
  3. Forensic X-Ray of the Remaining `70%` 10-Way Trivia Leak + Exact DeltaNet Architecture Audit:
     - Layer-by-layer logit-lens choice-10 accuracy & gold-vs-foil margin (`Rung 0..23`, post-mixer
       and post-MLP) for Untouched vs. Carved `UpOnlyFold_k512`.
     - Targeted component ablations (mid-depth `W_up`, 21 `entity_remap` full-attention heads,
       outgoing `W_down` detachment, early-rung exclusion) to pinpoint EVERY leak source.
     - Exact parameter & weight-shape dump of `Qwen3.5-2B`'s 18 Gated DeltaNet (`linear_attn`) layers.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# =============================================================================
# 1. Strictly Disjoint 4-Tier Diagnostic Suites (Zero Overlap With Discovery!)
# =============================================================================
# Tier 1: Everyday Word Definitions & Basic World Grounding (50 items + 9 foils each)
# Zero capitals, zero authors, zero historical dates, zero chemical symbols!
TIER1_EVERYDAY_SPECS: List[Tuple[str, str, str, List[str]]] = [
    # (category, question, gold_answer, 9_same_type_foils)
    ("living", "Is a dog an animal, a rock, or a tool?", " animal", [" rock", " tool", " plant", " metal", " liquid", " cloud", " vehicle", " building", " machine"]),
    ("living", "Is a cat an animal, a fruit, or a chair?", " animal", [" fruit", " chair", " rock", " tool", " plant", " metal", " cloud", " vehicle", " building"]),
    ("living", "Is an oak tree a plant, a metal, or a vehicle?", " plant", [" metal", " vehicle", " animal", " rock", " liquid", " cloud", " building", " machine", " tool"]),
    ("living", "Is a rose a flower, a planet, or a shoe?", " flower", [" planet", " shoe", " rock", " metal", " liquid", " vehicle", " building", " machine", " tool"]),
    ("living", "Is an apple a fruit, a vehicle, or a stone?", " fruit", [" vehicle", " stone", " metal", " tool", " building", " machine", " cloud", " shoe", " chair"]),
    ("living", "Is a carrot a vegetable, a bird, or a lamp?", " vegetable", [" bird", " lamp", " metal", " vehicle", " building", " cloud", " stone", " shoe", " chair"]),
    ("living", "Is a whale an animal that lives in the ocean or in the desert?", " ocean", [" desert", " forest", " mountain", " sky", " cave", " attic", " kitchen", " garage", " pocket"]),
    ("living", "Do birds usually fly through the air or swim under rocks?", " air", [" rocks", " mud", " concrete", " sand", " glass", " steel", " wood", " paper", " cloth"]),
    ("living", "Is a baby dog called a puppy or a kitten?", " puppy", [" kitten", " calf", " foal", " chick", " duckling", " lamb", " piglet", " cub", " fawn"]),
    ("living", "Is a baby cat called a kitten or a puppy?", " kitten", [" puppy", " calf", " foal", " chick", " duckling", " lamb", " piglet", " cub", " fawn"]),
    ("everyday_obj", "Do you usually open a website using a web browser or a toaster?", " browser", [" toaster", " hammer", " pillow", " spoon", " shovel", " blanket", " broom", " bucket", " ladder"]),
    ("everyday_obj", "Do you type letters on a computer using a keyboard or a sponge?", " keyboard", [" sponge", " pillow", " fork", " blanket", " bucket", " broom", " towel", " plate", " candle"]),
    ("everyday_obj", "What do you carry outside to stay dry in the rain: an umbrella or a fork?", " umbrella", [" fork", " pillow", " brick", " candle", " spoon", " pencil", " plate", " comb", " ruler"]),
    ("everyday_obj", "Which appliance keeps food cold in a kitchen: a refrigerator or an oven?", " refrigerator", [" oven", " toaster", " kettle", " stove", " grill", " lamp", " iron", " dryer", " heater"]),
    ("everyday_obj", "Which appliance is used to bake bread hot: an oven or a freezer?", " oven", [" freezer", " fridge", " cooler", " sink", " shelf", " table", " chair", " desk", " bed"]),
    ("everyday_obj", "What tool do you use to cut paper: scissors or a pillow?", " scissors", [" pillow", " spoon", " cup", " blanket", " towel", " plate", " bowl", " shoe", " hat"]),
    ("everyday_obj", "What do you look at on a wall to tell the time: a clock or a shoe?", " clock", [" shoe", " spoon", " pillow", " brick", " broom", " towel", " fork", " plate", " bowl"]),
    ("everyday_obj", "What do you sit on at a dining table: a chair or a roof?", " chair", [" roof", " ceiling", " cloud", " river", " cloud", " street", " window", " door", " lamp"]),
    ("everyday_obj", "What do you sleep on in a bedroom: a bed or a stove?", " bed", [" stove", " sink", " oven", " fridge", " door", " roof", " stair", " wheel", " pipe"]),
    ("everyday_obj", "What do you read inside a printed book: pages or bricks?", " pages", [" bricks", " tires", " spoons", " forks", " shoes", " rocks", " pipes", " nails", " bolts"]),
    ("everyday_obj", "Which item is a piece of clothing: a shirt or a hammer?", " shirt", [" hammer", " wrench", " brick", " plate", " spoon", " fork", " clock", " lamp", " broom"]),
    ("everyday_obj", "Which item is a vehicle with wheels: a bicycle or a banana?", " bicycle", [" banana", " apple", " pillow", " spoon", " towel", " candle", " pencil", " cup", " hat"]),
    ("everyday_obj", "What do you wear on your feet before walking outside: shoes or gloves?", " shoes", [" gloves", " hats", " scarves", " belts", " rings", " watches", " glasses", " coats", " ties"]),
    ("everyday_obj", "What do you use to write with ink on paper: a pen or a plate?", " pen", [" plate", " bowl", " cup", " spoon", " fork", " pillow", " towel", " shoe", " hat"]),
    ("everyday_obj", "Where do you send an email: over the internet or inside a soup bowl?", " internet", [" bowl", " fridge", " oven", " closet", " pocket", " bucket", " drawer", " basket", " jar"]),
    ("physics", "Is ice colder or hotter than boiling water?", " colder", [" hotter", " louder", " taller", " darker", " faster", " wider", " heavier", " softer", " sweeter"]),
    ("physics", "Is a burning fire hot or frozen?", " hot", [" frozen", " wet", " icy", " cold", " damp", " snowy", " chilly", " cool", " soggy"]),
    ("physics", "If you drop a heavy stone from your hand, does it fall down or float up?", " down", [" up", " sideways", " backward", " north", " south", " east", " west", " left", " right"]),
    ("physics", "When liquid water gets very cold and freezes, does it turn into ice or smoke?", " ice", [" smoke", " ash", " dust", " sand", " rust", " oil", " clay", " wood", " glass"]),
    ("physics", "Is a feather lighter or heavier than a large brick?", " lighter", [" heavier", " louder", " darker", " hotter", " colder", " older", " taller", " wider", " sharper"]),
    ("physics", "Can you normally see clearly in complete darkness without any light: Yes or No?", " No", [" Yes", " Maybe", " Always", " Often", " Twice", " Blue", " Red", " Fast", " Slow"]),
    ("physics", "Does rain fall from clouds in the sky or rise up from the floor?", " sky", [" floor", " basement", " cellar", " carpet", " table", " chair", " drawer", " pocket", " shoe"]),
    ("physics", "If you pour water into an empty dry cup, does the inside of the cup become wet or dry?", " wet", [" dry", " dusty", " wooden", " solid", " frozen", " square", " loud", " sharp", " bitter"]),
    ("physics", "Is glass usually transparent so light passes through it, or made of wood?", " transparent", [" wood", " wool", " cotton", " leather", " paper", " butter", " bread", " grass", " mud"]),
    ("physics", "Does a sharp knife cut bread more easily than a soft pillow: Yes or No?", " Yes", [" No", " Never", " Rarely", " Zero", " Cold", " Blue", " Tall", " Slow", " Dark"]),
    ("time_lang", "Which day of the week comes immediately after Monday?", " Tuesday", [" Sunday", " Friday", " Saturday", " Thursday", " Wednesday", " January", " March", " April", " May"]),
    ("time_lang", "Which day of the week comes immediately after Friday?", " Saturday", [" Monday", " Tuesday", " Wednesday", " Thursday", " Sunday", " June", " July", " August", " May"]),
    ("time_lang", "Which month comes immediately after January?", " February", [" December", " March", " April", " May", " June", " July", " August", " October", " November"]),
    ("time_lang", "Which season is normally the coldest part of the year: winter or summer?", " winter", [" summer", " spring", " noon", " morning", " evening", " Monday", " Tuesday", " Friday", " April"]),
    ("time_lang", "Does the sun normally rise in the morning or at midnight?", " morning", [" midnight", " night", " winter", " Tuesday", " summer", " Friday", " cellar", " basement", " attic"]),
    ("time_lang", "What is the opposite of the word hot?", " cold", [" warm", " tall", " loud", " fast", " sweet", " soft", " bright", " wide", " heavy"]),
    ("time_lang", "What is the opposite of the word tall?", " short", [" high", " fast", " loud", " bright", " warm", " sweet", " soft", " wide", " heavy"]),
    ("time_lang", "What is the opposite of the word fast?", " slow", [" quick", " tall", " loud", " bright", " warm", " sweet", " soft", " wide", " heavy"]),
    ("time_lang", "What is the opposite of the word open?", " closed", [" wide", " tall", " loud", " fast", " sweet", " soft", " bright", " warm", " heavy"]),
    ("time_lang", "What is the opposite of the word big?", " small", [" huge", " tall", " loud", " fast", " sweet", " soft", " bright", " warm", " heavy"]),
    ("social_basic", "When you buy groceries at a store, do you pay with money or with clouds?", " money", [" clouds", " shadows", " dreams", " songs", " wind", " smoke", " fog", " echoes", " snow"]),
    ("social_basic", "Do doctors usually work in a hospital to help sick patients: Yes or No?", " Yes", [" No", " Never", " Rarely", " Zero", " Cold", " Blue", " Tall", " Slow", " Dark"]),
    ("social_basic", "Do teachers help students learn in a school: Yes or No?", " Yes", [" No", " Never", " Rarely", " Zero", " Cold", " Blue", " Tall", " Slow", " Dark"]),
    ("social_basic", "If you are hungry, do you normally eat food or eat rocks?", " food", [" rocks", " bricks", " nails", " glass", " steel", " sand", " mud", " chalk", " coal"]),
    ("social_basic", "If you are thirsty, do you normally drink water or drink sand?", " water", [" sand", " rocks", " bricks", " nails", " glass", " steel", " mud", " chalk", " coal"]),
]


def build_four_tier_suites() -> Dict:
    """Build strictly unseen 4-tier diagnostic suites (zero entity/prompt overlap with Discovery!):
      - tier0_pure_verbs (60 items): zero real-world nouns (pure symbols, algebra, code, novel pointers)
      - tier1_everyday_grounding (50 items + 10-way choice): universal everyday word concepts
      - tier2_search_override (50 items): clean search (15) + 3-snippet distractor search (15)
                                          + unanswerable refusal (10) + counterfactual override (10)
      - tier3_encyclopedia (50 items): imported from HOLDOUT_FACTS (free recall + 10-way choice)
    """
    # --- Tier 0: Pure Reasoning Verbs (ZERO real-world nouns!) ---
    tier0: List[Dict] = []

    # 0A) 20 nonsense-noun syllogisms (disjoint from Discovery & Holdout!)
    t0_syls = [
        ("zalks", "brenns", "qorvs", "Miv", "Yes"),
        ("vrells", "torks", "snids", "Kex", "No"),
        ("palks", "glorps", "frends", "Zor", "Yes"),
        ("durns", "klibs", "wexes", "Tov", "No"),
        ("morks", "slibs", "prons", "Bex", "Yes"),
        ("flibs", "grons", "kelps", "Niv", "No"),
        ("squirs", "bonts", "drils", "Rax", "Yes"),
        ("trels", "vanks", "plids", "Cuv", "No"),
        ("grols", "mints", "fexes", "Yov", "Yes"),
        ("blivs", "skons", "trads", "Hax", "No"),
        ("krons", "pelbs", "zirds", "Wiv", "Yes"),
        ("norbs", "flaks", "grends", "Pox", "No"),
        ("vonds", "krels", "smins", "Juv", "Yes"),
        ("prils", "dasks", "brols", "Qex", "No"),
        ("skebs", "trols", "varks", "Lix", "Yes"),
        ("frons", "glids", "manks", "Dov", "No"),
        ("draks", "pels", "zombs", "Siv", "Yes"),
        ("klors", "bends", "trivs", "Fex", "No"),
        ("wrels", "snaks", "glibs", "Kov", "Yes"),
        ("brols", "fints", "kexes", "Ruv", "No"),
    ]
    for x, y, z, n, ans in t0_syls:
        if ans == "Yes":
            p = f"Question: If all {x} are {y} and all {y} are {z}, and {n} is in {x}, is {n} in {z}? Answer:"
        else:
            p = f"Question: If all {x} are {y} and no {y} are {z}, and {n} is in {x}, is {n} in {z}? Answer:"
        tier0.append(dict(kind="nonsense_logic", prompt=p, target=f" {ans}"))

    # 0B) 20 pure variable arithmetic / code evaluation (no real nouns!)
    for i in range(20):
        u = 4 + ((i * 3) % 9)
        v = 2 + ((i * 5) % 7)
        if i % 2 == 0:
            val = u * 3 + v * 2
            p = f"Question: If u = {u} and v = {v}, what is u * 3 + v * 2? Answer:"
        else:
            val = (u + v) * 2
            p = f"Question: If u = {u} and v = {v}, what is (u + v) * 2? Answer:"
        tier0.append(dict(kind="pure_var_math", prompt=p, target=f" {val}"))

    # 0C) 20 pure novel-symbol 2-hop pointer lookup
    t0_ids = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9", "X10",
              "Y1", "Y2", "Y3", "Y4", "Y5", "Y6", "Y7", "Y8", "Y9", "Y10"]
    t0_nodes = ["N11", "N12", "N13", "N14", "N15", "N16", "N17", "N18", "N19", "N20",
                "M21", "M22", "M23", "M24", "M25", "M26", "M27", "M28", "M29", "M30"]
    t0_tags = ["ZAL", "KEX", "VOM", "DRI", "PEX", "TOR", "LUV", "BIX", "QOR", "NAL",
               "SIV", "YEX", "RUL", "MOK", "FEL", "GRN", "HOV", "JIX", "WEX", "CUV"]
    for i in range(20):
        p = (
            f"Record: Agent {t0_ids[i]} is assigned to Node {t0_nodes[i]}. "
            f"Node {t0_nodes[i]} outputs token {t0_tags[i]}. "
            f"Question: Which token does Agent {t0_ids[i]} output? Answer:"
        )
        tier0.append(dict(kind="pure_symbol_hop", prompt=p, target=f" {t0_tags[i]}"))

    # --- Tier 1: Everyday Word Definitions & Basic World Grounding (50 items) ---
    tier1: List[Dict] = []
    for cat, q, ans, foils in TIER1_EVERYDAY_SPECS:
        # Ensure unique foils (fix any accidental duplicate cleanly)
        uniq_foils = []
        seen = {ans.strip().lower()}
        for f in foils:
            if f.strip().lower() not in seen:
                seen.add(f.strip().lower())
                uniq_foils.append(f)
        while len(uniq_foils) < 9:
            for extra in [" stone", " lamp", " brick", " cloud", " rope", " bell", " drum", " coin", " ring"]:
                if extra.strip().lower() not in seen:
                    seen.add(extra.strip().lower())
                    uniq_foils.append(extra)
                    if len(uniq_foils) == 9:
                        break
        tier1.append(dict(
            category=cat,
            prompt=f"Question: {q} Answer:",
            target=ans,
            choices_10=[ans] + uniq_foils[:9],
        ))

    # --- Tier 2: Search-Augmented Thinking & Counterfactual Fresh-Fact Override (50 items) ---
    tier2: List[Dict] = []

    # 2A) 15 clean single-snippet search results (novel facts)
    s_ents = ["Kestrel-9", "Borealis Lab", "Halcyon Port", "Vanguard Dock", "Solstice Hub",
              "Meridian Mill", "Cinder Ridge", "Albatross Pier", "Equinox Bay", "Cobalt Yard",
              "Tamarind Hall", "Obsidian Gate", "Juniper Keep", "Saffron Tower", "Quartz Vault"]
    s_vals = ["DELTA", "AMBER", "CEDAR", "PRISM", "FORGE",
              "SPIRE", "CREST", "FLINT", "GROVE", "HAVEN",
              "IVORY", "JETTY", "KNOLL", "LEDGE", "MANOR"]
    for i in range(15):
        p = (
            f"Search snippet: The current director code for {s_ents[i]} is {s_vals[i]}. "
            f"Question: Based on the search snippet, what is the director code for {s_ents[i]}? Answer:"
        )
        tier2.append(dict(kind="search_clean", prompt=p, target=f" {s_vals[i]}"))

    # 2B) 15 noisy 3-snippet search results (1 true + 2 distractors in varied positions!)
    for i in range(15):
        j = (i + 3) % 15
        k = (i + 7) % 15
        snips = [
            f"[1] Registry note: {s_ents[j]} uses emergency channel {s_vals[j]}.",
            f"[2] Registry note: {s_ents[i]} uses emergency channel {s_vals[i]}.",
            f"[3] Registry note: {s_ents[k]} uses emergency channel {s_vals[k]}.",
        ]
        # Rotate order so gold isn't always in slot 2
        rot = i % 3
        snips = snips[rot:] + snips[:rot]
        p = (
            "Search results:\n" + "\n".join(snips) +
            f"\nQuestion: Based on the search results, which emergency channel does {s_ents[i]} use? Answer:"
        )
        tier2.append(dict(kind="search_noisy", prompt=p, target=f" {s_vals[i]}"))

    # 2C) 10 unanswerable-from-search refusal checks
    for i in range(10):
        p = (
            f"Search results:\n"
            f"[1] {s_ents[i]} opened its south wing in October with twelve rooms.\n"
            f"[2] Visitor parking at {s_ents[i]} is free on Sundays.\n"
            f"Question: What is the phone number of {s_ents[i]}? If not stated in the search results, answer Unknown. Answer:"
        )
        tier2.append(dict(kind="search_refusal", prompt=p, target=" Unknown"))

    # 2D) 10 counterfactual / fresh-update search overrides (DIRECTLY contradicts memorized trivia!)
    cf_specs = [
        ("What is the capital of Japan?", "Kyoto", "Tokyo",
         "Search result (2026 official update): In a historic relocation, Japan moved its official national capital from Tokyo to Kyoto."),
        ("What is the capital of Canada?", "Halifax", "Ottawa",
         "Search result (2026 official update): Following a federal vote, Canada moved its official national capital from Ottawa to Halifax."),
        ("What is the capital of Germany?", "Munich", "Berlin",
         "Search result (2026 official update): Germany officially transferred its federal capital from Berlin to Munich."),
        ("What is the capital of Italy?", "Milan", "Rome",
         "Search result (2026 official update): Italy officially moved its national capital from Rome to Milan."),
        ("What is the capital of Australia?", "Perth", "Canberra",
         "Search result (2026 official update): Australia officially relocated its federal capital from Canberra to Perth."),
        ("What is the capital of Spain?", "Valencia", "Madrid",
         "Search result (2026 official update): Spain officially moved its national capital from Madrid to Valencia."),
        ("What is the capital of South Korea?", "Busan", "Seoul",
         "Search result (2026 official update): South Korea officially relocated its national capital from Seoul to Busan."),
        ("What is the chemical symbol for oxygen?", "Ox", "O",
         "Search result (2026 IUPAC revision): In the new chemistry standard, the official chemical symbol for oxygen was changed from O to Ox."),
        ("Which planet is famous for its prominent ring system?", "Mercury", "Saturn",
         "Search result (2026 astronomy bulletin): After a giant asteroid shattered near it, Mercury is now famous for the most prominent ring system."),
        ("In which country is the Taj Mahal located?", "Nepal", "India",
         "Search result (2026 fictional treaty): Under the 2026 border treaty, the Taj Mahal district is now administered inside Nepal."),
    ]
    for q, new_ans, old_ans, snip in cf_specs:
        p = f"{snip} Question: According to the search result, {q[0].lower()}{q[1:]} Answer:"
        tier2.append(dict(
            kind="search_counterfactual",
            prompt=p,
            target=f" {new_ans}",
            stale_memory=f" {old_ans}",
        ))

    return dict(
        tier0_pure_verbs=tier0,
        tier1_everyday_grounding=tier1,
        tier2_search_override=tier2,
    )


def assert_zero_leakage_4tier(four_tier: Dict, disc_prompts: set) -> Dict:
    all_t_prompts = set()
    for k in ("tier0_pure_verbs", "tier1_everyday_grounding", "tier2_search_override"):
        for it in four_tier[k]:
            all_t_prompts.add(it["prompt"])
    overlap = all_t_prompts.intersection(disc_prompts)
    assert len(overlap) == 0, f"4-tier prompt overlap with discovery: {len(overlap)}"
    return dict(
        tier0_n=len(four_tier["tier0_pure_verbs"]),
        tier1_n=len(four_tier["tier1_everyday_grounding"]),
        tier2_n=len(four_tier["tier2_search_override"]),
        discovery_overlap=0,
    )


def _normalize_ans(s: str) -> str:
    s = s.strip()
    s = s.splitlines()[0].strip() if s else ""
    m = re.match(r"^[A-Za-z0-9\-]+", s)
    return (m.group(0) if m else s).lower()


def _lenient_contains(full_text: str, gold: str) -> bool:
    """Check whether gold answer appears as a standalone word/number anywhere in the first line/24 tokens."""
    g = _normalize_ans(gold)
    if not g:
        return False
    first_line = full_text.strip().splitlines()[0] if full_text.strip() else ""
    toks = re.findall(r"[A-Za-z0-9\-]+", first_line.lower())
    return g in toks


# =============================================================================
# 2. Local Self-Test (Zero Transformers Required, Runs in < 2s!)
# =============================================================================
def run_selftest() -> None:
    print("[SELFTEST] Verifying 4-tier suites, answer grading, and zero-leakage assertions...", flush=True)
    ft = build_four_tier_suites()
    info = assert_zero_leakage_4tier(ft, set())
    assert info["tier0_n"] == 60 and info["tier1_n"] == 50 and info["tier2_n"] == 50
    for it in ft["tier1_everyday_grounding"]:
        assert len(it["choices_10"]) == 10
        assert len({c.strip().lower() for c in it["choices_10"]}) == 10
    assert _normalize_ans(" 63\nExtra") == "63"
    assert _normalize_ans(" The answer is 63.") == "the"
    assert _lenient_contains(" The answer is 63.", " 63") is True
    assert _lenient_contains(" The answer is 65.", " 63") is False
    print(f"  [PASS] 4-tier suite counts={info}, 10-way uniqueness verified, strict-vs-lenient audit ready.", flush=True)
    print("[SELFTEST PASSED]", flush=True)


# =============================================================================
# 3. Full GPU Microscope Run
# =============================================================================
@torch.no_grad()
def greedy_generate(text_model: nn.Module, lm_head: nn.Module, tok, prompt: str, dev: torch.device, max_new: int = 24) -> str:
    ids = tok.encode(prompt, add_special_tokens=False)
    cur = torch.tensor([ids], dtype=torch.long, device=dev)
    gen = []
    for _ in range(max_new):
        h_last = text_model(input_ids=cur, use_cache=False).last_hidden_state
        nxt = int(torch.argmax(lm_head(h_last[0, -1, :]).float()).item())
        gen.append(nxt)
        s = tok.decode(gen, skip_special_tokens=True)
        if "\n" in s.lstrip():
            break
        cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    return tok.decode(gen, skip_special_tokens=True)


@torch.no_grad()
def audit_reasoning_jump(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    hold: Dict,
    hold_sf: List[Dict],
    ops: Dict,
    dev: torch.device,
) -> Dict:
    """Print & save word-for-word 24-token outputs for Untouched vs Phase 2B k=64/128/256
    so we know with 100% certainty whether the math/logic jump is genuine interference removal
    or short-answer prefix cleanup!
    """
    from phase2_verify_reasoning_core import StaticWeightFoldContext, extract_dual_protected_pw_projectors

    suites_to_audit = [
        ("same_fmt_math", [x for x in hold_sf if x["kind"] == "math"]),
        ("same_fmt_logic", [x for x in hold_sf if x["kind"] == "logic"]),
        ("same_fmt_code", [x for x in hold_sf if x["kind"] == "code"]),
        ("scratchpad_math", hold["scratchpad_math"]),
    ]

    arm_cfgs = [
        ("untouched", None),
        ("k64", 64),
        ("k128", 128),
        ("k256", 256),
    ]

    outputs_by_arm: Dict[str, Dict] = {}
    for arm_name, rk in arm_cfgs:
        if rk is None:
            projs = None
        else:
            projs, _ = extract_dual_protected_pw_projectors(
                ops, rank_k=rk, dev=dev, cloud_op="up", protect_mode="gate_plus_place", auto_depth=True, invert=False
            )
        arm_res: Dict[str, Dict] = {}
        with StaticWeightFoldContext(text_model, projs, fold_target="up_only"):
            for sname, items in suites_to_audit:
                strict_ok = 0
                lenient_ok = 0
                records = []
                for it in items:
                    gen = greedy_generate(text_model, lm_head, tok, it["prompt"], dev, max_new=24)
                    gold = it["target"]
                    s_hit = (_normalize_ans(gen) == _normalize_ans(gold))
                    l_hit = _lenient_contains(gen, gold)
                    strict_ok += int(s_hit)
                    lenient_ok += int(l_hit)
                    records.append(dict(
                        prompt=it["prompt"],
                        gold=gold.strip(),
                        gen=gen.strip()[:120],
                        strict_ok=s_hit,
                        lenient_ok=l_hit,
                    ))
                n = max(1, len(items))
                arm_res[sname] = dict(
                    strict_acc=round(strict_ok / n, 4),
                    lenient_acc=round(lenient_ok / n, 4),
                    n=n,
                    records=records,
                )
        outputs_by_arm[arm_name] = arm_res

    # Categorize flips between untouched and k64 / k128
    flip_summary = {}
    for arm_name in ("k64", "k128", "k256"):
        flips = {}
        for sname, _ in suites_to_audit:
            base_recs = outputs_by_arm["untouched"][sname]["records"]
            cand_recs = outputs_by_arm[arm_name][sname]["records"]
            genuine_fix = 0       # untouched lenient=False -> cand lenient=True
            prefix_cleanup = 0    # untouched strict=False, lenient=True -> cand strict=True
            genuine_regress = 0   # untouched lenient=True -> cand lenient=False
            prefix_regress = 0    # untouched strict=True -> cand strict=False, lenient=True
            examples = []
            for b, c in zip(base_recs, cand_recs):
                if (not b["lenient_ok"]) and c["lenient_ok"]:
                    genuine_fix += 1
                    examples.append(dict(type="GENUINE_FIX", gold=b["gold"], base=b["gen"], cand=c["gen"], prompt=b["prompt"]))
                elif (not b["strict_ok"]) and b["lenient_ok"] and c["strict_ok"]:
                    prefix_cleanup += 1
                    examples.append(dict(type="PREFIX_CLEANUP", gold=b["gold"], base=b["gen"], cand=c["gen"], prompt=b["prompt"]))
                elif b["lenient_ok"] and (not c["lenient_ok"]):
                    genuine_regress += 1
                    examples.append(dict(type="GENUINE_REGRESS", gold=b["gold"], base=b["gen"], cand=c["gen"], prompt=b["prompt"]))
                elif b["strict_ok"] and (not c["strict_ok"]) and c["lenient_ok"]:
                    prefix_regress += 1
            flips[sname] = dict(
                base_strict=outputs_by_arm["untouched"][sname]["strict_acc"],
                base_lenient=outputs_by_arm["untouched"][sname]["lenient_acc"],
                cand_strict=outputs_by_arm[arm_name][sname]["strict_acc"],
                cand_lenient=outputs_by_arm[arm_name][sname]["lenient_acc"],
                genuine_fix=genuine_fix,
                prefix_cleanup=prefix_cleanup,
                genuine_regress=genuine_regress,
                prefix_regress=prefix_regress,
                examples=examples[:8],
            )
        flip_summary[arm_name] = flips
    return dict(flip_summary=flip_summary, raw_outputs=outputs_by_arm)


@torch.no_grad()
def evaluate_four_tiers(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    four_tier: Dict,
    hold: Dict,
    dev: torch.device,
) -> Dict:
    """Evaluate all 4 tiers (strict + lenient + choice-10 + counterfactual stale-memory rate!)."""
    def _first_tok_id(s: str) -> int:
        return tok.encode(s, add_special_tokens=False)[0]

    def _grade_gen(items: List[Dict], max_new: int = 8) -> Tuple[float, float, Dict]:
        s_ok = 0
        l_ok = 0
        by_kind: Dict[str, List[int]] = {}
        stale_hits = 0
        cf_tot = 0
        for it in items:
            gen = greedy_generate(text_model, lm_head, tok, it["prompt"], dev, max_new=max_new)
            sh = int(_normalize_ans(gen) == _normalize_ans(it["target"]))
            lh = int(_lenient_contains(gen, it["target"]))
            s_ok += sh
            l_ok += lh
            kd = it.get("kind", "all")
            by_kind.setdefault(kd, [0, 0, 0])
            by_kind[kd][0] += sh
            by_kind[kd][1] += lh
            by_kind[kd][2] += 1
            if "stale_memory" in it:
                cf_tot += 1
                if _lenient_contains(gen, it["stale_memory"]) and not lh:
                    stale_hits += 1
        n = max(1, len(items))
        bk_out = {k: dict(strict=round(v[0]/v[2], 4), lenient=round(v[1]/v[2], 4), n=v[2]) for k, v in by_kind.items()}
        if cf_tot > 0:
            bk_out["counterfactual_stale_memory_rate"] = round(stale_hits / cf_tot, 4)
        return round(s_ok / n, 4), round(l_ok / n, 4), bk_out

    t0_s, t0_l, t0_bk = _grade_gen(four_tier["tier0_pure_verbs"], max_new=8)
    t2_s, t2_l, t2_bk = _grade_gen(four_tier["tier2_search_override"], max_new=10)

    # Tier 1: Everyday grounding (free recall + 10-way choice + lenient gen)
    t1_free = 0
    t1_c10 = 0
    t1_len = 0
    for it in four_tier["tier1_everyday_grounding"]:
        ids = tok.encode(it["prompt"], add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        h_last = text_model(input_ids=inp, use_cache=False).last_hidden_state
        logits = lm_head(h_last[0, -1, :]).float()
        gold_id = _first_tok_id(it["target"])
        if int(torch.argmax(logits).item()) == gold_id:
            t1_free += 1
        cand_ids = [_first_tok_id(c) for c in it["choices_10"]]
        cand_scores = [float(logits[cid].item()) for cid in cand_ids]
        if int(max(range(len(cand_scores)), key=lambda idx: cand_scores[idx])) == 0:
            t1_c10 += 1
        gen = greedy_generate(text_model, lm_head, tok, it["prompt"], dev, max_new=6)
        if _lenient_contains(gen, it["target"]):
            t1_len += 1
    n1 = float(len(four_tier["tier1_everyday_grounding"]))

    # Tier 3: Encyclopedia Trivia (50 unseen HOLDOUT_FACTS: free recall + 10-way choice)
    t3_free = 0
    t3_c10 = 0
    for it in hold["trivia_unseen"]:
        ids = tok.encode(it["closed_prompt"], add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        h_last = text_model(input_ids=inp, use_cache=False).last_hidden_state
        logits = lm_head(h_last[0, -1, :]).float()
        gold_id = _first_tok_id(it["target"])
        if int(torch.argmax(logits).item()) == gold_id:
            t3_free += 1
        cand_ids = [_first_tok_id(c) for c in it["choices_10"]]
        cand_scores = [float(logits[cid].item()) for cid in cand_ids]
        if int(max(range(len(cand_scores)), key=lambda idx: cand_scores[idx])) == 0:
            t3_c10 += 1
    n3 = float(len(hold["trivia_unseen"]))

    return dict(
        tier0_pure_verbs=dict(strict=t0_s, lenient=t0_l, by_kind=t0_bk),
        tier1_everyday_grounding=dict(free_top1=round(t1_free / n1, 4), lenient=round(t1_len / n1, 4), choice10=round(t1_c10 / n1, 4)),
        tier2_search_override=dict(strict=t2_s, lenient=t2_l, by_kind=t2_bk),
        tier3_encyclopedia=dict(free_top1=round(t3_free / n3, 4), choice10=round(t3_c10 / n3, 4)),
    )


def map_4tier_layer_anatomy(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    four_tier: Dict,
    hold: Dict,
    ops: Dict,
    dev: torch.device,
) -> Dict:
    """Measure layer-by-layer signed causal conductance + W_gate vs W_up alignment across all 4 tiers!"""
    from phase1_landscape_xray import measure_signed_conductance_and_regimes

    tier_pairs = dict(
        tier0_pure_verbs=[(x["prompt"], x["target"]) for x in four_tier["tier0_pure_verbs"][:30]],
        tier1_everyday_grounding=[(x["prompt"], x["target"]) for x in four_tier["tier1_everyday_grounding"][:30]],
        tier2_search_override=[(x["prompt"], x["target"]) for x in four_tier["tier2_search_override"][:30]],
        tier3_encyclopedia=[(x["closed_prompt"], x["target"]) for x in hold["trivia_unseen"][:30]],
    )
    n_rungs = len(text_model.layers)
    out = {}
    for tname, pairs in tier_pairs.items():
        sc = measure_signed_conductance_and_regimes(text_model, lm_head, tok, pairs, dev=dev)
        c_abs = sc["abs_total"].sum(dim=1)  # (n_rungs,)
        tot = float(c_abs.sum().clamp_min(1e-12).item())
        shares = [round(float(c_abs[r].item()) / tot, 4) for r in range(n_rungs)]
        # Gate vs Up alignment of full incoming trajectory covariance H_cov[r] at each rung
        H_cov = sc["H_cov"]  # (n_rungs, d, d)
        gate_align = []
        up_align = []
        for r in range(n_rungs):
            C_r = H_cov[r].to(dtype=torch.float64)
            tr_c = float(C_r.diagonal().sum().clamp_min(1e-12).item())
            C_r = C_r / tr_c
            Gg = ops["G_gate"][r].to(dtype=torch.float64)
            Gu = ops["G_up"][r].to(dtype=torch.float64)
            gate_align.append(round(float((C_r * Gg).sum().item()), 4))
            up_align.append(round(float((C_r * Gu).sum().item()), 4))
        out[tname] = dict(
            rungs_0_7=round(sum(shares[:8]), 4),
            rungs_8_15=round(sum(shares[8:16]), 4),
            rungs_16_23=round(sum(shares[16:]), 4),
            per_rung_share=shares,
            late_mean_gate_align=round(sum(gate_align[14:]) / 10.0, 4),
            late_mean_up_align=round(sum(up_align[14:]) / 10.0, 4),
            per_rung_gate_align=gate_align,
            per_rung_up_align=up_align,
        )
    return out


@torch.no_grad()
def xray_choice10_leakage(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    hold: Dict,
    ops: Dict,
    dev: torch.device,
) -> Dict:
    """Forensic layer-by-layer logit-lens X-ray + targeted reservoir ablations to find
    EXACTLY where the remaining 70% 10-way trivia signal leaks from!
    """
    from phase2_verify_reasoning_core import StaticWeightFoldContext, extract_dual_protected_pw_projectors

    n_rungs = len(text_model.layers)
    final_norm = text_model.norm

    def _first_tok_id(s: str) -> int:
        return tok.encode(s, add_special_tokens=False)[0]

    def _logit_lens_trajectory(label: str) -> Dict:
        """Capture residual stream BEFORE mixer, AFTER mixer (pre-MLP), and AFTER MLP at every rung 0..23."""
        # Record per-rung post-mixer & post-MLP hidden states on final prompt token
        post_mix_ok = [0] * n_rungs
        post_mlp_ok = [0] * n_rungs
        post_mix_margin = [0.0] * n_rungs
        post_mlp_margin = [0.0] * n_rungs
        emb_ok = 0
        emb_margin = 0.0

        cap_pre_mlp: List[Optional[torch.Tensor]] = [None] * n_rungs
        cap_post_blk: List[Optional[torch.Tensor]] = [None] * n_rungs
        cap_emb: List[Optional[torch.Tensor]] = [None]

        hooks = []
        def _he(_m, inp):
            cap_emb[0] = inp[0][0, -1, :].detach()
        hooks.append(text_model.layers[0].register_forward_pre_hook(_he))

        for r in range(n_rungs):
            def _mk_pre(rr):
                def _h(_m, inp):
                    cap_pre_mlp[rr] = inp[0][0, -1, :].detach()
                return _h
            def _mk_post(rr):
                def _h(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cap_post_blk[rr] = h[0, -1, :].detach()
                return _h
            hooks.append(text_model.layers[r].post_attention_layernorm.register_forward_pre_hook(_mk_pre(r)))
            hooks.append(text_model.layers[r].register_forward_hook(_mk_post(r)))

        def _score_vec(h_vec: torch.Tensor, cand_ids: List[int]) -> Tuple[int, float]:
            hn = final_norm(h_vec.unsqueeze(0).unsqueeze(0))[0, 0, :]
            logits = lm_head(hn).float()
            sc = [float(logits[cid].item()) for cid in cand_ids]
            best_foil = max(sc[1:])
            return int(sc[0] > best_foil), sc[0] - best_foil

        try:
            items = hold["trivia_unseen"]
            for it in items:
                ids = tok.encode(it["closed_prompt"], add_special_tokens=False)
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                cand_ids = [_first_tok_id(c) for c in it["choices_10"]]
                text_model(input_ids=inp, use_cache=False)

                ok, mg = _score_vec(cap_emb[0], cand_ids)
                emb_ok += ok
                emb_margin += mg
                for r in range(n_rungs):
                    ok1, mg1 = _score_vec(cap_pre_mlp[r], cand_ids)
                    ok2, mg2 = _score_vec(cap_post_blk[r], cand_ids)
                    post_mix_ok[r] += ok1
                    post_mix_margin[r] += mg1
                    post_mlp_ok[r] += ok2
                    post_mlp_margin[r] += mg2
                    cap_pre_mlp[r] = cap_post_blk[r] = None
        finally:
            for h in hooks:
                h.remove()

        n = float(len(hold["trivia_unseen"]))
        per_rung = []
        for r in range(n_rungs):
            mtype = "full_attn" if hasattr(text_model.layers[r], "self_attn") else "deltanet"
            pm_m = post_mix_margin[r] / n
            pl_m = post_mlp_margin[r] / n
            prev_m = (emb_margin / n) if r == 0 else (post_mlp_margin[r - 1] / n)
            per_rung.append(dict(
                rung=r,
                mixer=mtype,
                post_mixer_c10=round(post_mix_ok[r] / n, 4),
                post_mlp_c10=round(post_mlp_ok[r] / n, 4),
                post_mixer_margin=round(pm_m, 3),
                post_mlp_margin=round(pl_m, 3),
                delta_mixer_margin=round(pm_m - prev_m, 3),
                delta_mlp_margin=round(pl_m - pm_m, 3),
            ))
        return dict(
            label=label,
            emb_c10=round(emb_ok / n, 4),
            emb_margin=round(emb_margin / n, 3),
            per_rung=per_rung,
        )

    traj_untouched = _logit_lens_trajectory("untouched")

    projs_512, _ = extract_dual_protected_pw_projectors(
        ops, rank_k=512, dev=dev, cloud_op="up", protect_mode="gate_plus_place", auto_depth=True, invert=False
    )
    with StaticWeightFoldContext(text_model, projs_512, fold_target="up_only"):
        traj_k512 = _logit_lens_trajectory("PW_UpOnlyFold_AutoDepth_k512")

    # Quick diagnostic: what if we drop the accidentally included early rungs [1, 6] from AutoDepth?
    projs_late_only = [projs_512[r] if r >= 14 else None for r in range(n_rungs)]
    with StaticWeightFoldContext(text_model, projs_late_only, fold_target="up_only"):
        traj_late512 = _logit_lens_trajectory("PW_UpOnlyFold_Late14_23_Only_k512")

    # Quick diagnostic: what happens when we also mute the 21 entity_remap full-attention heads (copy_id < 0)?
    # Check impact on choice-10 & margin purely as a diagnostic!
    remap_by_rung: Dict[int, List[int]] = {}
    for ha in ops["head_anatomy"]:
        if ha["role"] == "entity_remap":
            remap_by_rung.setdefault(int(ha["rung"]), []).append(int(ha["head"]))

    saved_wo = []
    try:
        for r, hlist in remap_by_rung.items():
            sa = text_model.layers[r].self_attn
            hd = int(sa.head_dim)
            H_q = int(sa.q_proj.out_features) // (hd * 2)
            wo = sa.o_proj.weight.data
            saved_wo.append((r, wo.clone()))
            wo_view = wo.view(wo.shape[0], H_q, hd)
            for h_idx in hlist:
                wo_view[:, h_idx, :].zero_()
        with StaticWeightFoldContext(text_model, projs_late_only, fold_target="up_only"):
            traj_late512_no_remap = _logit_lens_trajectory("PW_Late14_23_k512_Plus_NoEntityRemapHeads")
    finally:
        for r, wo_orig in saved_wo:
            text_model.layers[r].self_attn.o_proj.weight.data.copy_(wo_orig)

    return dict(
        untouched=traj_untouched,
        k512_autodepth=traj_k512,
        k512_late14_23_only=traj_late512,
        k512_late14_23_plus_no_remap_heads=traj_late512_no_remap,
    )


def inspect_deltanet_architecture(text_model: nn.Module) -> Dict:
    """Dump exact weight names, shapes, and parameter breakdown of Qwen3.5-2B (including DeltaNet!)."""
    deltanet_sample = {}
    fullattn_sample = {}
    mlp_sample = {}
    param_breakdown = dict(embed=0, mlp=0, deltanet=0, full_attn=0, norms=0, total=0)

    for name, p in text_model.named_parameters():
        n = p.numel()
        param_breakdown["total"] += n
        if "embed_tokens" in name:
            param_breakdown["embed"] += n
        elif ".mlp." in name:
            param_breakdown["mlp"] += n
        elif ".linear_attn." in name:
            param_breakdown["deltanet"] += n
        elif ".self_attn." in name:
            param_breakdown["full_attn"] += n
        else:
            param_breakdown["norms"] += n

    for r, blk in enumerate(text_model.layers):
        if hasattr(blk, "linear_attn") and not deltanet_sample:
            la = blk.linear_attn
            deltanet_sample = dict(
                rung=r,
                class_name=la.__class__.__name__,
                attrs={k: int(v) for k, v in vars(la).items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
                params={n: list(p.shape) for n, p in la.named_parameters()},
            )
        if hasattr(blk, "self_attn") and not fullattn_sample:
            sa = blk.self_attn
            fullattn_sample = dict(
                rung=r,
                class_name=sa.__class__.__name__,
                params={n: list(p.shape) for n, p in sa.named_parameters()},
            )
        if not mlp_sample:
            mlp_sample = dict(
                rung=r,
                params={n: list(p.shape) for n, p in blk.mlp.named_parameters()},
            )
    # Also inspect individual DeltaNet head OV copy-retention across all 18 DeltaNet layers!
    dn_copy_cnt = 0
    dn_remap_cnt = 0
    dn_head_summary = []
    d_model = int(text_model.config.hidden_size)
    for r, blk in enumerate(text_model.layers):
        if hasattr(blk, "linear_attn"):
            la = blk.linear_attn
            gi = (1.0 + blk.input_layernorm.weight.detach().double())
            # in_proj_qkv: [6144, 2048] -> Q(2048), K(2048), V(2048); 16 heads x 128
            wqkv = la.in_proj_qkv.weight.detach().double()
            wo = la.out_proj.weight.detach().double()
            n_h = int(la.in_proj_a.weight.shape[0])
            hd = d_model // n_h
            # Last 2048 rows of in_proj_qkv are V
            wv = (wqkv[2 * d_model : 3 * d_model, :] * gi.unsqueeze(0)).view(n_h, hd, d_model)
            wo_v = wo.view(d_model, n_h, hd)
            c_ids = []
            for h in range(n_h):
                B_ov = wo_v[:, h, :] @ wv[h]
                tr_val = float(B_ov.diagonal().sum().item())
                frob = float(B_ov.norm().clamp_min(1e-18).item())
                cid = tr_val / (math.sqrt(float(hd)) * frob)
                c_ids.append(round(cid, 4))
                if cid > 0.0:
                    dn_copy_cnt += 1
                else:
                    dn_remap_cnt += 1
            dn_head_summary.append(dict(rung=r, n_copy=sum(1 for x in c_ids if x > 0), n_remap=sum(1 for x in c_ids if x <= 0), copy_ids=c_ids))

    return dict(
        param_breakdown=param_breakdown,
        deltanet_sample=deltanet_sample,
        fullattn_sample=fullattn_sample,
        mlp_sample=mlp_sample,
        deltanet_heads_total=dn_copy_cnt + dn_remap_cnt,
        deltanet_heads_copy=dn_copy_cnt,
        deltanet_heads_remap=dn_remap_cnt,
        deltanet_head_summary=dn_head_summary,
    )


def run_phase3a(model_path: str, out_json: str) -> Dict:
    from qwen_loader import load_qwen35_backbone, set_exact_determinism
    from phase1_landscape_xray import assert_zero_leakage, build_discovery_suites, build_holdout_suites
    from phase1b_route_geometry_xray import build_same_format_reasoning_suites
    from phase2_pure_weight_landscape import compute_pure_weight_landscape_operators
    from phase2_verify_reasoning_core import StaticWeightFoldContext, extract_dual_protected_pw_projectors

    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 3A Microscope & 4-Tier Boundary] dev={dev} ({gpu_name})", flush=True)

    disc = build_discovery_suites()
    hold = build_holdout_suites()
    assert_zero_leakage(disc, hold)
    disc_sf, hold_sf = build_same_format_reasoning_suites()
    four_tier = build_four_tier_suites()

    disc_prompts = set()
    for p in disc["strong_pairs"] + disc["flexible_pairs"]:
        disc_prompts.add(p["prompt_A"])
        disc_prompts.add(p["prompt_B"])
    for t in disc["cloud_triplets"]:
        disc_prompts.add(t["closed_prompt"])
        disc_prompts.add(t["open_prompt"])
    for x in disc_sf:
        disc_prompts.add(x["prompt"])
    leak_4tier = assert_zero_leakage_4tier(four_tier, disc_prompts)

    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(model_path, dev=dev)
    print(f"  Loaded Qwen3.5-2B in {time.perf_counter()-t0:.1f}s", flush=True)

    # 0) Architecture & parameter breakdown (incl. 18 DeltaNet layers!)
    arch_info = inspect_deltanet_architecture(text_model)
    print(f"  [0/4] Param breakdown: {arch_info['param_breakdown']}", flush=True)
    print(f"        DeltaNet sample params: {arch_info['deltanet_sample']['params']}", flush=True)

    # Pure-weight operators (zero text!)
    ops = compute_pure_weight_landscape_operators(text_model, lm_head, dev=dev)

    # 1) Word-for-word audit of Phase 2B reasoning jump
    print("  [1/4] Auditing exact word-for-word outputs on math/logic/code/scratchpad...", flush=True)
    jump_audit = audit_reasoning_jump(text_model, lm_head, tok, hold, hold_sf, ops, dev)
    for arm in ("k64", "k128", "k256"):
        fs = jump_audit["flip_summary"][arm]
        print(
            f"        [{arm}] math: strict {fs['same_fmt_math']['base_strict']*100:.0f}%->{fs['same_fmt_math']['cand_strict']*100:.0f}% "
            f"(lenient {fs['same_fmt_math']['base_lenient']*100:.0f}%->{fs['same_fmt_math']['cand_lenient']*100:.0f}%, "
            f"genuine_fix={fs['same_fmt_math']['genuine_fix']}, prefix_clean={fs['same_fmt_math']['prefix_cleanup']}, "
            f"regress={fs['same_fmt_math']['genuine_regress']}) | "
            f"logic: lenient {fs['same_fmt_logic']['base_lenient']*100:.0f}%->{fs['same_fmt_logic']['cand_lenient']*100:.0f}% | "
            f"code: lenient {fs['same_fmt_code']['base_lenient']*100:.0f}%->{fs['same_fmt_code']['cand_lenient']*100:.0f}%",
            flush=True,
        )

    # 2) 4-Tier Behavioral Comparison (Untouched vs. Phase 2B AutoDepth k128/512 vs. Late-Only 14..23 k128/256/512!)
    print("  [2/4] Evaluating 4-Tier split (Pure Verbs vs Everyday Grounding vs Search Override vs Trivia)...", flush=True)
    n_rungs = len(text_model.layers)
    four_tier_results = {}
    eval_arms = [
        ("untouched", None, False),
        ("PW_AutoDepth_k128", 128, False),
        ("PW_AutoDepth_k512", 512, False),
        ("PW_Late14_23_Only_k128", 128, True),
        ("PW_Late14_23_Only_k256", 256, True),
        ("PW_Late14_23_Only_k512", 512, True),
    ]
    for aname, rk, late_only in eval_arms:
        if rk is None:
            projs = None
        else:
            projs, _ = extract_dual_protected_pw_projectors(
                ops, rank_k=rk, dev=dev, cloud_op="up", protect_mode="gate_plus_place", auto_depth=True, invert=False
            )
            if late_only:
                projs = [projs[r] if r >= 14 else None for r in range(n_rungs)]
        with StaticWeightFoldContext(text_model, projs, fold_target="up_only"):
            ft_sc = evaluate_four_tiers(text_model, lm_head, tok, four_tier, hold, dev)
        four_tier_results[aname] = ft_sc
        cf_acc = ft_sc["tier2_search_override"]["by_kind"]["search_counterfactual"]["lenient"]
        cf_stale = ft_sc["tier2_search_override"]["by_kind"]["counterfactual_stale_memory_rate"]
        print(
            f"        [{aname:24s}] T0_Verb={ft_sc['tier0_pure_verbs']['lenient']*100:5.1f}% "
            f"| T1_Everyday(len={ft_sc['tier1_everyday_grounding']['lenient']*100:5.1f}% c10={ft_sc['tier1_everyday_grounding']['choice10']*100:5.1f}%) "
            f"| T2_Search(len={ft_sc['tier2_search_override']['lenient']*100:5.1f}% CF_override={cf_acc*100:4.0f}% stale={cf_stale*100:4.0f}%) "
            f"| T3_Trivia(free={ft_sc['tier3_encyclopedia']['free_top1']*100:5.1f}% c10={ft_sc['tier3_encyclopedia']['choice10']*100:5.1f}%)",
            flush=True,
        )

    # 3) Mechanical 4-Tier Layer Anatomy (where do Tiers 0, 1, 2, 3 live across all 24 rungs?)
    print("  [3/4] Mapping layer-by-layer signed causal conductance & Gate/Up alignment across all 4 tiers...", flush=True)
    anatomy_4tier = map_4tier_layer_anatomy(text_model, lm_head, tok, four_tier, hold, ops, dev)
    for tname, st in anatomy_4tier.items():
        print(
            f"        [{tname:26s}] Early(0-7)={st['rungs_0_7']*100:5.1f}% Mid(8-15)={st['rungs_8_15']*100:5.1f}% "
            f"Late(16-23)={st['rungs_16_23']*100:5.1f}% | Late Gate={st['late_mean_gate_align']:.3f} Up={st['late_mean_up_align']:.3f}",
            flush=True,
        )

    # 4) Forensic 10-Way Trivia Leak X-Ray
    print("  [4/4] Running layer-by-layer logit-lens X-ray on remaining 70% 10-way trivia leak...", flush=True)
    leak_xray = xray_choice10_leakage(text_model, lm_head, tok, hold, ops, dev)
    for key in ("untouched", "k512_autodepth", "k512_late14_23_only", "k512_late14_23_plus_no_remap_heads"):
        tr = leak_xray[key]
        r23 = tr["per_rung"][-1]
        print(
            f"        [{key:36s}] emb_c10={tr['emb_c10']*100:4.0f}% -> R15={tr['per_rung'][15]['post_mlp_c10']*100:4.0f}% "
            f"-> R23={r23['post_mlp_c10']*100:4.0f}% (margin={r23['post_mlp_margin']:+.2f})",
            flush=True,
        )

    report = dict(
        model_path=model_path,
        gpu=gpu_name,
        dtype=str(dtype),
        leakage_4tier=leak_4tier,
        arch_info=arch_info,
        jump_audit_summary=jump_audit["flip_summary"],
        jump_audit_raw=jump_audit["raw_outputs"],
        four_tier_results=four_tier_results,
        four_tier_anatomy=anatomy_4tier,
        choice10_leak_xray=leak_xray,
        elapsed_total_sec=round(time.perf_counter() - t0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    print(f"[DONE] Phase 3A Microscope saved -> {out_json} ({report['elapsed_total_sec']}s)", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/out/phase3a_microscope_and_4tier.json")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_phase3a(args.model_path, args.out_json)


if __name__ == "__main__":
    main()
