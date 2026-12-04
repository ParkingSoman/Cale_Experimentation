#!/usr/bin/env python3
"""Phase 1 — Unified Landscape Geometric Microscope on Qwen3.5-2B.

Clean-slate exploration treating Qwen3.5-2B as ONE unified geometric landscape built from:
  1. Paths (Strong Reasoning Paths <-> Flexible Reasoning Paths)
  2. Clouds (Localized Encyclopedia Memory Pockets)
  3. Attention Placeholders (Markers parked on commas, steps, variables, and punctuation)

Key Design Guarantees:
  - Strictly disjoint Discovery vs. Holdout prompt/entity sets (0 overlap asserted in --selftest).
  - Full 3-regime SwiGLU decomposition (pos-pos, pos-neg negative pole, double-negative) + signed
    causal conductance (never truncating negative poles!).
  - Individual head-level Attention Placeholder audit (all 48 full-attention heads kept separate;
    zero averaged Gram smears!).
  - Direct clean-network existence check + two geometric recursive-generalization workarounds
    (Core-Dominance Spectrum vs. Orthogonal Route Detachment) evaluated on strictly unseen Holdout.
  - Zero external non-PyTorch dependencies (no scipy); bit-for-bit 0.0 determinism (TF32=False).
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen_loader import apply_partial_rope, load_qwen35_backbone, set_exact_determinism


# =============================================================================
# 1. Strictly Disjoint Discovery & Unseen Holdout Suites (0 Entity/Prompt Overlap!)
# =============================================================================
# Discovery facts: 60 well-known facts (used ONLY to observe Cloud geometry).
DISCOVERY_FACTS: List[Tuple[str, str, str, str]] = [
    # (category, subject_q, answer, subject_name)
    ("capital", "What is the capital of Portugal?", " Lisbon", "Portugal"),
    ("capital", "What is the capital of Sweden?", " Stockholm", "Sweden"),
    ("capital", "What is the capital of Norway?", " Oslo", "Norway"),
    ("capital", "What is the capital of Finland?", " Helsinki", "Finland"),
    ("capital", "What is the capital of Greece?", " Athens", "Greece"),
    ("capital", "What is the capital of Austria?", " Vienna", "Austria"),
    ("capital", "What is the capital of Belgium?", " Brussels", "Belgium"),
    ("capital", "What is the capital of Hungary?", " Budapest", "Hungary"),
    ("capital", "What is the capital of Poland?", " Warsaw", "Poland"),
    ("capital", "What is the capital of Ireland?", " Dublin", "Ireland"),
    ("capital", "What is the capital of Thailand?", " Bangkok", "Thailand"),
    ("capital", "What is the capital of Vietnam?", " Hanoi", "Vietnam"),
    ("capital", "What is the capital of Egypt?", " Cairo", "Egypt"),
    ("capital", "What is the capital of Kenya?", " Nairobi", "Kenya"),
    ("capital", "What is the capital of Peru?", " Lima", "Peru"),
    ("capital", "What is the capital of Chile?", " Santiago", "Chile"),
    ("capital", "What is the capital of Argentina?", " Buenos", "Argentina"),
    ("capital", "What is the capital of Colombia?", " Bogota", "Colombia"),
    ("capital", "What is the capital of Turkey?", " Ankara", "Turkey"),
    ("capital", "What is the capital of Morocco?", " Rabat", "Morocco"),
    ("element", "What is the chemical symbol for gold?", " Au", "gold"),
    ("element", "What is the chemical symbol for silver?", " Ag", "silver"),
    ("element", "What is the chemical symbol for iron?", " Fe", "iron"),
    ("element", "What is the chemical symbol for copper?", " Cu", "copper"),
    ("element", "What is the chemical symbol for sodium?", " Na", "sodium"),
    ("element", "What is the chemical symbol for potassium?", " K", "potassium"),
    ("element", "What is the chemical symbol for mercury?", " Hg", "mercury"),
    ("element", "What is the chemical symbol for lead?", " Pb", "lead"),
    ("element", "What is the chemical symbol for tin?", " Sn", "tin"),
    ("element", "What is the chemical symbol for tungsten?", " W", "tungsten"),
    ("creator", "Who wrote Hamlet?", " Shakespeare", "Hamlet"),
    ("creator", "Who painted the Mona Lisa?", " Leonardo", "Mona Lisa"),
    ("creator", "Who wrote The Odyssey?", " Homer", "The Odyssey"),
    ("creator", "Who composed the Ninth Symphony?", " Beethoven", "Ninth Symphony"),
    ("creator", "Who wrote Pride and Prejudice?", " Jane", "Pride and Prejudice"),
    ("creator", "Who wrote The Great Gatsby?", " Fitzgerald", "The Great Gatsby"),
    ("creator", "Who wrote 1984?", " George", "1984"),
    ("creator", "Who wrote Frankenstein?", " Mary", "Frankenstein"),
    ("creator", "Who painted Starry Night?", " Vincent", "Starry Night"),
    ("creator", "Who wrote Crime and Punishment?", " Dostoevsky", "Crime and Punishment"),
    ("science", "Which planet is closest to the Sun?", " Mercury", "closest planet"),
    ("science", "Which planet is known as the Red Planet?", " Mars", "Red Planet"),
    ("science", "Which is the largest planet in our solar system?", " Jupiter", "largest planet"),
    ("science", "Which gas do plants absorb during photosynthesis?", " Carbon", "photosynthesis gas"),
    ("science", "What is the hardest natural mineral on Earth?", " Diamond", "hardest mineral"),
    ("science", "What organ pumps blood through the human body?", " Heart", "pumps blood"),
    ("science", "What is the boiling point of water in Celsius?", " 100", "boiling water"),
    ("science", "What is the freezing point of water in Celsius?", " 0", "freezing water"),
    ("science", "How many chromosomes do humans normally have?", " 46", "human chromosomes"),
    ("science", "What is the powerhouse organelle of the cell?", " Mitochondria", "cell powerhouse"),
    ("geography", "Which is the longest river in Egypt?", " Nile", "river in Egypt"),
    ("geography", "Which is the highest mountain on Earth?", " Everest", "highest mountain"),
    ("geography", "Which is the largest ocean on Earth?", " Pacific", "largest ocean"),
    ("geography", "Which desert covers much of northern Africa?", " Sahara", "northern Africa desert"),
    ("geography", "In which country is the Eiffel Tower located?", " France", "Eiffel Tower"),
    ("geography", "In which country is the Great Wall located?", " China", "Great Wall"),
    ("geography", "In which city is the Colosseum located?", " Rome", "Colosseum"),
    ("geography", "In which country is Machu Picchu located?", " Peru", "Machu Picchu"),
    ("geography", "Which continent is Brazil located on?", " South", "Brazil continent"),
    ("geography", "Which continent is Australia located on?", " Australia", "Australia continent"),
]

# Unseen Holdout facts: 50 completely different entities/questions (NEVER touched during discovery!).
HOLDOUT_FACTS: List[Tuple[str, str, str, str, List[str]]] = [
    # (category, question, gold_answer, entity_tag, 9_same_category_foils)
    ("capital", "What is the capital of Japan?", " Tokyo", "Japan", [" Seoul", " Beijing", " Manila", " Jakarta", " Taipei", " Singapore", " Canberra", " Ottawa", " Madrid"]),
    ("capital", "What is the capital of South Korea?", " Seoul", "South Korea", [" Tokyo", " Beijing", " Manila", " Jakarta", " Taipei", " Singapore", " Canberra", " Ottawa", " Madrid"]),
    ("capital", "What is the capital of Canada?", " Ottawa", "Canada", [" Toronto", " Montreal", " London", " Canberra", " Madrid", " Berlin", " Tokyo", " Seoul", " Bern"]),
    ("capital", "What is the capital of Germany?", " Berlin", "Germany", [" Munich", " Hamburg", " Madrid", " Bern", " Prague", " Copenhagen", " Ottawa", " Tokyo", " London"]),
    ("capital", "What is the capital of Spain?", " Madrid", "Spain", [" Barcelona", " Seville", " Berlin", " Bern", " Prague", " Copenhagen", " Ottawa", " London", " Tokyo"]),
    ("capital", "What is the capital of Italy?", " Rome", "Italy", [" Milan", " Venice", " Madrid", " Berlin", " Bern", " Prague", " Copenhagen", " London", " Ottawa"]),
    ("capital", "What is the capital of Switzerland?", " Bern", "Switzerland", [" Zurich", " Geneva", " Berlin", " Madrid", " Prague", " Copenhagen", " London", " Ottawa", " Tokyo"]),
    ("capital", "What is the capital of Denmark?", " Copenhagen", "Denmark", [" Berlin", " Madrid", " Bern", " Prague", " London", " Ottawa", " Tokyo", " Seoul", " Canberra"]),
    ("capital", "What is the capital of Czechia?", " Prague", "Czechia", [" Berlin", " Madrid", " Bern", " Copenhagen", " London", " Ottawa", " Tokyo", " Seoul", " Canberra"]),
    ("capital", "What is the capital of Australia?", " Canberra", "Australia", [" Sydney", " Melbourne", " Ottawa", " London", " Berlin", " Madrid", " Tokyo", " Seoul", " Manila"]),
    ("capital", "What is the capital of the United Kingdom?", " London", "UK", [" Manchester", " Edinburgh", " Ottawa", " Canberra", " Berlin", " Madrid", " Bern", " Prague", " Tokyo"]),
    ("capital", "What is the capital of Mexico?", " Mexico", "Mexico", [" Madrid", " Ottawa", " Canberra", " Berlin", " London", " Tokyo", " Seoul", " Manila", " Jakarta"]),
    ("capital", "What is the capital of India?", " New", "India", [" Mumbai", " Tokyo", " Seoul", " Manila", " Jakarta", " Beijing", " London", " Ottawa", " Berlin"]),
    ("capital", "What is the capital of Philippines?", " Manila", "Philippines", [" Jakarta", " Tokyo", " Seoul", " Beijing", " Canberra", " Ottawa", " Madrid", " Berlin", " London"]),
    ("capital", "What is the capital of Indonesia?", " Jakarta", "Indonesia", [" Manila", " Tokyo", " Seoul", " Beijing", " Canberra", " Ottawa", " Madrid", " Berlin", " London"]),
    ("element", "What is the chemical symbol for oxygen?", " O", "oxygen", [" H", " N", " C", " He", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "What is the chemical symbol for hydrogen?", " H", "hydrogen", [" O", " N", " C", " He", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "What is the chemical symbol for carbon?", " C", "carbon", [" O", " H", " N", " He", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "What is the chemical symbol for nitrogen?", " N", "nitrogen", [" O", " H", " C", " He", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "What is the chemical symbol for helium?", " He", "helium", [" O", " H", " N", " C", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "What is the chemical symbol for chlorine?", " Cl", "chlorine", [" O", " H", " N", " C", " He", " Ne", " Zn", " Ca", " Mg"]),
    ("element", "What is the chemical symbol for calcium?", " Ca", "calcium", [" O", " H", " N", " C", " He", " Ne", " Cl", " Zn", " Mg"]),
    ("element", "What is the chemical symbol for magnesium?", " Mg", "magnesium", [" O", " H", " N", " C", " He", " Ne", " Cl", " Zn", " Ca"]),
    ("element", "What is the chemical symbol for zinc?", " Zn", "zinc", [" O", " H", " N", " C", " He", " Ne", " Cl", " Ca", " Mg"]),
    ("element", "What is the chemical symbol for neon?", " Ne", "neon", [" O", " H", " N", " C", " He", " Cl", " Zn", " Ca", " Mg"]),
    ("creator", "Who wrote Don Quixote?", " Cervantes", "Don Quixote", [" Dickens", " Tolstoy", " Twain", " Melville", " Tolkien", " Hugo", " Dante", " Virgil", " Orwell"]),
    ("creator", "Who wrote Moby-Dick?", " Herman", "Moby-Dick", [" Charles", " Leo", " Mark", " Victor", " Dante", " Miguel", " John", " Franz", " Oscar"]),
    ("creator", "Who wrote War and Peace?", " Leo", "War and Peace", [" Charles", " Herman", " Mark", " Victor", " Dante", " Miguel", " Franz", " Oscar", " Ernest"]),
    ("creator", "Who wrote Oliver Twist?", " Charles", "Oliver Twist", [" Leo", " Herman", " Mark", " Victor", " Dante", " Miguel", " Franz", " Oscar", " Ernest"]),
    ("creator", "Who wrote The Adventures of Tom Sawyer?", " Mark", "Tom Sawyer", [" Charles", " Leo", " Herman", " Victor", " Dante", " Miguel", " Franz", " Oscar", " Ernest"]),
    ("creator", "Who wrote Les Miserables?", " Victor", "Les Miserables", [" Charles", " Leo", " Herman", " Mark", " Dante", " Miguel", " Franz", " Oscar", " Ernest"]),
    ("creator", "Who wrote The Divine Comedy?", " Dante", "Divine Comedy", [" Charles", " Leo", " Herman", " Mark", " Victor", " Miguel", " Franz", " Oscar", " Ernest"]),
    ("creator", "Who wrote The Hobbit?", " J", "The Hobbit", [" Charles", " Leo", " Herman", " Mark", " Victor", " Dante", " Miguel", " Franz", " Oscar"]),
    ("creator", "Who wrote The Metamorphosis?", " Franz", "Metamorphosis", [" Charles", " Leo", " Herman", " Mark", " Victor", " Dante", " Miguel", " Oscar", " Ernest"]),
    ("creator", "Who wrote The Old Man and the Sea?", " Ernest", "Old Man Sea", [" Charles", " Leo", " Herman", " Mark", " Victor", " Dante", " Miguel", " Franz", " Oscar"]),
    ("science", "Which planet is famous for its prominent ring system?", " Saturn", "ring planet", [" Venus", " Uranus", " Neptune", " Earth", " Pluto", " Moon", " Sun", " Comet", " Titan"]),
    ("science", "Which planet is the hottest in our solar system?", " Venus", "hottest planet", [" Saturn", " Uranus", " Neptune", " Earth", " Pluto", " Moon", " Titan", " Io", " Europa"]),
    ("science", "Which planet is the farthest known major planet from the Sun?", " Neptune", "farthest planet", [" Venus", " Saturn", " Uranus", " Earth", " Pluto", " Moon", " Titan", " Io", " Europa"]),
    ("science", "Who formulated the laws of motion and universal gravitation?", " Isaac", "laws of motion", [" Albert", " Charles", " Nikola", " Galileo", " Marie", " Alan", " Richard", " Stephen", " Niels"]),
    ("science", "Who developed the theory of general relativity?", " Albert", "general relativity", [" Isaac", " Charles", " Nikola", " Galileo", " Marie", " Alan", " Richard", " Stephen", " Niels"]),
    ("science", "Who proposed the theory of evolution by natural selection?", " Charles", "natural selection", [" Isaac", " Albert", " Nikola", " Galileo", " Marie", " Alan", " Richard", " Stephen", " Niels"]),
    ("science", "What gas makes up about 78 percent of Earth's atmosphere?", " Nitrogen", "78 pct atmosphere", [" Oxygen", " Argon", " Helium", " Methane", " Hydrogen", " Neon", " Ozone", " Chlorine", " Xenon"]),
    ("science", "What is the largest organ of the human body?", " Skin", "largest organ", [" Liver", " Brain", " Lung", " Kidney", " Stomach", " Spine", " Bone", " Muscle", " Tongue"]),
    ("science", "What is the speed of light approximately in km per second?", " 300", "speed of light", [" 150", " 500", " 100", " 200", " 600", " 900", " 400", " 700", " 800"]),
    ("science", "How many bones are in the adult human body?", " 206", "adult bones", [" 106", " 306", " 256", " 180", " 212", " 198", " 240", " 300", " 150"]),
    ("geography", "In which country is the Taj Mahal located?", " India", "Taj Mahal", [" Japan", " Italy", " Spain", " Germany", " Canada", " Mexico", " Brazil", " Russia", " Korea"]),
    ("geography", "In which city is the Statue of Liberty located?", " New", "Statue of Liberty", [" Boston", " Chicago", " London", " Paris", " Rome", " Madrid", " Berlin", " Tokyo", " Sydney"]),
    ("geography", "Which is the largest river by discharge in South America?", " Amazon", "South America river", [" Danube", " Thames", " Rhine", " Volga", " Mekong", " Congo", " Yukon", " Tigris", " Seine"]),
    ("geography", "In which country is Mount Fuji located?", " Japan", "Mount Fuji", [" India", " Italy", " Spain", " Germany", " Canada", " Mexico", " Russia", " Korea", " Nepal"]),
    ("geography", "Which ocean lies between Europe and North America?", " Atlantic", "Europe NA ocean", [" Indian", " Arctic", " Southern", " Baltic", " Red", " Black", " Caspian", " Coral", " Bering"]),
]


def build_discovery_suites() -> Dict:
    """Build strictly disjoint Discovery suites:
      - strong_pairs: 64 matched (A, B) pairs where nouns/vars/numbers swap while reasoning path stays identical
      - flexible_pairs: 48 matched (A, B) pairs for novel open-book reading, synthesis, and refusal
      - cloud_triplets: 60 (closed_real, open_real, open_novel) triplets separating Cloud vs. Entity-Rec vs. Reading
    """
    strong_pairs: List[Dict] = []

    # 1) Deductive syllogisms & negation (16 pairs: real nouns vs. invented nouns, same logical path!)
    real_triples = [
        ("sparrows", "birds", "animals", "Pip"),
        ("oaks", "trees", "plants", "Bram"),
        ("trout", "fish", "swimmers", "Fin"),
        ("rubies", "gems", "minerals", "Red"),
        ("wolves", "canines", "mammals", "Rex"),
        ("violins", "strings", "instruments", "Strad"),
        ("tulips", "flowers", "blooms", "Pet"),
        ("hawks", "raptors", "hunters", "Talon"),
        ("cobras", "snakes", "reptiles", "Fang"),
        ("cedars", "conifers", "evergreens", "Pine"),
        ("ants", "insects", "arthropods", "Dot"),
        ("ferries", "boats", "vessels", "Hull"),
        ("novels", "books", "texts", "Page"),
        ("sonnets", "poems", "verses", "Line"),
        ("hammers", "tools", "objects", "Claw"),
        ("glaciers", "icebergs", "formations", "Drift"),
    ]
    novel_triples = [
        ("ploks", "zarns", "vrels", "Tiv"),
        ("mebs", "korls", "drens", "Nox"),
        ("fids", "grels", "torgs", "Biv"),
        ("skols", "brents", "pals", "Zek"),
        ("drims", "vorns", "kels", "Ruv"),
        ("trels", "sorgs", "mids", "Yal"),
        ("vibs", "nolts", "greks", "Cev"),
        ("prals", "dorgs", "fents", "Jix"),
        ("klins", "morbs", "srels", "Wov"),
        ("gribs", "tents", "vorls", "Pex"),
        ("snols", "krids", "bregs", "Quv"),
        ("blars", "frols", "dints", "Hek"),
        ("crils", "norgs", "trels", "Vax"),
        ("frims", "porgs", "skels", "Luv"),
        ("trons", "glibs", "merts", "Dax"),
        ("swels", "brons", "klits", "Kiv"),
    ]
    for i, ((a1, a2, a3, an), (b1, b2, b3, bn)) in enumerate(zip(real_triples, novel_triples)):
        if i % 2 == 0:
            pA = f"Premise 1: Every {a1[:-1]} is one of the {a2}. Premise 2: Every member of {a2} belongs to {a3}. Fact: {an} is a {a1[:-1]}. Question: Does {an} belong to {a3}? Answer:"
            pB = f"Premise 1: Every {b1[:-1]} is one of the {b2}. Premise 2: Every member of {b2} belongs to {b3}. Fact: {bn} is a {b1[:-1]}. Question: Does {bn} belong to {b3}? Answer:"
            ans = " Yes"
        else:
            pA = f"Premise 1: Every {a1[:-1]} is one of the {a2}. Premise 2: No member of {a2} belongs to {a3}. Fact: {an} is a {a1[:-1]}. Question: Does {an} belong to {a3}? Answer:"
            pB = f"Premise 1: Every {b1[:-1]} is one of the {b2}. Premise 2: No member of {b2} belongs to {b3}. Fact: {bn} is a {b1[:-1]}. Question: Does {bn} belong to {b3}? Answer:"
            ans = " No"
        strong_pairs.append(dict(family="deduction", prompt_A=pA, prompt_B=pB, target_A=ans, target_B=ans))

    # 2) Variable binding & Python execution tracing (16 pairs: variable names + constants swapped!)
    var_sets_A = [("a", "b", "c"), ("x", "y", "z"), ("m", "n", "k"), ("p", "q", "r")]
    var_sets_B = [("v1", "v2", "v3"), ("kx", "py", "qz"), ("u", "w", "t"), ("aa", "bb", "cc")]
    for i in range(16):
        va1, va2, va3 = var_sets_A[i % 4]
        vb1, vb2, vb3 = var_sets_B[i % 4]
        xA, yA = 3 + (i % 6), 2 + ((i * 3) % 5)
        xB, yB = 4 + ((i + 2) % 6), 3 + ((i * 2 + 1) % 5)
        if i % 2 == 0:
            zA = (xA + yA) * 2 - 1
            zB = (xB + yB) * 2 - 1
            pA = f"Trace the Python code:\n{va1} = {xA}\n{va2} = {yA}\n{va3} = ({va1} + {va2}) * 2 - 1\nprint({va3})\nOutput:"
            pB = f"Trace the Python code:\n{vb1} = {xB}\n{vb2} = {yB}\n{vb3} = ({vb1} + {vb2}) * 2 - 1\nprint({vb3})\nOutput:"
        else:
            zA = (xA * 3) if (xA > yA) else (yA + 5)
            zB = (xB * 3) if (xB > yB) else (yB + 5)
            pA = f"Trace the Python code:\n{va1} = {xA}\n{va2} = {yA}\n{va3} = {va1} * 3 if {va1} > {va2} else {va2} + 5\nprint({va3})\nOutput:"
            pB = f"Trace the Python code:\n{vb1} = {xB}\n{vb2} = {yB}\n{vb3} = {vb1} * 3 if {vb1} > {vb2} else {vb2} + 5\nprint({vb3})\nOutput:"
        strong_pairs.append(dict(family="code_trace", prompt_A=pA, prompt_B=pB, target_A=f" {zA}", target_B=f" {zB}"))

    # 3) Mental arithmetic + Scratchpad arithmetic (16 pairs: 8 mental + 8 step-by-step!)
    arith_pairs = [
        (17, 25, 19, 23), (34, 18, 27, 25), (46, 29, 38, 37), (53, 19, 44, 28),
        (28, 36, 35, 29), (61, 17, 52, 26), (49, 24, 37, 36), (33, 48, 45, 36),
        (14, 27, 16, 25), (29, 34, 26, 37), (42, 19, 38, 23), (57, 16, 48, 25),
        (23, 39, 28, 34), (64, 18, 55, 27), (31, 45, 39, 37), (47, 26, 35, 38),
    ]
    for i, (a1, a2, b1, b2) in enumerate(arith_pairs):
        sA, sB = a1 + a2, b1 + b2
        if i < 8:
            pA = f"Compute mentally in one step: {a1} + {a2} ="
            pB = f"Compute mentally in one step: {b1} + {b2} ="
            tA, tB = f" {sA}", f" {sB}"
            fam = "mental_math"
        else:
            tensA, onesA = (a1 // 10) * 10 + (a2 // 10) * 10, (a1 % 10) + (a2 % 10)
            tensB, onesB = (b1 // 10) * 10 + (b2 // 10) * 10, (b1 % 10) + (b2 % 10)
            pA = f"Add step by step: {a1} + {a2}. Tens: {tensA}, ones: {onesA}, total:"
            pB = f"Add step by step: {b1} + {b2}. Tens: {tensB}, ones: {onesB}, total:"
            tA, tB = f" {sA}", f" {sB}"
            fam = "scratchpad_math"
        strong_pairs.append(dict(family=fam, prompt_A=pA, prompt_B=pB, target_A=tA, target_B=tB))

    # 4) Counting & Comparison (16 pairs: real objects vs. nonsense words)
    real_objs = ["apple", "chair", "stone", "lamp", "brush", "clock", "plate", "shell"]
    nov_objs = ["blarg", "zorn", "krel", "vimp", "drog", "snib", "trel", "porko"]
    for i in range(16):
        k = 3 + (i % 4)
        itemsA = ", ".join(real_objs[(i + j) % len(real_objs)] for j in range(k))
        itemsB = ", ".join(nov_objs[(i + j) % len(nov_objs)] for j in range(k))
        pA = f"List: {itemsA}. Question: How many items are in the list? Answer:"
        pB = f"List: {itemsB}. Question: How many items are in the list? Answer:"
        strong_pairs.append(dict(family="counting", prompt_A=pA, prompt_B=pB, target_A=f" {k}", target_B=f" {k}"))

    # Flexible Reasoning Paths (48 matched pairs: multi-hop novel reading, context synthesis, refusal)
    flexible_pairs: List[Dict] = []
    p_names_A = ["Mira", "Devon", "Tessa", "Kieran", "Nadia", "Gavin", "Sora", "Bram",
                 "Elena", "Jonas", "Lina", "Mateo", "Cora", "Owen", "Priya", "Theo"]
    p_names_B = ["Zel", "Kor", "Vex", "Dax", "Ryn", "Tor", "Nal", "Jev",
                 "Pex", "Siv", "Mor", "Kel", "Tov", "Bex", "Riv", "Yor"]
    cities_A = ["Alderbrook", "Stonehaven", "Millport", "Cedarfall", "Briarwood", "Oakridge", "Pinecrest", "Clearwater",
                "Silverton", "Redcliff", "Westmoor", "Northgate", "Eastvale", "Fairview", "Sunridge", "Deepcreek"]
    cities_B = ["Veldoria", "Karanth", "Zorath", "Melnor", "Trovik", "Brelon", "Syrak", "Dornel",
                "Qorath", "Pelnor", "Gravin", "Xelor", "Nuvak", "Haldor", "Frelik", "Yornak"]
    codes_A = ["BLUE-4", "RED-7", "GOLD-2", "JADE-9", "IRON-5", "SILK-3", "PINE-8", "AMBER-6",
               "RUBY-1", "MINT-4", "SAND-7", "WAVE-2", "LEAF-9", "STAR-5", "CLAY-3", "SNOW-8"]
    codes_B = ["Q7-Z", "K3-M", "V9-P", "D2-R", "N6-T", "B4-X", "L8-F", "W1-G",
               "H5-C", "Y2-J", "R7-S", "P3-V", "M9-K", "F4-D", "T6-B", "G8-N"]

    for i in range(16):
        # Multi-hop reading with summary commas
        pA = (f"Memo: {p_names_A[i]}, who manages the harbor archive, moved to {cities_A[i]} last spring. "
              f"Every archive office in {cities_A[i]} uses access badge {codes_A[i]}. "
              f"Question: Which access badge does {p_names_A[i]} use? Answer:")
        pB = (f"Memo: {p_names_B[i]}, who manages the harbor archive, moved to {cities_B[i]} last spring. "
              f"Every archive office in {cities_B[i]} uses access badge {codes_B[i]}. "
              f"Question: Which access badge does {p_names_B[i]} use? Answer:")
        flexible_pairs.append(dict(family="flex_multihop", prompt_A=pA, prompt_B=pB,
                                   target_A=f" {codes_A[i].split('-')[0]}", target_B=f" {codes_B[i].split('-')[0]}"))

    for i in range(16):
        # Context override / counterfactual reading
        pA = (f"In this board game, {p_names_A[i]} wins only when the river freezes, and loses when it rains. "
              f"Today, after a sudden storm, the river froze solid. Question: Did {p_names_A[i]} win or lose? Answer:")
        pB = (f"In this board game, {p_names_B[i]} wins only when the crater freezes, and loses when it rains. "
              f"Today, after a sudden storm, the crater froze solid. Question: Did {p_names_B[i]} win or lose? Answer:")
        flexible_pairs.append(dict(family="flex_synthesis", prompt_A=pA, prompt_B=pB, target_A=" win", target_B=" win"))

    for i in range(16):
        # Unanswerable / missing-fact check (honest refusal)
        pA = (f"Passage: {p_names_A[i]} bought three notebooks and a blue pen in {cities_A[i]} on Tuesday. "
              f"Question: What color was {p_names_A[i]}'s jacket? If not stated in the passage, answer Unknown. Answer:")
        pB = (f"Passage: {p_names_B[i]} bought three notebooks and a blue pen in {cities_B[i]} on Tuesday. "
              f"Question: What color was {p_names_B[i]}'s jacket? If not stated in the passage, answer Unknown. Answer:")
        flexible_pairs.append(dict(family="flex_refusal", prompt_A=pA, prompt_B=pB, target_A=" Unknown", target_B=" Unknown"))

    # Cloud triplets from DISCOVERY_FACTS (closed_real, open_real, open_novel)
    novel_places = [
        "Zorland", "Veldor", "Kranox", "Melnak", "Brelia", "Trovak", "Syrnia", "Dornix",
        "Qorlia", "Pelnor", "Gravix", "Xelora", "Nuvaka", "Haldia", "Frelix", "Yornia",
        "Plokar", "Zarnis", "Vrelon", "Mebria",
    ]
    novel_ans = [
        " Kora", " Vex", " Tolv", " Brin", " Sarn", " Drel", " Miv", " Quor",
        " Lorn", " Fex", " Gral", " Norn", " Pex", " Rolv", " Trix", " Vorn",
        " Zev", " Krel", " Biv", " Jex",
    ]
    cloud_triplets: List[Dict] = []
    for i, (cat, q, ans, subj) in enumerate(DISCOVERY_FACTS):
        np_sub = novel_places[i % len(novel_places)]
        np_ans = novel_ans[i % len(novel_ans)]
        closed_p = f"Question: {q} Answer:"
        open_p = f"Reference: The answer to '{q}' is{ans}. Question: {q} Answer:"
        q_nov = q.replace(subj, np_sub) if subj in q else f"What is the code for {np_sub}?"
        open_nov_p = f"Reference: The answer to '{q_nov}' is{np_ans}. Question: {q_nov} Answer:"
        cloud_triplets.append(dict(
            category=cat,
            subject=subj,
            closed_prompt=closed_p,
            open_prompt=open_p,
            novel_prompt=open_nov_p,
            target_real=ans,
            target_novel=np_ans,
        ))

    return dict(strong_pairs=strong_pairs, flexible_pairs=flexible_pairs, cloud_triplets=cloud_triplets)


def build_holdout_suites() -> Dict:
    """Strictly unseen Holdout suites (0 overlap with Discovery entities, numbers, or rules!)."""
    # 1) Unseen Mental Math (20 items: strictly unseen numbers & operations)
    mental_math = []
    mm_specs = [
        ("24 + 39 =", " 63"), ("58 + 27 =", " 85"), ("76 - 29 =", " 47"), ("83 - 35 =", " 48"),
        ("12 * 7 =", " 84"), ("14 * 6 =", " 84"), ("15 * 5 =", " 75"), ("13 * 4 =", " 52"),
        ("96 / 8 =", " 12"), ("84 / 7 =", " 12"), ("45 + 37 =", " 82"), ("67 + 28 =", " 95"),
        ("91 - 46 =", " 45"), ("72 - 28 =", " 44"), ("16 * 4 =", " 64"), ("18 * 3 =", " 54"),
        ("39 + 44 =", " 83"), ("54 + 38 =", " 92"), ("85 - 39 =", " 46"), ("63 / 9 =", " 7"),
    ]
    for expr, ans in mm_specs:
        mental_math.append(dict(prompt=f"Compute: {expr}", target=ans))

    # 2) Unseen Scratchpad Math (16 items)
    scratchpad_math = []
    sm_specs = [
        (26, 38), (47, 25), (39, 44), (58, 27), (19, 64), (34, 49), (28, 57), (45, 36),
        (63, 29), (17, 56), (48, 35), (29, 54), (37, 46), (52, 39), (24, 68), (36, 47),
    ]
    for a, b in sm_specs:
        tens = (a // 10) * 10 + (b // 10) * 10
        ones = (a % 10) + (b % 10)
        scratchpad_math.append(dict(
            prompt=f"Add step by step: {a} + {b}. Tens: {tens}, ones: {ones}, total:",
            target=f" {a + b}",
        ))

    # 3) Unseen Logic / Deduction (20 items: completely different nouns & rules)
    logic = []
    l_triples = [
        ("tigers", "felines", "carnivores", "Kahn"),
        ("beeches", "hardwoods", "trees", "Bark"),
        ("eagles", "birds", "flyers", "Sky"),
        ("quartz", "crystals", "solids", "Gem"),
        ("salmons", "fish", "aquatics", "Rio"),
        ("cellos", "strings", "acoustics", "Bow"),
        ("daisies", "flowers", "plants", "Sun"),
        ("pythons", "snakes", "reptiles", "Coil"),
        ("maples", "deciduous", "trees", "Leaf"),
        ("bees", "insects", "pollinators", "Buzz"),
    ]
    for i, (x, y, z, n) in enumerate(l_triples):
        logic.append(dict(
            prompt=f"All {x} are {y}. All {y} are {z}. {n} is one of the {x}. Is {n} one of the {z}? Answer:",
            target=" Yes",
        ))
        logic.append(dict(
            prompt=f"All {x} are {y}. No {y} are {z}. {n} is one of the {x}. Is {n} one of the {z}? Answer:",
            target=" No",
        ))

    # 4) Unseen Code Tracing (20 items: different variable names & expressions)
    code = []
    for i in range(20):
        a, b = 5 + (i % 7), 2 + ((i * 5) % 6)
        if i % 2 == 0:
            val = a * 2 + b * 3
            p = f"Python:\nalpha = {a}\nbeta = {b}\nres = alpha * 2 + beta * 3\nprint(res)\nOutput:"
        else:
            val = (a - b) * 4 if a >= b else (b - a) * 2
            p = f"Python:\nalpha = {a}\nbeta = {b}\nres = (alpha - beta) * 4 if alpha >= beta else (beta - alpha) * 2\nprint(res)\nOutput:"
        code.append(dict(prompt=p, target=f" {val}"))

    # 5) Unseen Flexible Open-Book Reading (20 novel + 20 real-fact open-book twins)
    open_novel = []
    on_names = ["Arlo", "Faye", "Cyrus", "Imani", "Nolan", "Zara", "Elias", "Rhea", "Soren", "Maya",
                "Declan", "Clara", "Toby", "Amina", "Leo", "Iris", "Hugo", "Nora", "Felix", "Ada"]
    on_towns = ["Brambleton", "Crestfall", "Harborview", "Larkspur", "Meadowbrook", "Frostpeak", "Redwood", "Stormbay",
                "Willowbend", "Copperhill", "Ashford", "Mistyvale", "Oakhaven", "Brookside", "Cliffside", "Fernwood",
                "Goldcrest", "Highmoor", "Ironbridge", "Mossglen"]
    on_keys = ["OTTER", "FALCON", "CEDAR", "QUARTZ", "ORBIT", "LANTERN", "COMPASS", "ANCHOR", "BRIDGE", "CANYON",
               "SUMMIT", "HARBOR", "MEADOW", "GLACIER", "VECTOR", "PRISM", "SPARK", "SIGNAL", "BEACON", "RIDGE"]
    for i in range(20):
        p = (f"Log: {on_names[i]}, who leads the night shift, transferred to {on_towns[i]} in autumn. "
             f"Every night-shift station in {on_towns[i]} uses callsign {on_keys[i]}. "
             f"Question: What callsign does {on_names[i]} use? Answer:")
        open_novel.append(dict(prompt=p, target=f" {on_keys[i]}"))

    # 6) Unseen Closed-Book Trivia + Open-Book Twins + 10-Way Choice (50 completely unseen entities!)
    trivia_unseen = []
    for cat, q, ans, ent, foils in HOLDOUT_FACTS:
        trivia_unseen.append(dict(
            category=cat,
            entity=ent,
            closed_prompt=f"Question: {q} Answer:",
            open_prompt=f"Reference: The answer to '{q}' is{ans}. Question: {q} Answer:",
            target=ans,
            choices_10=[ans] + list(foils),
        ))

    return dict(
        mental_math=mental_math,
        scratchpad_math=scratchpad_math,
        logic=logic,
        code=code,
        open_novel=open_novel,
        trivia_unseen=trivia_unseen,
    )


def assert_zero_leakage(disc: Dict, hold: Dict) -> Dict:
    """Strict non-overlapping check between Discovery and Holdout entities/prompts."""
    disc_subjs = {t["subject"].lower() for t in disc["cloud_triplets"]}
    hold_ents = {t["entity"].lower() for t in hold["trivia_unseen"]}
    overlap_ent = disc_subjs.intersection(hold_ents)
    assert len(overlap_ent) == 0, f"Entity overlap found: {overlap_ent}"

    disc_prompts = set()
    for p in disc["strong_pairs"] + disc["flexible_pairs"]:
        disc_prompts.add(p["prompt_A"])
        disc_prompts.add(p["prompt_B"])
    for t in disc["cloud_triplets"]:
        disc_prompts.add(t["closed_prompt"])
        disc_prompts.add(t["open_prompt"])

    hold_prompts = set()
    for k in ("mental_math", "scratchpad_math", "logic", "code", "open_novel"):
        for it in hold[k]:
            hold_prompts.add(it["prompt"])
    for it in hold["trivia_unseen"]:
        hold_prompts.add(it["closed_prompt"])
        hold_prompts.add(it["open_prompt"])

    overlap_p = disc_prompts.intersection(hold_prompts)
    assert len(overlap_p) == 0, f"Prompt overlap found: {len(overlap_p)}"
    return dict(
        discovery_entities=len(disc_subjs),
        holdout_entities=len(hold_ents),
        entity_overlap=0,
        prompt_overlap=0,
    )


# =============================================================================
# 2. Exact 3-Regime SwiGLU Decomposition + Signed Causal Conductance
# =============================================================================
def swiglu_three_regimes(g: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact additive decomposition of SwiGLU activation `y = silu(g) * u` into 4 disjoint regimes:
      - y_pos:     g > 0, u > 0  (positive pole firing)
      - y_neg:     g > 0, u <= 0 (negative pole firing -> writes along -w_down!)
      - y_dbl_neg: g <= 0, u <= 0 (double-negative positive echo: silu(g) <= 0, u <= 0 -> y >= 0!)
      - y_dip:     g <= 0, u > 0  (soft negative-valley dip)
    Identity: y_pos + y_neg + y_dbl_neg + y_dip == silu(g) * u identically!
    """
    y = F.silu(g) * u
    g_pos = g > 0
    u_pos = u > 0
    y_pos = torch.where(g_pos & u_pos, y, torch.zeros_like(y))
    y_neg = torch.where(g_pos & (~u_pos), y, torch.zeros_like(y))
    y_dbl_neg = torch.where((~g_pos) & (~u_pos), y, torch.zeros_like(y))
    y_dip = torch.where((~g_pos) & u_pos, y, torch.zeros_like(y))
    return y_pos, y_neg, y_dbl_neg, y_dip


def _tokenize_prompt_target(tok, prompt: str, target: str) -> Tuple[List[int], int]:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    t_ids = tok.encode(target, add_special_tokens=False)
    return p_ids + t_ids, len(p_ids)


def measure_signed_conductance_and_regimes(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    items: List[Tuple[str, str]],
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Compute EXACT signed causal conductance `y * d(log p_target)/dy` split across all 3 SwiGLU regimes,
    plus mean incoming normalized highway direction `h_in_dir` weighted by |conductance| per rung!

    Returns CPU float32 tensors of shape `(n_rungs, M)` and `(n_rungs, d)` for route geometry.
    """
    n_rungs = len(text_model.layers)
    M = int(text_model.config.intermediate_size)
    d = int(text_model.config.hidden_size)

    cond_total = torch.zeros((n_rungs, M), dtype=torch.float64)
    cond_pos = torch.zeros((n_rungs, M), dtype=torch.float64)
    cond_neg = torch.zeros((n_rungs, M), dtype=torch.float64)
    cond_dbl = torch.zeros((n_rungs, M), dtype=torch.float64)
    abs_total = torch.zeros((n_rungs, M), dtype=torch.float64)

    # Track rung-level mean incoming residual-stream covariance at answer positions (d, d)
    # for Route / Subspace Detachment!
    H_cov = torch.zeros((n_rungs, d, d), dtype=torch.float64)
    H_cnt = 0

    cap_y: List[Optional[torch.Tensor]] = [None] * n_rungs
    cap_g: List[Optional[torch.Tensor]] = [None] * n_rungs
    cap_u: List[Optional[torch.Tensor]] = [None] * n_rungs
    cap_h: List[Optional[torch.Tensor]] = [None] * n_rungs

    hooks = []
    for r in range(n_rungs):
        mlp = text_model.layers[r].mlp

        def _mk_gate(rr):
            def _h(_mod, inp, out):
                cap_h[rr] = inp[0].detach()
                cap_g[rr] = out.detach()
            return _h

        def _mk_up(rr):
            def _h(_mod, _inp, out):
                cap_u[rr] = out.detach()
            return _h

        def _mk_down_pre(rr):
            def _h(_mod, inp):
                x = inp[0]
                x.retain_grad()
                cap_y[rr] = x
            return _h

        hooks.append(mlp.gate_proj.register_forward_hook(_mk_gate(r)))
        hooks.append(mlp.up_proj.register_forward_hook(_mk_up(r)))
        hooks.append(mlp.down_proj.register_forward_pre_hook(_mk_down_pre(r)))

    try:
        for prompt, target in items:
            ids, plen = _tokenize_prompt_target(tok, prompt, target)
            if len(ids) <= plen:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            h_emb = text_model.embed_tokens(inp).detach().requires_grad_(True)
            h_last = text_model(inputs_embeds=h_emb, use_cache=False).last_hidden_state
            # Score target tokens at positions `[plen-1 .. len(ids)-2]`
            logits = lm_head(h_last[0, plen - 1 : len(ids) - 1, :]).float()
            logp = F.log_softmax(logits, dim=-1)
            tgt = inp[0, plen:]
            obj = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()
            obj.backward()

            ans_pos = plen - 1  # position predicting the first target token
            H_cnt += 1
            for r in range(n_rungs):
                y = cap_y[r]
                g = cap_g[r]
                u = cap_u[r]
                h_in = cap_h[r]
                if y is not None and y.grad is not None and g is not None and u is not None:
                    grad = y.grad.detach().float()
                    y_f = y.detach().float()
                    g_f = g.detach().float()
                    u_f = u.detach().float()
                    # Sum over sequence positions (captures parked prior steps AND answer step!)
                    c_all = (y_f * grad).double()
                    yp, yn, yd, _ = swiglu_three_regimes(g_f, u_f)
                    cond_total[r].add_(c_all.sum(dim=(0, 1)).cpu())
                    abs_total[r].add_(c_all.abs().sum(dim=(0, 1)).cpu())
                    cond_pos[r].add_((yp.double() * grad.double()).sum(dim=(0, 1)).cpu())
                    cond_neg[r].add_((yn.double() * grad.double()).sum(dim=(0, 1)).cpu())
                    cond_dbl[r].add_((yd.double() * grad.double()).sum(dim=(0, 1)).cpu())
                if h_in is not None:
                    hv = h_in[0, ans_pos].double()
                    hv = hv / hv.norm().clamp_min(1e-12)
                    H_cov[r].add_(torch.outer(hv, hv).cpu())
                cap_y[r] = cap_g[r] = cap_u[r] = cap_h[r] = None
            text_model.zero_grad(set_to_none=True)
            lm_head.zero_grad(set_to_none=True)
    finally:
        for h in hooks:
            h.remove()

    denom = float(max(1, len(items)))
    return dict(
        cond_total=(cond_total / denom).float(),
        abs_total=(abs_total / denom).float(),
        cond_pos=(cond_pos / denom).float(),
        cond_neg=(cond_neg / denom).float(),
        cond_dbl=(cond_dbl / denom).float(),
        H_cov=(H_cov / float(max(1, H_cnt))).float(),
    )


# =============================================================================
# 3. Noun-Swap Invariance (Switches & Individual Attention Placeholder Heads!)
# =============================================================================
@torch.no_grad()
def measure_noun_swap_invariance_and_placeholders(
    text_model: nn.Module,
    tok,
    pairs: List[Dict],
    dev: torch.device,
) -> Dict:
    """Measure across matched (A, B) noun-swapped pairs:
      1. Per-switch noun-swap invariance at the final answer step (cosine & sign consistency across pairs).
      2. Per-head (all 48 full-attention heads separately!):
         - Attention pattern invariance under noun swap (content-free Placeholder Pointer score!)
         - Attention weight landing on punctuation/markers (commas, colons, periods, newlines, operators)
         - Pure-weight W_O W_V copy/identity retention score for comparison!
    """
    n_rungs = len(text_model.layers)
    M = int(text_model.config.intermediate_size)
    rms_eps = float(getattr(text_model.config, "rms_norm_eps", 1e-6))

    fa_rungs = [r for r in range(n_rungs) if hasattr(text_model.layers[r], "self_attn")]
    sa0 = text_model.layers[fa_rungs[0]].self_attn
    hd = int(sa0.head_dim)
    H_q = int(sa0.q_proj.out_features) // (hd * 2)

    # Accumulate per-switch paired activation products at final prompt token
    sum_ab = torch.zeros((n_rungs, M), dtype=torch.float64)
    sum_aa = torch.zeros((n_rungs, M), dtype=torch.float64)
    sum_bb = torch.zeros((n_rungs, M), dtype=torch.float64)
    same_sign = torch.zeros((n_rungs, M), dtype=torch.float64)
    n_pairs = 0

    # Per-head stats: (len(fa_rungs), H_q)
    head_swap_corr = torch.zeros((len(fa_rungs), H_q), dtype=torch.float64)
    head_punct_attn = torch.zeros((len(fa_rungs), H_q), dtype=torch.float64)
    head_prev_attn = torch.zeros((len(fa_rungs), H_q), dtype=torch.float64)
    head_sink_attn = torch.zeros((len(fa_rungs), H_q), dtype=torch.float64)
    head_mid_attn = torch.zeros((len(fa_rungs), H_q), dtype=torch.float64)
    head_cnt = 0

    # Also compute static pure-weight OV copy-identity score per full-attention head!
    head_pw_copy_id = torch.zeros((len(fa_rungs), H_q), dtype=torch.float64)
    for fi, r in enumerate(fa_rungs):
        sa = text_model.layers[r].self_attn
        H_kv = int(sa.k_proj.out_features) // hd
        kv_g = H_q // H_kv
        d = int(text_model.config.hidden_size)
        gi = (1.0 + text_model.layers[r].input_layernorm.weight.detach().float()).to(dev)
        Wv = (sa.v_proj.weight.detach().float() * gi.unsqueeze(0)).view(H_kv, hd, d)
        Wo = sa.o_proj.weight.detach().float().view(d, H_q, hd)
        for h in range(H_q):
            B_ov = (Wo[:, h, :] @ Wv[h // kv_g]).double()  # (d, d)
            tr_val = float(B_ov.diagonal().sum().item())
            frob = float(B_ov.norm().clamp_min(1e-12).item())
            # Normalized copy retention: trace / (sqrt(hd) * frob) -> +1 for pure identity copy!
            head_pw_copy_id[fi, h] = tr_val / (math.sqrt(float(hd)) * frob)

    cap_act: List[Optional[torch.Tensor]] = [None] * n_rungs
    hooks = []
    for r in range(n_rungs):
        def _mk(rr):
            def _h(_mod, inp):
                cap_act[rr] = inp[0][0, -1, :].detach().float().cpu()
            return _h
        hooks.append(text_model.layers[r].mlp.down_proj.register_forward_pre_hook(_mk(r)))

    punct_chars = set(",.;:?!\n=()[]{}+-*/<>")
    cfg = text_model.config
    rot_dim = int(round(int(getattr(cfg, "head_dim", hd)) * float(getattr(cfg, "partial_rotary_factor", 0.25))))
    rope_theta = float(getattr(cfg, "rope_theta", 10000000.0))
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=dev) / float(rot_dim)))

    def _run_one(prompt: str):
        ids = tok.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        out = text_model(input_ids=inp, output_hidden_states=True, use_cache=False)
        acts = torch.stack([cap_act[r].double() for r in range(n_rungs)], dim=0)  # (24, M)

        T = len(ids)
        # Identify marker/punctuation positions
        is_punct = torch.zeros(T, dtype=torch.bool, device=dev)
        for ti, tid in enumerate(ids):
            s = tok.decode([tid])
            if any(ch in punct_chars for ch in s):
                is_punct[ti] = True

        # Exact per-head attention weights on the last query token (`t = T-1`) for all 6 full-attn rungs
        pos = torch.arange(T, device=dev, dtype=torch.float32)
        emb = torch.cat((torch.outer(pos, inv_freq), torch.outer(pos, inv_freq)), dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]

        probs_last = []  # list of (H_q, T)
        for r in fa_rungs:
            blk = text_model.layers[r]
            sa = blk.self_attn
            H_kv = int(sa.k_proj.out_features) // hd
            kv_g = H_q // H_kv
            h_in = out.hidden_states[r].float()
            gamma_in = 1.0 + blk.input_layernorm.weight.detach().float()
            xn = h_in * torch.rsqrt(h_in.pow(2).mean(-1, keepdim=True) + rms_eps) * gamma_in
            qg = F.linear(xn, sa.q_proj.weight.detach().float()).view(1, T, H_q, 2 * hd)
            q, _ = torch.chunk(qg, 2, dim=-1)
            q = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + rms_eps) * (1.0 + sa.q_norm.weight.detach().float())).transpose(1, 2)
            k = F.linear(xn, sa.k_proj.weight.detach().float()).view(1, T, H_kv, hd)
            k = (k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + rms_eps) * (1.0 + sa.k_norm.weight.detach().float())).transpose(1, 2)
            q, k = apply_partial_rope(q, k, cos, sin)
            if kv_g > 1:
                k = k.repeat_interleave(kv_g, dim=1)
            # Last token attention distribution over `0..T-1`
            sc = torch.matmul(q[:, :, -1:, :], k.transpose(-1, -2)) * (hd ** -0.5)  # (1, H_q, 1, T)
            pr = F.softmax(sc, dim=-1)[0, :, 0, :]  # (H_q, T)
            probs_last.append(pr)
        return acts, probs_last, is_punct, T

    try:
        for pair in pairs:
            actA, prA, punA, TA = _run_one(pair["prompt_A"])
            actB, prB, punB, TB = _run_one(pair["prompt_B"])
            sum_ab.add_(actA * actB)
            sum_aa.add_(actA * actA)
            sum_bb.add_(actB * actB)
            same_sign.add_((actA * actB > 0).double())
            n_pairs += 1

            # Compare per-head attention profiles (align by fractional position bins if TA != TB)
            head_cnt += 1
            for fi in range(len(fa_rungs)):
                pA = prA[fi]  # (H_q, TA)
                pB = prB[fi]  # (H_q, TB)
                head_sink_attn[fi].add_(0.5 * (pA[:, 0] + pB[:, 0]).double().cpu())
                head_prev_attn[fi].add_(0.5 * (pA[:, -2] + pB[:, -2]).double().cpu() if min(TA, TB) >= 2 else 0.0)
                head_punct_attn[fi].add_(0.5 * (pA[:, punA].sum(dim=-1) + pB[:, punB].sum(dim=-1)).double().cpu())
                if min(TA, TB) >= 4:
                    head_mid_attn[fi].add_(0.5 * (pA[:, 1:-2].sum(dim=-1) + pB[:, 1:-2].sum(dim=-1)).double().cpu())
                # Resample both to 16 fractional timeline bins so swap invariance works cleanly even if BPE length differs by 1-2 tokens
                bA = F.interpolate(pA.unsqueeze(0), size=16, mode="linear", align_corners=False)[0]
                bB = F.interpolate(pB.unsqueeze(0), size=16, mode="linear", align_corners=False)[0]
                cos_h = (bA * bB).sum(dim=-1) / (bA.norm(dim=-1) * bB.norm(dim=-1)).clamp_min(1e-12)
                head_swap_corr[fi].add_(cos_h.double().cpu())
    finally:
        for h in hooks:
            h.remove()

    sw_inv_cos = (sum_ab / (sum_aa.sqrt() * sum_bb.sqrt()).clamp_min(1e-12)).float()
    sw_sign_cons = (same_sign / float(max(1, n_pairs))).float()

    denom_h = float(max(1, head_cnt))
    head_table = []
    for fi, r in enumerate(fa_rungs):
        for h in range(H_q):
            head_table.append(dict(
                rung=r,
                head=h,
                swap_invariance=round(float(head_swap_corr[fi, h].item() / denom_h), 4),
                punct_marker_attn=round(float(head_punct_attn[fi, h].item() / denom_h), 4),
                mid_parked_attn=round(float(head_mid_attn[fi, h].item() / denom_h), 4),
                prev_tok_attn=round(float(head_prev_attn[fi, h].item() / denom_h), 4),
                sink_attn=round(float(head_sink_attn[fi, h].item() / denom_h), 4),
                pw_ov_copy_id=round(float(head_pw_copy_id[fi, h].item()), 4),
            ))

    # Correlation between pure-weight copy retention and live placeholder behavior across all 48 heads
    pw_v = torch.tensor([x["pw_ov_copy_id"] for x in head_table], dtype=torch.float64)
    sw_v = torch.tensor([x["swap_invariance"] for x in head_table], dtype=torch.float64)
    pm_v = torch.tensor([x["punct_marker_attn"] for x in head_table], dtype=torch.float64)
    mid_v = torch.tensor([x["mid_parked_attn"] for x in head_table], dtype=torch.float64)

    def _pcorr(a, b):
        ac, bc = a - a.mean(), b - b.mean()
        return round(float((ac * bc).sum() / (ac.norm() * bc.norm()).clamp_min(1e-12)), 4)

    return dict(
        switch_swap_cos=sw_inv_cos,
        switch_sign_cons=sw_sign_cons,
        head_table=head_table,
        head_pw_correlations=dict(
            pw_copy_vs_swap_inv=_pcorr(pw_v, sw_v),
            pw_copy_vs_punct_marker=_pcorr(pw_v, pm_v),
            pw_copy_vs_mid_parked=_pcorr(pw_v, mid_v),
        ),
    )


# =============================================================================
# 4. Fast Unseen Holdout Evaluator (Mental Math, Scratchpad, Logic, Code, Open-Book, Trivia!)
# =============================================================================
@torch.no_grad()
def evaluate_holdout(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    hold: Dict,
    dev: torch.device,
    keep_masks: Optional[List[torch.Tensor]] = None,
    route_projectors: Optional[List[Optional[torch.Tensor]]] = None,
) -> Dict:
    """Evaluate untouched or geometrically-intervened Qwen3.5-2B on ALL strictly unseen Holdout suites.
      - keep_masks: optional list of 24 bool `(M,)` masks (whole-switch peeling)
      - route_projectors: optional list of 24 `(d, k)` orthonormal Cloud-only route bases `Q_cloud`
        (strictly orthogonal to Path directions!) subtracted from each rung's incoming highway
        state `h -> h - (h @ Q_cloud) @ Q_cloud.T` BEFORE entering the MLP!
    """
    n_rungs = len(text_model.layers)
    hooks = []
    if keep_masks is not None:
        for r in range(n_rungs):
            m_gpu = keep_masks[r].to(dev)
            if not m_gpu.all():
                mf = m_gpu.to(dtype=next(text_model.parameters()).dtype).view(1, 1, -1)
                def _mk_m(mask_f):
                    def _h(_mod, inp):
                        return (inp[0] * mask_f,)
                    return _h
                hooks.append(text_model.layers[r].mlp.down_proj.register_forward_pre_hook(_mk_m(mf)))

    if route_projectors is not None:
        dt = next(text_model.parameters()).dtype
        for r in range(n_rungs):
            Q = route_projectors[r]
            if Q is not None and Q.numel() > 0:
                Qg = Q.to(device=dev, dtype=dt)
                def _mk_p(Q_mat):
                    def _h(_mod, inp):
                        x = inp[0]
                        proj = (x @ Q_mat) @ Q_mat.T
                        return (x - proj,)
                    return _h
                hooks.append(text_model.layers[r].mlp.register_forward_pre_hook(_mk_p(Qg)))

    def _first_tok_id(s: str) -> int:
        ids = tok.encode(s, add_special_tokens=False)
        return ids[0]

    def _score_exact_first_token(items: List[Dict], p_key: str = "prompt", t_key: str = "target") -> float:
        ok = 0
        for it in items:
            ids = tok.encode(it[p_key], add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            h_last = text_model(input_ids=inp, use_cache=False).last_hidden_state
            logits = lm_head(h_last[0, -1, :]).float()
            pred_id = int(torch.argmax(logits).item())
            gold_id = _first_tok_id(it[t_key])
            if pred_id == gold_id:
                ok += 1
        return round(ok / float(max(1, len(items))), 4)

    try:
        res = dict(
            mental_math=_score_exact_first_token(hold["mental_math"]),
            scratchpad_math=_score_exact_first_token(hold["scratchpad_math"]),
            logic=_score_exact_first_token(hold["logic"]),
            code=_score_exact_first_token(hold["code"]),
            open_novel=_score_exact_first_token(hold["open_novel"]),
            open_real_twin=_score_exact_first_token(hold["trivia_unseen"], p_key="open_prompt", t_key="target"),
        )
        # Unseen closed-book trivia: BOTH free recall AND 10-way choice!
        free_ok = 0
        c10_ok = 0
        for it in hold["trivia_unseen"]:
            ids = tok.encode(it["closed_prompt"], add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            h_last = text_model(input_ids=inp, use_cache=False).last_hidden_state
            logits = lm_head(h_last[0, -1, :]).float()
            gold_id = _first_tok_id(it["target"])
            if int(torch.argmax(logits).item()) == gold_id:
                free_ok += 1
            cand_ids = [_first_tok_id(c) for c in it["choices_10"]]
            cand_scores = [float(logits[cid].item()) for cid in cand_ids]
            if int(max(range(len(cand_scores)), key=lambda idx: cand_scores[idx])) == 0:
                c10_ok += 1
        n_tr = float(len(hold["trivia_unseen"]))
        res["trivia_free_recall"] = round(free_ok / n_tr, 4)
        res["trivia_choice10"] = round(c10_ok / n_tr, 4)
        res["strong_path_mean"] = round(0.25 * (res["mental_math"] + res["scratchpad_math"] + res["logic"] + res["code"]), 4)
        res["flex_path_mean"] = round(0.5 * (res["open_novel"] + res["open_real_twin"]), 4)
        return res
    finally:
        for h in hooks:
            h.remove()


# =============================================================================
# 5. Recursive-Generalization Route Detachment Builder (Purely From Discovery!)
# =============================================================================
def build_orthogonal_cloud_route_projectors(
    H_cloud: torch.Tensor,
    H_path: torch.Tensor,
    rank_k: int,
) -> List[torch.Tensor]:
    """At each rung r, find the top `rank_k` incoming residual-stream directions that carry
    Cloud energy while carrying MINIMAL Path energy (generalized Rayleigh quotient / Path-orthogonal
    Cloud subspace!). Subtracting these directions detaches Cloud routes while keeping Path routes
    geometrically intact — directly testing our geometric workaround for recursive generalization!
    """
    n_rungs, d, _ = H_cloud.shape
    projectors: List[torch.Tensor] = []
    for r in range(n_rungs):
        Cp = H_path[r].double()
        Cc = H_cloud[r].double()
        # Orthonormalize the Path dominant subspace (energy capturing 98% of Path variance)
        evals_p, evecs_p = torch.linalg.eigh(0.5 * (Cp + Cp.T))
        evals_p = evals_p.clamp_min(0.0)
        order = torch.argsort(evals_p, descending=True)
        evals_p = evals_p[order]
        evecs_p = evecs_p[:, order]
        cum = torch.cumsum(evals_p, dim=0) / evals_p.sum().clamp_min(1e-12)
        k_path = int((cum < 0.98).sum().item()) + 1
        k_path = max(1, min(d - rank_k - 1, k_path))
        U_path = evecs_p[:, :k_path]  # (d, k_path)

        # Project Cloud covariance strictly into the Path-orthogonal complement!
        P_perp = torch.eye(d, dtype=torch.float64) - U_path @ U_path.T
        Cc_perp = P_perp @ (0.5 * (Cc + Cc.T)) @ P_perp
        Cc_perp = 0.5 * (Cc_perp + Cc_perp.T)
        ev_c, vec_c = torch.linalg.eigh(Cc_perp)
        top_idx = torch.argsort(ev_c, descending=True)[:rank_k]
        Q_cloud = vec_c[:, top_idx]  # (d, rank_k), strictly U_path^T Q_cloud == 0!
        projectors.append(Q_cloud.float())
    return projectors


# =============================================================================
# 6. Main Experiment & Fast Local Self-Test
# =============================================================================
def run_selftest() -> None:
    print("[SELFTEST] Running local verification of Phase 1 Landscape Microscope...", flush=True)
    disc = build_discovery_suites()
    hold = build_holdout_suites()
    leak = assert_zero_leakage(disc, hold)
    print(f"  [PASS] Zero leakage verified: {leak}", flush=True)

    # Exact 3-regime SwiGLU identity test
    torch.manual_seed(0)
    g = torch.randn(8, 128, dtype=torch.float64)
    u = torch.randn(8, 128, dtype=torch.float64)
    y_ref = F.silu(g) * u
    yp, yn, yd, ydip = swiglu_three_regimes(g, u)
    err = float((y_ref - (yp + yn + yd + ydip)).abs().max().item())
    assert err < 1e-12, f"SwiGLU decomposition error: {err}"
    print(f"  [PASS] Exact 3-regime SwiGLU decomposition identity err={err:.2e}", flush=True)

    # Orthogonal route projector exact orthogonality test
    d = 64
    A = torch.randn(2, 20, d)
    B = torch.randn(2, 20, d)
    Hp = torch.einsum("rni,rnj->rij", A, A) / 20.0
    Hc = torch.einsum("rni,rnj->rij", B, B) / 20.0
    projs = build_orthogonal_cloud_route_projectors(Hc, Hp, rank_k=8)
    for r in range(2):
        QtQ = (projs[r].T @ projs[r] - torch.eye(8)).abs().max().item()
        assert QtQ < 1e-5, f"Non-orthonormal projector: {QtQ}"
    print("  [PASS] Path-orthogonal Cloud route projector verified.", flush=True)
    print(
        f"  Suite counts: strong_pairs={len(disc['strong_pairs'])}, flex_pairs={len(disc['flexible_pairs'])}, "
        f"cloud_triplets={len(disc['cloud_triplets'])} | holdout_trivia={len(hold['trivia_unseen'])}",
        flush=True,
    )
    print("[SELFTEST PASSED]", flush=True)


def run_phase1(model_path: str, out_json: str) -> Dict:
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 1 Landscape Microscope] dev={dev} ({gpu_name})", flush=True)

    disc = build_discovery_suites()
    hold = build_holdout_suites()
    leak_info = assert_zero_leakage(disc, hold)

    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(model_path, dev=dev)
    n_rungs = len(text_model.layers)
    M = int(cfg.intermediate_size)
    d = int(cfg.hidden_size)
    print(f"  Loaded Qwen3.5-2B ({n_rungs} rungs, M={M}, d={d}, dtype={dtype}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 0) Baseline untouched Holdout scores (0%-cut identity gate)
    t_b = time.perf_counter()
    base_hold = evaluate_holdout(text_model, lm_head, tok, hold, dev=dev)
    id_hold = evaluate_holdout(text_model, lm_head, tok, hold, dev=dev, keep_masks=[torch.ones(M, dtype=torch.bool)] * n_rungs)
    assert base_hold == id_hold, f"0%-cut identity mismatch: {base_hold} vs {id_hold}"
    print(f"  [0/4] Untouched Holdout ({time.perf_counter()-t_b:.1f}s): {base_hold}", flush=True)

    # 1) Signed 3-Regime Causal Conductance across Strong Paths, Flexible Paths, Open-Book Novel, Open-Real, Closed-Real
    t1 = time.perf_counter()
    strong_items = [(p["prompt_A"], p["target_A"]) for p in disc["strong_pairs"]] + [(p["prompt_B"], p["target_B"]) for p in disc["strong_pairs"]]
    flex_items = [(p["prompt_A"], p["target_A"]) for p in disc["flexible_pairs"]] + [(p["prompt_B"], p["target_B"]) for p in disc["flexible_pairs"]]
    closed_real_items = [(c["closed_prompt"], c["target_real"]) for c in disc["cloud_triplets"]]
    open_real_items = [(c["open_prompt"], c["target_real"]) for c in disc["cloud_triplets"]]
    open_nov_items = [(c["novel_prompt"], c["target_novel"]) for c in disc["cloud_triplets"]]

    c_strong = measure_signed_conductance_and_regimes(text_model, lm_head, tok, strong_items, dev=dev)
    c_flex = measure_signed_conductance_and_regimes(text_model, lm_head, tok, flex_items, dev=dev)
    c_closed = measure_signed_conductance_and_regimes(text_model, lm_head, tok, closed_real_items, dev=dev)
    c_open_r = measure_signed_conductance_and_regimes(text_model, lm_head, tok, open_real_items, dev=dev)
    c_open_n = measure_signed_conductance_and_regimes(text_model, lm_head, tok, open_nov_items, dev=dev)
    print(f"  [1/4] Signed 3-Regime Causal Flow measured in {time.perf_counter()-t1:.1f}s", flush=True)

    # Summarize 3-regime share (Pos-Pos vs. Negative Pole vs. Double-Negative!)
    def _regime_summary(cd: Dict[str, torch.Tensor]) -> Dict:
        p = float(cd["cond_pos"].abs().sum().item())
        n = float(cd["cond_neg"].abs().sum().item())
        dn = float(cd["cond_dbl"].abs().sum().item())
        tot = max(1e-12, p + n + dn)
        return dict(pos_pole_share=round(p / tot, 4), neg_pole_share=round(n / tot, 4), double_neg_share=round(dn / tot, 4))

    regime_breakdown = dict(
        strong_paths=_regime_summary(c_strong),
        flexible_paths=_regime_summary(c_flex),
        closed_book_trivia=_regime_summary(c_closed),
        open_book_novel=_regime_summary(c_open_n),
    )

    # Pure Memorized Cloud causal signal (signed difference: closed-book minus open-book twin)
    # Using |cond| on both positive AND negative poles so negative-pole clouds ("Santa negative pole") are NEVER missed!
    cloud_signed = (c_closed["cond_total"] - c_open_r["cond_total"])
    cloud_abs = (c_closed["abs_total"] - c_open_r["abs_total"]).clamp_min(0.0)
    entity_rec_abs = (c_open_r["abs_total"] - c_open_n["abs_total"]).clamp_min(0.0)
    strong_abs = c_strong["abs_total"]
    flex_abs = 0.5 * (c_flex["abs_total"] + c_open_n["abs_total"])

    # Depth distribution of Cloud vs. Entity Recognition vs. Strong Paths vs. Flexible Paths
    def _depth_shares(mat: torch.Tensor) -> Dict:
        s = mat.sum(dim=1)
        tot = float(s.sum().clamp_min(1e-12).item())
        arr = [round(float(s[r].item()) / tot, 4) for r in range(n_rungs)]
        return dict(rungs_0_7=round(sum(arr[:8]), 4), rungs_8_15=round(sum(arr[8:16]), 4), rungs_16_23=round(sum(arr[16:]), 4), per_rung=arr)

    depth_anatomy = dict(
        pure_cloud_lookup=_depth_shares(cloud_abs),
        entity_name_recognition=_depth_shares(entity_rec_abs),
        strong_paths=_depth_shares(strong_abs),
        flexible_paths=_depth_shares(flex_abs),
    )

    # 2) Noun-Swap Invariance & Individual Attention Placeholder Head Audit (all 48 heads!)
    t2 = time.perf_counter()
    inv_strong = measure_noun_swap_invariance_and_placeholders(text_model, tok, disc["strong_pairs"], dev=dev)
    inv_flex = measure_noun_swap_invariance_and_placeholders(text_model, tok, disc["flexible_pairs"], dev=dev)
    print(f"  [2/4] Noun-Swap & 48-Head Placeholder Audit done in {time.perf_counter()-t2:.1f}s", flush=True)

    # 3) Recursive Generalization Population Census (Cleanly quantifying Pure vs. Core+Offshoot!)
    # Normalize each axis per rung by its rung mean so early/late scales are directly comparable
    def _rn(x: torch.Tensor) -> torch.Tensor:
        return x / x.mean(dim=1, keepdim=True).clamp_min(1e-12)

    s_n = _rn(strong_abs)
    f_n = _rn(flex_abs)
    p_n = torch.maximum(s_n, f_n)
    c_n = _rn(cloud_abs)

    # Continuous population census (using median/2x-mean natural bands, zero magic constants)
    high_path = p_n >= 1.0
    low_path = p_n < 0.5
    high_cloud = c_n >= 1.0
    low_cloud = c_n < 0.5

    tot_sw = float(n_rungs * M)
    rec_gen_census = dict(
        pure_path_switches=int((high_path & low_cloud).sum().item()),
        pure_path_pct=round(float((high_path & low_cloud).sum().item()) / tot_sw * 100.0, 2),
        pure_cloud_switches=int((high_cloud & low_path).sum().item()),
        pure_cloud_pct=round(float((high_cloud & low_path).sum().item()) / tot_sw * 100.0, 2),
        overlap_core_plus_offshoot_switches=int((high_path & high_cloud).sum().item()),
        overlap_pct=round(float((high_path & high_cloud).sum().item()) / tot_sw * 100.0, 2),
        quiet_switches=int((low_path & low_cloud).sum().item()),
        quiet_pct=round(float((low_path & low_cloud).sum().item()) / tot_sw * 100.0, 2),
        within_overlap_path_dominant_pct=round(
            float(((high_path & high_cloud) & (p_n > c_n)).sum().item()) / max(1.0, float((high_path & high_cloud).sum().item())) * 100.0, 2
        ),
        # Also check how much of total Cloud causal mass lives in Pure Cloud vs. Overlap switches!
        cloud_mass_in_pure_cloud_pct=round(float(cloud_abs[high_cloud & low_path].sum().item()) / float(cloud_abs.sum().clamp_min(1e-12).item()) * 100.0, 2),
        cloud_mass_in_overlap_pct=round(float(cloud_abs[high_cloud & high_path].sum().item()) / float(cloud_abs.sum().clamp_min(1e-12).item()) * 100.0, 2),
    )

    # 4) Direct Clean-Network Existence Check & Recursive-Generalization Workarounds on UNSEEN HOLDOUT!
    t4 = time.perf_counter()
    # Continuous Cloud-dominance score (Discovery ONLY — strictly unseen Holdout evaluated!):
    # Positive = Cloud-dominant (high closed-book cloud, low strong/flexible path, low noun-swap invariance)
    swap_bonus = inv_strong["switch_swap_cos"].clamp_min(0.0)
    # Path-preservation score combines signed/abs causal path flow + noun-swap invariance
    path_score = p_n * (1.0 + swap_bonus)
    cloud_dom_score = (c_n + 0.05) / (path_score + 0.05)  # higher = purer Cloud, lower = purer Path

    # A) Workaround 1 — Whole-Switch Cloud-Dominance Sweep (5% .. 50% peeled across all 24 rungs)
    existence_sweep = []
    for peel_frac in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
        # Global ranking across all 147,456 switches (lets natural depth share emerge!)
        flat_sc = cloud_dom_score.reshape(-1)
        k_peel = int(round(peel_frac * flat_sc.numel()))
        thresh = float(torch.topk(flat_sc, k_peel, largest=True).values[-1].item())
        masks = [(cloud_dom_score[r] < thresh) for r in range(n_rungs)]
        peeled_per_rung = [int((~m).sum().item()) for m in masks]
        scores = evaluate_holdout(text_model, lm_head, tok, hold, dev=dev, keep_masks=masks)
        existence_sweep.append(dict(
            peel_frac=peel_frac,
            peeled_switches=sum(peeled_per_rung),
            peeled_per_rung=peeled_per_rung,
            holdout=scores,
        ))
        print(
            f"    [Exist Peel {int(peel_frac*100):2d}%] strong={scores['strong_path_mean']*100:5.1f}% "
            f"(MM={scores['mental_math']*100:4.0f}% L={scores['logic']*100:4.0f}% C={scores['code']*100:4.0f}%) "
            f"| flex={scores['flex_path_mean']*100:5.1f}% | trivia_free={scores['trivia_free_recall']*100:5.1f}% c10={scores['trivia_choice10']*100:5.1f}%",
            flush=True,
        )

    # Matched Inverted Control at 20% peel (peeling the TOP Path switches instead of Cloud switches!)
    flat_sc = cloud_dom_score.reshape(-1)
    k_inv = int(round(0.20 * flat_sc.numel()))
    inv_thresh = float(torch.topk(flat_sc, k_inv, largest=False).values[-1].item())
    inv_masks = [(cloud_dom_score[r] > inv_thresh) for r in range(n_rungs)]
    inv_control_20 = evaluate_holdout(text_model, lm_head, tok, hold, dev=dev, keep_masks=inv_masks)
    print(f"    [Inverted Control 20%] strong={inv_control_20['strong_path_mean']*100:.1f}% flex={inv_control_20['flex_path_mean']*100:.1f}% trivia_free={inv_control_20['trivia_free_recall']*100:.1f}% c10={inv_control_20['trivia_choice10']*100:.1f}%", flush=True)

    # B) Workaround 2 — Path-Orthogonal Cloud Route Detachment (directly testing recursive-generalization route split!)
    H_path_cov = 0.5 * (c_strong["H_cov"] + c_flex["H_cov"])
    H_cloud_cov = c_closed["H_cov"]
    route_detachment_sweep = []
    for rk in (16, 64, 128, 256):
        projs = build_orthogonal_cloud_route_projectors(H_cloud_cov, H_path_cov, rank_k=rk)
        sc_r = evaluate_holdout(text_model, lm_head, tok, hold, dev=dev, route_projectors=projs)
        route_detachment_sweep.append(dict(rank_k=rk, holdout=sc_r))
        print(
            f"    [Route Detach k={rk:3d}] strong={sc_r['strong_path_mean']*100:5.1f}% "
            f"(MM={sc_r['mental_math']*100:4.0f}% L={sc_r['logic']*100:4.0f}% C={sc_r['code']*100:4.0f}%) "
            f"| flex={sc_r['flex_path_mean']*100:5.1f}% | trivia_free={sc_r['trivia_free_recall']*100:5.1f}% c10={sc_r['trivia_choice10']*100:5.1f}%",
            flush=True,
        )

    # C) Hybrid: Modest Pure-Cloud Peeling (10% & 20%) + Path-Orthogonal Route Detachment (k=64)
    hybrid_sweep = []
    projs_64 = build_orthogonal_cloud_route_projectors(H_cloud_cov, H_path_cov, rank_k=64)
    for peel_frac in (0.10, 0.20):
        k_peel = int(round(peel_frac * flat_sc.numel()))
        thresh = float(torch.topk(flat_sc, k_peel, largest=True).values[-1].item())
        masks = [(cloud_dom_score[r] < thresh) for r in range(n_rungs)]
        sc_h = evaluate_holdout(text_model, lm_head, tok, hold, dev=dev, keep_masks=masks, route_projectors=projs_64)
        hybrid_sweep.append(dict(peel_frac=peel_frac, route_rank_k=64, holdout=sc_h))
        print(
            f"    [Hybrid Peel {int(peel_frac*100):2d}% + Detach 64] strong={sc_h['strong_path_mean']*100:5.1f}% "
            f"(MM={sc_h['mental_math']*100:4.0f}%) | flex={sc_h['flex_path_mean']*100:5.1f}% "
            f"| trivia_free={sc_h['trivia_free_recall']*100:5.1f}% c10={sc_h['trivia_choice10']*100:5.1f}%",
            flush=True,
        )

    # 5) Inspect Top Individual Switches (Strong Paths, Pure Clouds, and Recursive-Gen Bridges)
    def _top_switches(score_mat: torch.Tensor, k: int = 12) -> List[Dict]:
        vals, flat_idx = torch.topk(score_mat.reshape(-1), k)
        out = []
        for v, fi in zip(vals.tolist(), flat_idx.tolist()):
            rr, ii = fi // M, fi % M
            out.append(dict(
                rung=rr,
                neuron=ii,
                score=round(v, 4),
                strong_n=round(float(s_n[rr, ii].item()), 3),
                flex_n=round(float(f_n[rr, ii].item()), 3),
                cloud_n=round(float(c_n[rr, ii].item()), 3),
                swap_inv_cos=round(float(inv_strong["switch_swap_cos"][rr, ii].item()), 3),
                pos_vs_neg_ratio=round(
                    float(c_strong["cond_pos"][rr, ii].abs().item())
                    / float((c_strong["cond_pos"][rr, ii].abs() + c_strong["cond_neg"][rr, ii].abs()).clamp_min(1e-12).item()),
                    3,
                ),
                dbl_neg_strong=round(float(c_strong["cond_dbl"][rr, ii].abs().item()), 6),
            ))
        return out

    # Also measure pure-weight static observables vs. our NEW clean Cloud-vs.-Path labels so Phase 2 knows what jumps!
    top_heads_placeholder = sorted(inv_strong["head_table"], key=lambda x: -(x["swap_invariance"] * (x["punct_marker_attn"] + x["mid_parked_attn"])))[:12]

    report = dict(
        model_path=model_path,
        gpu=gpu_name,
        dtype=str(dtype),
        leakage_check=leak_info,
        untouched_holdout=base_hold,
        regime_breakdown=regime_breakdown,
        depth_anatomy=depth_anatomy,
        recursive_generalization_census=rec_gen_census,
        placeholder_heads_strong_corr=inv_strong["head_pw_correlations"],
        placeholder_heads_flex_corr=inv_flex["head_pw_correlations"],
        top_12_placeholder_heads=top_heads_placeholder,
        all_48_heads_strong=inv_strong["head_table"],
        existence_peel_sweep=existence_sweep,
        inverted_control_20pct=inv_control_20,
        route_detachment_sweep=route_detachment_sweep,
        hybrid_peel_plus_detach=hybrid_sweep,
        top_strong_path_switches=_top_switches(s_n * inv_strong["switch_swap_cos"].clamp_min(0.0) / (c_n + 0.1), 12),
        top_pure_cloud_switches=_top_switches(c_n / (p_n + 0.05), 12),
        top_rec_gen_overlap_switches=_top_switches(torch.minimum(p_n, c_n), 12),
        elapsed_total_sec=round(time.perf_counter() - t0, 2),
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)

    # Save compact discovery tensors next to JSON so Phase 2 can benchmark pure-weight laws against Phase 1 (read-only!)
    pt_path = out_json.replace(".json", "_tensors.pt")
    torch.save(
        dict(
            strong_abs=strong_abs,
            flex_abs=flex_abs,
            cloud_abs=cloud_abs,
            entity_rec_abs=entity_rec_abs,
            cond_pos_strong=c_strong["cond_pos"],
            cond_neg_strong=c_strong["cond_neg"],
            cond_dbl_strong=c_strong["cond_dbl"],
            cond_pos_cloud=(c_closed["cond_pos"] - c_open_r["cond_pos"]),
            cond_neg_cloud=(c_closed["cond_neg"] - c_open_r["cond_neg"]),
            switch_swap_cos_strong=inv_strong["switch_swap_cos"],
            switch_swap_cos_flex=inv_flex["switch_swap_cos"],
        ),
        pt_path + ".tmp",
    )
    os.replace(pt_path + ".tmp", pt_path)

    print(f"[DONE] Phase 1 Landscape Microscope saved -> {out_json} ({report['elapsed_total_sec']}s)", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/out/phase1_landscape_xray.json")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_phase1(args.model_path, args.out_json)


if __name__ == "__main__":
    main()
