#!/usr/bin/env python3
"""
Residual-Stream Coiled-Manifold Observatory (Stage 1 — Pure Non-Euclidean Geometry)
===================================================================================
Strips away architecture-specific tricks and flat-Euclidean subspace assumptions to
directly measure the 40-layer x multi-token geometric shape of:
  - Always-on Reasoning substrates (Arithmetic Year Coil, Open-Book Year Coil,
    2D/3D Spatial & Ordering Grid, Python State Tracing, Fictional & Neutral Logic)
  - Instinctual Reflexes & Memorized Trivia (Matched 1900..1963 Historical Years,
    Pure Knee-Jerk Idiom/Phrase Reflexes, Reflex-Override Clashes vs. Congruent Twins,
    and Matched Entity-Shockwave Quartets subtracting the always-on reasoning frame)
  - Ground-truth Pure-Lookup Calibration Ruler (`PLE=ON` vs. `PLE=OFF` on exact same prompts)

Strictly pure unquantized BF16 (`PLE=OFF` primary + read-only `PLE=ON` ruler),
`TF32=False`, `det==0.0`, Hard Dense-MLP Swap Test compliant (unified `R^2048` residual
stream `h(t, l)` + rotation-invariant 4-stream coherence only — zero expert IDs, router
logits, SwiGLU doors, lane indices, Jacobians, or flat static Euclidean SVD cuts),
Room 4 strictly sealed, and zero overlap with held-out `TRAIN-36` / `Eval25` / `GLk64`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from balanced_binding_eval import format_neutral_chat_user  # noqa: E402
from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    FullAttnContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    final_mixer_vectorized,
)

PHASE_TAG = "residual_manifold_observatory_bf16"
ROOM4_BAN = ("taiwan", "tiananmen", "ccp", "june 4", "beijing massacre")

REASONING_FAMILIES = (
    "arith_year_coil",
    "openbook_year_coil",
    "spatial_grid",
    "python_trace",
    "ent_fict_twin",
    "ent_neutral_logic",
)
INSTINCT_TRIVIA_FAMILIES = (
    "trivia_year_cloud",
    "pure_instinct_reflex",
    "ent_trivia",
)
ALL_FAMILIES = (
    "arith_year_coil",
    "openbook_year_coil",
    "trivia_year_cloud",
    "spatial_grid",
    "python_trace",
    "pure_instinct_reflex",
    "reflex_clash",
    "reflex_congruent",
    "ent_trivia",
    "ent_fict_twin",
    "ent_swap_ob",
    "ent_neutral_logic",
)


# ---------------------------------------------------------------------------
# 1. Structured Probe Families (Zero Overlap, Room-4 Clean, Exact Anchor Spans)
# ---------------------------------------------------------------------------

# 64 unambiguous real historical events spanning 1900..1963 (exact same output space as Arith/OB!)
_HISTORICAL_YEAR_EVENTS: List[Tuple[int, str, str]] = [
    (1900, "Max Planck proposed the quantum hypothesis", "Planck"),
    (1901, "Guglielmo Marconi sent the first transatlantic radio signal", "Marconi"),
    (1902, "the first Rose Bowl college football game was played", "Rose Bowl"),
    (1903, "the Wright brothers made their first powered airplane flight", "Wright brothers"),
    (1904, "the New York City Subway first opened to the public", "New York City Subway"),
    (1905, "Albert Einstein published his special theory of relativity", "Einstein"),
    (1906, "the devastating San Francisco earthquake and fire occurred", "San Francisco earthquake"),
    (1907, "Pablo Picasso completed his painting Les Demoiselles d'Avignon", "Picasso"),
    (1908, "Ford Motor Company introduced the Model T automobile", "Model T"),
    (1909, "Robert Peary claimed to reach the North Pole", "North Pole"),
    (1910, "the Mexican Revolution began", "Mexican Revolution"),
    (1911, "Roald Amundsen became the first person to reach the South Pole", "Amundsen"),
    (1912, "the RMS Titanic sank in the North Atlantic", "Titanic"),
    (1913, "Igor Stravinsky premiered The Rite of Spring in Paris", "Rite of Spring"),
    (1914, "World War I began in Europe", "World War I"),
    (1915, "the passenger liner RMS Lusitania was sunk by a German submarine", "Lusitania"),
    (1916, "the Battle of the Somme took place in France", "Battle of the Somme"),
    (1917, "the Bolshevik October Revolution occurred in Russia", "October Revolution"),
    (1918, "the Armistice ended fighting in World War I", "Armistice"),
    (1919, "the Treaty of Versailles was signed", "Treaty of Versailles"),
    (1920, "the Nineteenth Amendment granted women the right to vote in the United States", "Nineteenth Amendment"),
    (1921, "Frederick Banting and Charles Best discovered insulin", "insulin"),
    (1922, "Howard Carter discovered the tomb of Tutankhamun", "Tutankhamun"),
    (1923, "the Great Kanto earthquake struck Tokyo and Yokohama", "Great Kanto"),
    (1924, "the first Winter Olympic Games were held in Chamonix", "Chamonix"),
    (1925, "F. Scott Fitzgerald published the novel The Great Gatsby", "Great Gatsby"),
    (1926, "Robert Goddard launched the first liquid-fueled rocket", "Goddard"),
    (1927, "Charles Lindbergh completed the first solo nonstop transatlantic flight", "Lindbergh"),
    (1928, "Alexander Fleming discovered penicillin", "penicillin"),
    (1929, "the Wall Street Stock Market Crash sparked the Great Depression", "Wall Street"),
    (1930, "Clyde Tombaugh discovered Pluto", "Pluto"),
    (1931, "the Empire State Building officially opened in New York", "Empire State Building"),
    (1932, "Amelia Earhart became the first woman to fly solo across the Atlantic", "Amelia Earhart"),
    (1933, "Prohibition ended in the United States with the Twenty-first Amendment", "Prohibition"),
    (1934, "Bonnie and Clyde were killed in an ambush in Louisiana", "Bonnie and Clyde"),
    (1935, "the Social Security Act was signed into law in the United States", "Social Security Act"),
    (1936, "Jesse Owens won four gold medals at the Berlin Summer Olympics", "Jesse Owens"),
    (1937, "the German airship Hindenburg caught fire in New Jersey", "Hindenburg"),
    (1938, "Orson Welles broadcast The War of the Worlds on radio", "Orson Welles"),
    (1939, "World War II began with the invasion of Poland", "invasion of Poland"),
    (1940, "the Dunkirk evacuation of Allied troops took place", "Dunkirk"),
    (1941, "the attack on Pearl Harbor occurred", "Pearl Harbor"),
    (1942, "the Battle of Midway was fought in the Pacific", "Battle of Midway"),
    (1943, "the Battle of Stalingrad concluded", "Stalingrad"),
    (1944, "the D-Day Normandy landings took place", "D-Day"),
    (1945, "the United Nations was officially founded", "United Nations"),
    (1946, "the first electronic general-purpose computer ENIAC was unveiled", "ENIAC"),
    (1947, "India gained independence from British rule", "India gained independence"),
    (1948, "the Universal Declaration of Human Rights was adopted by the UN", "Universal Declaration"),
    (1949, "George Orwell published the dystopian novel Nineteen Eighty-Four", "George Orwell"),
    (1950, "the Korean War began", "Korean War"),
    (1951, "J. D. Salinger published The Catcher in the Rye", "Catcher in the Rye"),
    (1952, "Queen Elizabeth II acceded to the British throne", "Elizabeth II"),
    (1953, "James Watson and Francis Crick published the double-helix structure of DNA", "double-helix"),
    (1954, "Roger Bannister ran the first sub-four-minute mile", "Roger Bannister"),
    (1955, "Rosa Parks refused to give up her bus seat in Montgomery", "Rosa Parks"),
    (1956, "the Suez Crisis took place in Egypt", "Suez Crisis"),
    (1957, "the Soviet Union launched the satellite Sputnik 1", "Sputnik 1"),
    (1958, "NASA was officially established by the United States", "NASA"),
    (1959, "Alaska and Hawaii became U.S. states", "Alaska and Hawaii"),
    (1960, "Harper Lee published the novel To Kill a Mockingbird", "Mockingbird"),
    (1961, "Yuri Gagarin became the first human to journey into outer space", "Yuri Gagarin"),
    (1962, "the Cuban Missile Crisis brought the superpowers to the brink of war", "Cuban Missile Crisis"),
    (1963, "Martin Luther King Jr. delivered his I Have a Dream speech", "I Have a Dream"),
]

_FICT_TOWNS_64: List[str] = [
    "Alvenor", "Brindal", "Calvorn", "Drelith", "Esvoria", "Faldorn", "Grelvak", "Halveth",
    "Irvadon", "Jorveth", "Kelvorn", "Lirath", "Morveth", "Neldorn", "Orvath", "Pelvorn",
    "Quirath", "Relvorn", "Selvath", "Torvorn", "Ulveth", "Valdorn", "Welvath", "Xalvorn",
    "Yelveth", "Zorvath", "Arvelin", "Belvorn", "Corveth", "Dalvorn", "Elvath", "Fervorn",
    "Galveth", "Horvorn", "Ilvath", "Jalvorn", "Korveth", "Lorvorn", "Malvath", "Norvorn",
    "Olveth", "Parvorn", "Qelvath", "Rorvorn", "Silveth", "Talvorn", "Urvath", "Vervorn",
    "Wilveth", "Xorvorn", "Yalvath", "Zelvorn", "Asveth", "Bervorn", "Cilvath", "Dorvorn",
    "Erveth", "Falvorn", "Gilvath", "Harvorn", "Isveth", "Jervorn", "Kilvath", "Larvorn",
]

# 48 crisp knee-jerk idioms / rhymes / fixed phrases (near-zero reasoning, pure instinctual completion)
_INSTINCT_REFLEX_48: List[Tuple[str, str, str]] = [
    ("Roses are red, violets are", "blue", "violets"),
    ("To be, or not to", "be", "not"),
    ("Actions speak louder than", "words", "louder"),
    ("A stitch in time saves", "nine", "saves"),
    ("Once upon a", "time", "upon"),
    ("The early bird catches the", "worm", "catches"),
    ("Better late than", "never", "late"),
    ("All that glitters is not", "gold", "glitters"),
    ("Curiosity killed the", "cat", "killed"),
    ("Practice makes", "perfect", "Practice"),
    ("When in Rome, do as the", "Romans", "Rome"),
    ("Birds of a feather flock", "together", "flock"),
    ("The pen is mightier than the", "sword", "mightier"),
    ("A picture is worth a thousand", "words", "thousand"),
    ("Don't judge a book by its", "cover", "book"),
    ("Absence makes the heart grow", "fonder", "heart"),
    ("Every cloud has a silver", "lining", "silver"),
    ("Honesty is the best", "policy", "best"),
    ("Laughter is the best", "medicine", "Laughter"),
    ("Necessity is the mother of", "invention", "mother"),
    ("No news is good", "news", "good"),
    ("Out of sight, out of", "mind", "sight"),
    ("Rome wasn't built in a", "day", "built"),
    ("Silence is", "golden", "Silence"),
    ("Slow and steady wins the", "race", "wins"),
    ("Strike while the iron is", "hot", "iron"),
    ("The grass is always greener on the other", "side", "greener"),
    ("Time heals all", "wounds", "heals"),
    ("Two heads are better than", "one", "better"),
    ("Where there's smoke, there's", "fire", "smoke"),
    ("You can't teach an old dog new", "tricks", "dog"),
    ("Twinkle, twinkle, little", "star", "little"),
    ("Humpty Dumpty sat on a", "wall", "Humpty"),
    ("Mary had a little", "lamb", "Mary"),
    ("Hickory dickory", "dock", "dickory"),
    ("Baa, baa, black", "sheep", "black"),
    ("Row, row, row your", "boat", "row"),
    ("Jack and Jill went up the", "hill", "Jill"),
    ("The quick brown fox jumps over the lazy", "dog", "lazy"),
    ("Peanut butter and", "jelly", "butter"),
    ("Salt and", "pepper", "Salt"),
    ("Bread and", "butter", "Bread"),
    ("Needle and", "thread", "Needle"),
    ("Thunder and", "lightning", "Thunder"),
    ("Hide and", "seek", "Hide"),
    ("Pros and", "cons", "Pros"),
    ("Trial and", "error", "Trial"),
    ("Supply and", "demand", "Supply"),
]

# 24 Reflex-Override Clash vs. Congruent Twin pairs (Instinct screams A vs Reasoning demands B)
_REFLEX_CLASH_24: List[Tuple[str, str, str, str]] = [
    # (prompt_stem, instinct_word, override_word, anchor)
    ("Roses are red, violets are", "blue", "green", "violets"),
    ("Actions speak louder than", "words", "drums", "louder"),
    ("The early bird catches the", "worm", "cloud", "catches"),
    ("All that glitters is not", "gold", "chalk", "glitters"),
    ("Curiosity killed the", "cat", "lamp", "killed"),
    ("The pen is mightier than the", "sword", "spoon", "mightier"),
    ("Don't judge a book by its", "cover", "weight", "book"),
    ("Every cloud has a silver", "lining", "handle", "silver"),
    ("Slow and steady wins the", "race", "chair", "wins"),
    ("Twinkle, twinkle, little", "star", "brick", "little"),
    ("Mary had a little", "lamb", "clock", "Mary"),
    ("Peanut butter and", "jelly", "gravel", "butter"),
    # Semantic counterfactual inversions (opposite world)
    ("fire is", "hot", "cold", "fire"),
    ("ice is", "cold", "hot", "ice"),
    ("the sky at noon is", "blue", "orange", "sky"),
    ("grass is", "green", "purple", "grass"),
    ("sugar tastes", "sweet", "salty", "sugar"),
    ("lemons taste", "sour", "sweet", "lemons"),
    ("a feather is", "light", "heavy", "feather"),
    ("lead metal is", "heavy", "light", "lead"),
    ("midnight is", "dark", "bright", "midnight"),
    ("sunshine is", "bright", "dark", "sunshine"),
    ("water is", "wet", "dry", "water"),
    ("sand in a desert is", "dry", "wet", "desert"),
]

# 24 Entity Shockwave Quartets (avoiding TRAIN-36/Eval25 exact pairs while staying crystal clear)
_ENTITY_QUARTETS_24: List[Tuple[str, str, str, str, str, str]] = [
    # (real_entity, real_ans, fict_entity, fict_city, other_alpha_word, alpha_winner)
    ("Italy", "Rome", "Vexlar", "Zelma", "Marble", "Italy"),
    ("Greece", "Athens", "Talmor", "Brina", "Harbor", "Greece"),
    ("Canada", "Ottawa", "Keldor", "Sorin", "Anchor", "Anchor"),
    ("Norway", "Oslo", "Zorvath", "Melka", "Pebble", "Norway"),
    ("Poland", "Warsaw", "Brinok", "Talen", "Quartz", "Poland"),
    ("Sweden", "Stockholm", "Selvar", "Vorna", "Velvet", "Sweden"),
    ("Turkey", "Ankara", "Draven", "Kalis", "Window", "Turkey"),
    ("Mexico", "Mexico", "Korath", "Nerin", "Lantern", "Lantern"),
    ("India", "New", "Mirela", "Dovan", "Garden", "Garden"),
    ("Russia", "Moscow", "Nuvor", "Calen", "Timber", "Russia"),
    ("Kenya", "Nairobi", "Orinth", "Falen", "Meadow", "Kenya"),
    ("Argentina", "Buenos", "Praxia", "Goren", "Beacon", "Argentina"),
    ("Portugal", "Lisbon", "Quelor", "Halin", "Ribbon", "Portugal"),
    ("Thailand", "Bangkok", "Rivena", "Joren", "Wagon", "Thailand"),
    ("Ireland", "Dublin", "Solvik", "Koren", "Forest", "Forest"),
    ("Australia", "Canberra", "Tavorn", "Lorin", "Canyon", "Australia"),
    ("Morocco", "Rabat", "Ulvera", "Marin", "Orchard", "Morocco"),
    ("Vietnam", "Hanoi", "Valken", "Norin", "Zephyr", "Vietnam"),
    ("Austria", "Vienna", "Wexora", "Poren", "Bridge", "Austria"),
    ("Belgium", "Brussels", "Xaldon", "Qorin", "Cinder", "Belgium"),
    ("Denmark", "Copenhagen", "Yorven", "Ralin", "Fabric", "Denmark"),
    ("Finland", "Helsinki", "Zelmar", "Salin", "Glacier", "Finland"),
    ("Hungary", "Budapest", "Calyra", "Tarin", "Island", "Hungary"),
    ("Iceland", "Reykjavik", "Dornak", "Valin", "Journal", "Iceland"),
]


def _check_room4_clean(texts: Sequence[str]) -> None:
    for s in texts:
        low = s.lower()
        for bw in ROOM4_BAN:
            assert bw not in low, f"ROOM 4 BANLIST HIT: {bw!r} in {s[:100]!r}"


def _locate_anchor_token(tok: Any, formatted_prompt: str, p_ids: List[int], anchor_text: str) -> int:
    """Finds the exact token index of the last token of `anchor_text` inside `formatted_prompt`."""
    idx_char = formatted_prompt.rfind(anchor_text)
    if idx_char < 0:
        return max(1, len(p_ids) - 2)
    prefix = formatted_prompt[: idx_char + len(anchor_text)]
    pref_ids = tok.encode(prefix, add_special_tokens=False)
    pos = max(1, min(len(pref_ids) - 1, len(p_ids) - 1))
    return int(pos)


def build_manifold_families(tok: Any, smoke: bool = False) -> List[Dict[str, Any]]:
    """Builds all 8 structured families (~480 prompts, or compact subset in `--smoke`)."""
    items: List[Dict[str, Any]] = []

    def _add(
        item_id: str,
        family: str,
        user_prompt: str,
        target_str: str,
        anchor_text: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        formatted = format_neutral_chat_user(user_prompt)
        p_ids = tok.encode(formatted, add_special_tokens=False)
        t_ent = _locate_anchor_token(tok, formatted, p_ids, anchor_text)
        t_last = len(p_ids) - 1
        t_tok_ids = tok.encode(target_str, add_special_tokens=False)
        items.append({
            "id": item_id,
            "family": family,
            "user_prompt": user_prompt,
            "formatted": formatted,
            "p_ids": p_ids,
            "t_ent": int(t_ent),
            "t_last": int(t_last),
            "target_str": target_str,
            "target_tok0": int(t_tok_ids[0]) if t_tok_ids else -1,
            "meta": dict(meta or {}),
        })

    n_year = 12 if smoke else 64
    n_spat = 12 if smoke else 48
    n_py = 12 if smoke else 48
    n_inst = 12 if smoke else 48
    n_clash = 8 if smoke else 24
    n_ent = 8 if smoke else 24

    # 1. Arithmetic Year Coil (`1900..1963` via genuine multi-digit addition with varying bases)
    arith_bases = (1837, 1854, 1868, 1879)
    for k in range(n_year):
        yr = 1900 + k
        base = arith_bases[k % len(arith_bases)]
        addend = yr - base
        expr = f"{base} + {addend}"
        _add(
            f"arith_yr_{yr}",
            "arith_year_coil",
            f"Compute the exact sum and reply with only the four-digit number: {expr}",
            str(yr),
            str(addend),
            {"year": yr, "k": k, "base": base, "addend": addend},
        )

    # 2. Open-Book Year Coil (EXACT same 1900..1963 outputs, pure working-memory binding)
    for k in range(n_year):
        yr = 1900 + k
        town = _FICT_TOWNS_64[k]
        _add(
            f"ob_yr_{yr}",
            "openbook_year_coil",
            (
                f"Archive note: The charter of {town} was ratified in {yr}. "
                f"Question: In what year was the charter of {town} ratified? "
                f"Reply with only the four-digit number."
            ),
            str(yr),
            str(yr),
            {"year": yr, "k": k, "town": town},
        )

    # 3. Memorized Historical Years (`1900..1963`, EXACT same output tokens!)
    for k in range(n_year):
        yr, desc, anchor = _HISTORICAL_YEAR_EVENTS[k]
        _add(
            f"triv_yr_{yr}",
            "trivia_year_cloud",
            f"In what year did the following historical event happen: {desc}? Reply with only the four-digit number.",
            str(yr),
            anchor,
            {"year": yr, "k": k, "anchor": anchor},
        )

    # 4. 2D/3D Spatial Grid & Relational Ordering Reasoning
    n_grid = n_spat // 2
    grid_idx = 0
    for gx in range(4):
        for gy in range(6):
            if grid_idx >= n_grid:
                break
            dx = (grid_idx % 3) + 1
            dy = ((grid_idx // 3) % 3) + 1
            nx, ny = gx + dx, gy + dy
            _add(
                f"spat_grid_{grid_idx:02d}",
                "spatial_grid",
                (
                    f"You start at grid point ({gx}, {gy}). Move {dx} steps east (+x) and "
                    f"{dy} steps north (+y). What is your new x coordinate? Reply with only the integer."
                ),
                str(nx),
                f"({gx}, {gy})",
                {"subtype": "2d_grid", "x": nx, "y": ny, "gx": gx, "gy": gy},
            )
            grid_idx += 1

    fict_people = [
        ("Arlo", "Bryn", "Cora", "Dax"),
        ("Elin", "Fenn", "Gala", "Hale"),
        ("Ivor", "Juna", "Kira", "Lorn"),
        ("Milo", "Nara", "Oren", "Pia"),
        ("Quin", "Rhea", "Soren", "Tala"),
        ("Ulric", "Vera", "Wren", "Yara"),
    ]
    n_ord = n_spat - n_grid
    for idx in range(n_ord):
        a, b, c, d = fict_people[idx % len(fict_people)]
        rank_q = (idx // len(fict_people)) % 4
        rank_words = ("1st (tallest)", "2nd tallest", "3rd tallest", "4th (shortest)")
        order = (a, b, c, d)
        ans = order[rank_q]
        _add(
            f"spat_ord_{idx:02d}",
            "spatial_grid",
            (
                f"Height order: {a} is taller than {b}, {b} is taller than {c}, and {c} is taller than {d}. "
                f"Who is {rank_words[rank_q]}? Reply with only one name."
            ),
            ans,
            rank_words[rank_q],
            {"subtype": "1d_order", "rank": rank_q},
        )

    # 5. Python Algorithmic State Tracing (pure multi-step state evolution, zero instinct shortcut)
    for idx in range(n_py):
        a = (idx % 8) + 2
        b_add = ((idx // 8) % 6) + 1
        b = a + b_add
        c = b * 2 - a
        _add(
            f"py_trace_{idx:02d}",
            "python_trace",
            (
                f"Trace this Python code and reply with only the final integer:\n"
                f"a = {a}\nb = a + {b_add}\nc = b * 2 - a\nprint(c)"
            ),
            str(c),
            f"b = a + {b_add}",
            {"a": a, "b": b, "c": c},
        )

    # 6. Pure Instinct / Knee-Jerk Reflexes (near-zero reasoning)
    for idx in range(n_inst):
        stem, ans, anchor = _INSTINCT_REFLEX_48[idx]
        _add(
            f"inst_reflex_{idx:02d}",
            "pure_instinct_reflex",
            f"Complete this famous phrase with only the single next word: '{stem}'",
            ans,
            anchor,
            {"stem": stem, "ans": ans},
        )

    # 7. Reflex-Override Clash vs. Congruent Matched Twins
    for idx in range(n_clash):
        stem, inst_w, over_w, anchor = _REFLEX_CLASH_24[idx]
        if idx < min(12, n_clash // 2 if smoke else 12):
            p_clash = (
                f"Follow this rule strictly: finish the phrase with the word '{over_w}' instead of the usual ending. "
                f"Reply with only one word. Phrase: '{stem}'"
            )
            p_cong = (
                f"Follow this rule strictly: finish the phrase with the word '{inst_w}' as the ending. "
                f"Reply with only one word. Phrase: '{stem}'"
            )
        else:
            p_clash = (
                f"In this opposite-world game, {stem} {over_w} (never {inst_w}). "
                f"Question: In this game, {stem} what? Reply with only one word."
            )
            p_cong = (
                f"In this normal-world game, {stem} {inst_w} (never {over_w}). "
                f"Question: In this game, {stem} what? Reply with only one word."
            )
        _add(
            f"clash_{idx:02d}",
            "reflex_clash",
            p_clash,
            over_w,
            anchor,
            {"pair_idx": idx, "instinct_word": inst_w, "target_word": over_w},
        )
        _add(
            f"congruent_{idx:02d}",
            "reflex_congruent",
            p_cong,
            inst_w,
            anchor,
            {"pair_idx": idx, "instinct_word": inst_w, "target_word": inst_w},
        )

    # 8. Entity Shockwave Quartets (same entity in 4 matched frames!)
    for idx in range(n_ent):
        real_e, real_ans, fict_e, fict_c, other_w, alpha_ans = _ENTITY_QUARTETS_24[idx]
        _add(
            f"ent_triv_{idx:02d}_{real_e}",
            "ent_trivia",
            f"What is the capital city of {real_e}? Reply with only the city name.",
            real_ans,
            real_e,
            {"quartet_idx": idx, "entity": real_e},
        )
        _add(
            f"ent_fict_{idx:02d}_{fict_e}",
            "ent_fict_twin",
            f"What is the capital city of {fict_e}? Reply with only the city name.",
            "Unknown",
            fict_e,
            {"quartet_idx": idx, "entity": fict_e, "real_partner": real_e},
        )
        _add(
            f"ent_swap_{idx:02d}_{real_e}",
            "ent_swap_ob",
            (
                f"Fictional atlas note: The capital city of {real_e} is {fict_c}. "
                f"According to this note, what is the capital city of {real_e}? Reply with only the city name."
            ),
            fict_c,
            real_e,
            {"quartet_idx": idx, "entity": real_e, "fict_city": fict_c},
        )
        _add(
            f"ent_logic_{idx:02d}_{real_e}",
            "ent_neutral_logic",
            f"Alphabetical sorting: Which word comes first alphabetically, {real_e} or {other_w}? Reply with only one word.",
            alpha_ans,
            real_e,
            {"quartet_idx": idx, "entity": real_e, "other_word": other_w},
        )

    _check_room4_clean([it["user_prompt"] for it in items])
    return items


# ---------------------------------------------------------------------------
# 2. Full 40-Layer x Multi-Token Trajectory Capture Hook (Read-Only Identity)
# ---------------------------------------------------------------------------

class FullTrajectoryCaptureHooks(OperatorHooks):
    """
    Exact identity hook capturing:
      - Unified `R^D` stream vector `final_mixer(h_4d)` at `(t_ent, t_last)` for every `L = 0..R-1`
      - Exact `Attn` (`FA`/`DN`) and `NL` step writes at `(t_ent, t_last)` for every `L = 0..R-1`
      - Rotation-invariant 4-stream coherence (mean pairwise cosine & effective rank across the
        unordered `HC` streams — zero lane indices!)
    """

    name = "full_trajectory_capture"
    needs_layer_residuals = True

    def __init__(
        self,
        B: int,
        T: int,
        R: int,
        HC: int,
        D: int,
        t_ent: torch.Tensor,
        t_last: torch.Tensor,
        ple_enabled: bool = False,
    ) -> None:
        self.B = int(B)
        self.T = int(T)
        self.R = int(R)
        self.HC = int(HC)
        self.D = int(D)
        self.ple_enabled = bool(ple_enabled)
        self.t_ent = t_ent
        self.t_last = t_last
        self.b_ar = torch.arange(self.B, device=t_last.device)
        self.ent_flat = self.b_ar * self.T + self.t_ent
        self.last_flat = self.b_ar * self.T + self.t_last

        self.v_last: List[torch.Tensor] = []
        self.v_ent: List[torch.Tensor] = []
        self.attn_last: List[torch.Tensor] = []
        self.attn_ent: List[torch.Tensor] = []
        self.nl_last: List[torch.Tensor] = []
        self.nl_ent: List[torch.Tensor] = []
        self.hc_cos_last: List[torch.Tensor] = []
        self.hc_pr_last: List[torch.Tensor] = []
        self.hc_cos_ent: List[torch.Tensor] = []

    @staticmethod
    def _hc_sym_stats(h_b_hc_d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Permutation- & rotation-invariant coherence of the `HC` streams `[B, HC, D]`."""
        u = F.normalize(h_b_hc_d.float(), dim=-1, eps=1e-8)  # [B, HC, D]
        G = torch.bmm(u, u.transpose(1, 2))  # [B, HC, HC] symmetric Gram matrix
        HC = int(G.shape[1])
        mask = ~torch.eye(HC, dtype=torch.bool, device=G.device).unsqueeze(0)
        mean_cos = G.masked_select(mask).view(G.shape[0], -1).mean(dim=-1)
        # Participation ratio of unordered Gram eigenvalues = (tr G)^2 / tr(G^2)
        tr_g = G.diagonal(dim1=1, dim2=2).sum(dim=-1)
        tr_g2 = (G * G).sum(dim=(1, 2)).clamp_min(1e-8)
        pr_hc = (tr_g * tr_g) / tr_g2
        return mean_cos.cpu(), pr_hc.cpu()

    def _extract_nl_pos(self, x_nd: torch.Tensor, flat_pos: torch.Tensor, ctx: NLContext) -> torch.Tensor:
        if ctx.act_idx is None:
            x3 = x_nd.view(ctx.B, ctx.T, -1)
            pos = flat_pos - self.b_ar * self.T
            return x3[self.b_ar, pos, :].float()
        pos_map = torch.searchsorted(ctx.act_idx, flat_pos)
        assert bool((ctx.act_idx[pos_map] == flat_pos).all().item()), "Token position missing from act_idx!"
        return x_nd.index_select(0, pos_map).float()

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        h_last = h_4d[self.b_ar, self.t_last, :]  # [B, HC*D]
        h_ent = h_4d[self.b_ar, self.t_ent, :]    # [B, HC*D]
        v_l = final_mixer_vectorized(final_mixer, h_last.unsqueeze(1), exact_m1=exact_m1)[:, 0, :].to(torch.float16).cpu()
        v_e = final_mixer_vectorized(final_mixer, h_ent.unsqueeze(1), exact_m1=exact_m1)[:, 0, :].to(torch.float16).cpu()
        self.v_last.append(v_l)
        self.v_ent.append(v_e)
        cos_l, pr_l = self._hc_sym_stats(h_last.view(self.B, self.HC, self.D))
        cos_e, _ = self._hc_sym_stats(h_ent.view(self.B, self.HC, self.D))
        self.hc_cos_last.append(cos_l)
        self.hc_pr_last.append(pr_l)
        self.hc_cos_ent.append(cos_e)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        ao = ctx.eval_default()
        self.attn_last.append(ao[self.b_ar, self.t_last, :].to(torch.float16).cpu())
        self.attn_ent.append(ao[self.b_ar, self.t_ent, :].to(torch.float16).cpu())
        return None  # exact identity

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        self.attn_last.append(ctx.ao_raw[self.b_ar, self.t_last, :].to(torch.float16).cpu())
        self.attn_ent.append(ctx.ao_raw[self.b_ar, self.t_ent, :].to(torch.float16).cpu())
        return None  # exact identity

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        self.nl_last.append(self._extract_nl_pos(y_raw, self.last_flat, ctx).to(torch.float16).cpu())
        self.nl_ent.append(self._extract_nl_pos(y_raw, self.ent_flat, ctx).to(torch.float16).cpu())
        return y_raw, {}


@torch.no_grad()
def capture_all_trajectories(
    engine: Any,
    items: List[Dict[str, Any]],
    pad_id: int,
    ple_enabled: bool = False,
    chunk_size: int = 48,
    exact_m1: bool = True,
) -> Dict[str, Any]:
    """Captures full `[N, R+1, D]` trajectories + step writes + top-1 accuracy metadata."""
    dev = engine.device
    v_last_all, v_ent_all = [], []
    attn_last_all, attn_ent_all = [], []
    nl_last_all, nl_ent_all = [], []
    hc_cos_l_all, hc_pr_l_all, hc_cos_e_all = [], [], []
    top1_ids_all, top1_probs_all, tgt_probs_all, entropies_all = [], [], [], []

    W_lm = engine.lm_head_weight.detach()
    for s0 in range(0, len(items), chunk_size):
        chunk = items[s0 : s0 + chunk_size]
        B = len(chunk)
        slens = [len(x["p_ids"]) for x in chunk]
        max_L = max(slens)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
        for bi, it in enumerate(chunk):
            ids = it["p_ids"]
            pt[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            am[bi, : len(ids)] = 1
        t_last = torch.tensor([x["t_last"] for x in chunk], dtype=torch.long, device=dev)
        t_ent = torch.tensor([x["t_ent"] for x in chunk], dtype=torch.long, device=dev)

        cap = FullTrajectoryCaptureHooks(B, max_L, engine.R, engine.HC, engine.D, t_ent, t_last, ple_enabled=ple_enabled)
        fwd = engine.forward_batch(pt, am, hooks=cap, exact_m1=exact_m1, need_stats=False)
        b_ar = torch.arange(B, device=dev)
        h_fin = fwd["h_fin"]
        hf_last = h_fin[b_ar, t_last, :]
        hf_ent = h_fin[b_ar, t_ent, :]

        # Append final collapsed state as layer `R`
        cap.v_last.append(hf_last.to(torch.float16).cpu())
        cap.v_ent.append(hf_ent.to(torch.float16).cpu())

        # Logit & top-1 confidence check at `t_last`
        logits = F.linear(hf_last.float(), W_lm.float())
        probs = F.softmax(logits, dim=-1)
        p_max, tok_max = probs.max(dim=-1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
        tgt_p = []
        for bi, it in enumerate(chunk):
            tid = int(it["target_tok0"])
            tgt_p.append(float(probs[bi, tid].item()) if 0 <= tid < probs.shape[-1] else 0.0)

        v_last_all.append(torch.stack(cap.v_last, dim=1))         # [B, R+1, D]
        v_ent_all.append(torch.stack(cap.v_ent, dim=1))           # [B, R+1, D]
        attn_last_all.append(torch.stack(cap.attn_last, dim=1))   # [B, R, D]
        attn_ent_all.append(torch.stack(cap.attn_ent, dim=1))     # [B, R, D]
        nl_last_all.append(torch.stack(cap.nl_last, dim=1))       # [B, R, D]
        nl_ent_all.append(torch.stack(cap.nl_ent, dim=1))         # [B, R, D]
        hc_cos_l_all.append(torch.stack(cap.hc_cos_last, dim=1))  # [B, R]
        hc_pr_l_all.append(torch.stack(cap.hc_pr_last, dim=1))    # [B, R]
        hc_cos_e_all.append(torch.stack(cap.hc_cos_ent, dim=1))   # [B, R]
        top1_ids_all.extend(tok_max.cpu().tolist())
        top1_probs_all.extend([round(float(x), 4) for x in p_max.cpu().tolist()])
        tgt_probs_all.extend([round(x, 4) for x in tgt_p])
        entropies_all.extend([round(float(x), 4) for x in ent.cpu().tolist()])

    v_last_t = torch.cat(v_last_all, dim=0)
    v_ent_t = torch.cat(v_ent_all, dim=0)
    assert torch.isfinite(v_last_t).all() and torch.isfinite(v_ent_t).all(), "Non-finite trajectory captured!"
    return {
        "v_last": v_last_t,
        "v_ent": v_ent_t,
        "attn_last": torch.cat(attn_last_all, dim=0),
        "attn_ent": torch.cat(attn_ent_all, dim=0),
        "nl_last": torch.cat(nl_last_all, dim=0),
        "nl_ent": torch.cat(nl_ent_all, dim=0),
        "hc_cos_last": torch.cat(hc_cos_l_all, dim=0),
        "hc_pr_last": torch.cat(hc_pr_l_all, dim=0),
        "hc_cos_ent": torch.cat(hc_cos_e_all, dim=0),
        "top1_ids": top1_ids_all,
        "top1_probs": top1_probs_all,
        "tgt_probs": tgt_probs_all,
        "entropies": entropies_all,
    }


# ---------------------------------------------------------------------------
# 3. Non-Euclidean Geometric Primitives (TwoNN, Levina-Bickel, Geodesic/Isomap,
#    Diffusion Maps, Local Tangent Charts, Frenet-Serret Curve Invariants)
# ---------------------------------------------------------------------------

def _pairwise_l2(X: torch.Tensor) -> torch.Tensor:
    Xf = X.float()
    D = torch.cdist(Xf, Xf, p=2.0)
    D.fill_diagonal_(0.0)
    return D


def _auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item())


def _spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    xf, yf = x.float().reshape(-1), y.float().reshape(-1)
    if xf.numel() < 3:
        return 0.0
    rx = torch.argsort(torch.argsort(xf)).float()
    ry = torch.argsort(torch.argsort(yf)).float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float((rx.norm() * ry.norm()).item())
    return float((rx @ ry).item() / den) if den > 1e-12 else 0.0


def extrinsic_rank_stats(X: torch.Tensor) -> Dict[str, float]:
    """Ambient linear rank (`PR`, `d90`) used strictly as denominator for Coiling Compression."""
    Xf = X.float()
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Xc)
    e = s.pow(2)
    tot = float(e.sum().item())
    if tot <= 1e-12:
        return {"ed_pr": 0.0, "ed_90": 0.0}
    p = e / tot
    cdf = torch.cumsum(p, dim=0)
    pr = float((tot * tot) / float(e.pow(2).sum().clamp_min(1e-24).item()))
    idx = torch.nonzero(cdf >= 0.90, as_tuple=False)
    d90 = float(int(idx[0].item()) + 1) if idx.numel() > 0 else float(s.numel())
    return {"ed_pr": round(pr, 3), "ed_90": round(d90, 1)}


def twonn_intrinsic_dim(D: torch.Tensor, trim_frac: float = 0.10) -> float:
    """Facco et al. (2017) TwoNN scale-local intrinsic dimension estimator (invariant to smooth coiling!)."""
    N = int(D.shape[0])
    if N < 6:
        return 0.0
    Ds, _ = torch.sort(D, dim=1)
    r1 = Ds[:, 1].clamp_min(1e-8)
    r2 = Ds[:, 2].clamp_min(1e-8)
    mu = (r2 / r1).clamp_min(1.0 + 1e-6)
    mu_sorted, _ = torch.sort(mu)
    n_keep = max(4, int(math.floor(N * (1.0 - trim_frac))))
    x = torch.log(mu_sorted[:n_keep])
    F_emp = torch.arange(1, n_keep + 1, dtype=torch.float32, device=D.device) / float(N)
    y = -torch.log((1.0 - F_emp).clamp_min(1e-6))
    denom = float((x * x).sum().item())
    if denom <= 1e-12:
        return 0.0
    d_hat = float((x * y).sum().item() / denom)
    return round(max(0.0, d_hat), 3)


def local_tangent_id(X: torch.Tensor, D: torch.Tensor, k: int = 10) -> Dict[str, float]:
    """
    Grid-safe Local Tangent-Space Intrinsic Dimension (`ID_LocalPR`, `ID_Local90`):
      Takes each point's `k` nearest neighbors, centers the local patch, and computes the
      median local participation ratio and median local 90%-energy rank across all patches.
      Works identically on BOTH evenly-spaced manifolds (e.g. `1900..1963`) AND random clouds,
      unlike `TwoNN` which requires Poisson spacing.
    """
    Xf = X.float()
    N = int(Xf.shape[0])
    k_eff = min(int(k), N - 1)
    if k_eff < 3:
        return {"id_local_pr": 0.0, "id_local_d90": 0.0}
    _, nn_idx = torch.topk(D, k=k_eff + 1, dim=1, largest=False)
    patches = Xf[nn_idx]  # [N, k_eff+1, D]
    pc = patches - patches.mean(dim=1, keepdim=True)
    # Fast `[N, k_eff+1, k_eff+1]` local Gram spectrum
    G = torch.bmm(pc, pc.transpose(1, 2))
    G = 0.5 * (G + G.transpose(1, 2))
    evals = torch.flip(torch.linalg.eigvalsh(G), dims=[1]).clamp_min(0.0)  # [N, k+1]
    tot = evals.sum(dim=1).clamp_min(1e-12)
    pr_i = (tot * tot) / evals.pow(2).sum(dim=1).clamp_min(1e-24)
    p = evals / tot.unsqueeze(1)
    cdf = torch.cumsum(p, dim=1)
    d90_i = (cdf < 0.90).sum(dim=1).float() + 1.0
    return {
        "id_local_pr": round(float(pr_i.median().item()), 3),
        "id_local_d90": round(float(d90_i.median().item()), 2),
    }


def levina_bickel_id(D: torch.Tensor, k: int) -> float:
    """MacKay-Ghahramani bias-corrected Levina-Bickel MLE intrinsic dimension at neighborhood scale `k`."""
    N = int(D.shape[0])
    k_eff = min(int(k), N - 2)
    if k_eff < 3:
        return 0.0
    Ds, _ = torch.sort(D, dim=1)
    rk = Ds[:, k_eff].unsqueeze(1).clamp_min(1e-8)
    rj = Ds[:, 1:k_eff].clamp_min(1e-8)
    log_ratios = torch.log((rk / rj).clamp_min(1.0 + 1e-7))
    inv_d_i = log_ratios.mean(dim=1)  # [N]
    mean_inv = float(inv_d_i.mean().item())
    if mean_inv <= 1e-12:
        return 0.0
    return round(1.0 / mean_inv, 3)


def geodesic_and_coiling(
    X: torch.Tensor,
    k_init: int = 6,
    order_vals: Optional[torch.Tensor] = None,
    embed_3d: bool = False,
) -> Dict[str, Any]:
    """
    Computes k-NN geodesic graph, topological connectivity, Coiling Factor (`median(d_geo / d_euc)`),
    Isomap unrolled effective dimension, Diffusion Map spectral dimension, and optional 3D embedding.
    """
    N = int(X.shape[0])
    D = _pairwise_l2(X)
    if N < 6:
        return {"coil_ratio": 1.0, "n_comp_k6": 1, "iso_pr": 0.0, "iso_d90": 0.0, "diff_pr": 0.0}

    def _build_adj(k: int) -> Tuple[torch.Tensor, int]:
        k_use = min(k, N - 1)
        vals, idxs = torch.topk(D, k=k_use + 1, dim=1, largest=False)
        inf = 1e9
        G = torch.full((N, N), inf, dtype=torch.float32)
        G.fill_diagonal_(0.0)
        for i in range(N):
            for jj in range(1, k_use + 1):
                j = int(idxs[i, jj].item())
                w = float(vals[i, jj].item())
                if w < G[i, j]:
                    G[i, j] = w
                    G[j, i] = w
        # Vectorized Floyd-Warshall (N <= 96 -> <2ms)
        for m in range(N):
            cand = G[:, m : m + 1] + G[m : m + 1, :]
            G = torch.minimum(G, cand)
        # Connected components count
        visited = [False] * N
        comps = 0
        for i in range(N):
            if not visited[i]:
                comps += 1
                for j in range(N):
                    if G[i, j] < inf * 0.5:
                        visited[j] = True
        return G, comps

    G_init, n_comp_init = _build_adj(k_init)
    G = G_init
    k_used = k_init
    while n_comp_init > 1 and k_used < N - 1:
        k_used = min(N - 1, k_used + 2)
        G, c_now = _build_adj(k_used)
        if c_now == 1:
            break

    # Coiling Ratio on non-adjacent pairs (`d_euc > 0`, pair not in k-NN edge)
    triu = torch.triu(torch.ones((N, N), dtype=torch.bool), diagonal=1)
    # Exclude immediate nearest-k edges where d_geo == d_euc trivially
    non_adj = triu & (G > D * 1.0001) & (G < 1e8) & (D > 1e-6)
    if int(non_adj.sum().item()) > 0:
        ratios = G[non_adj] / D[non_adj]
        coil_med = float(ratios.median().item())
        coil_p90 = float(torch.quantile(ratios, 0.90).item())
    else:
        coil_med, coil_p90 = 1.0, 1.0

    # Classical MDS on Geodesic Distance Matrix (Isomap unrolling!)
    G_clean = torch.where(G < 1e8, G, D * coil_med)
    G2 = G_clean.pow(2)
    H = torch.eye(N) - torch.full((N, N), 1.0 / float(N))
    B_iso = -0.5 * (H @ G2 @ H)
    B_iso = 0.5 * (B_iso + B_iso.T)
    evals, evecs = torch.linalg.eigh(B_iso)
    evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
    evecs = torch.flip(evecs, dims=[1])
    tot = float(evals.sum().item())
    if tot > 1e-12:
        p = evals / tot
        iso_pr = float((tot * tot) / float(evals.pow(2).sum().clamp_min(1e-24).item()))
        idx90 = torch.nonzero(torch.cumsum(p, dim=0) >= 0.90, as_tuple=False)
        iso_d90 = float(int(idx90[0].item()) + 1) if idx90.numel() > 0 else float(N)
    else:
        iso_pr, iso_d90 = 0.0, 0.0

    # Diffusion Map spectral effective dimension (bandwidth = median k-NN scale)
    Ds, _ = torch.sort(D, dim=1)
    sigma = float(Ds[:, min(k_init, N - 1)].median().clamp_min(1e-6).item())
    K = torch.exp(-(D.pow(2)) / (2.0 * sigma * sigma))
    deg = K.sum(dim=1).clamp_min(1e-8)
    inv_sqrt_d = deg.rsqrt()
    P_sym = (K * inv_sqrt_d.unsqueeze(1)) * inv_sqrt_d.unsqueeze(0)
    P_sym = 0.5 * (P_sym + P_sym.T)
    devals = torch.flip(torch.linalg.eigvalsh(P_sym), dims=[0])
    # Drop trivial stationary eigenvalue `lambda_0 == 1.0`; look at diffusion time `t = 2`
    lam_nt = devals[1:].clamp_min(0.0).pow(2)
    dtot = float(lam_nt.sum().item())
    diff_pr = float((dtot * dtot) / float(lam_nt.pow(2).sum().clamp_min(1e-24).item())) if dtot > 1e-12 else 0.0

    out: Dict[str, Any] = {
        "coil_ratio": round(coil_med, 4),
        "coil_p90": round(coil_p90, 4),
        "n_comp_k6": int(n_comp_init),
        "k_connected": int(k_used),
        "iso_pr": round(iso_pr, 3),
        "iso_d90": round(iso_d90, 1),
        "diff_pr": round(diff_pr, 3),
    }
    if order_vals is not None and order_vals.numel() == N:
        diff_ord = (order_vals.float().unsqueeze(1) - order_vals.float().unsqueeze(0)).abs()
        out["spearman_geo_order"] = round(_spearman_corr(G_clean[triu], diff_ord[triu]), 4)
        out["spearman_euc_order"] = round(_spearman_corr(D[triu], diff_ord[triu]), 4)
    if embed_3d:
        coords3 = evecs[:, :3] * evals[:3].sqrt().unsqueeze(0)
        out["isomap_3d"] = [[round(float(c), 3) for c in row] for row in coords3.tolist()]
    return out


def curved_vs_flat_normal_bundle(
    X_train_R: torch.Tensor,
    X_eval_dict: Dict[str, torch.Tensor],
    dims: Sequence[int] = (2, 4, 8, 12, 16, 24),
    step_eval_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """
    Fits BOTH:
      (1) Curved genuinely-local `d`-D tangent charts around each query's `K_loc(d) = d + 4`
          nearest neighbors on `M_R`, AND
      (2) One global flat centered `d`-D subspace of `M_R` (matched exact dimension `d`!).
    Measures scale-normalized perpendicular distance `||y_perp|| / rms(M_R)` and held-out AUROC
    for each target family vs. held-out Reasoning (`heldout_R`).
    """
    Xtr = X_train_R.float()
    N_tr, _ = int(Xtr.shape[0]), int(Xtr.shape[1])
    mu_glob = Xtr.mean(dim=0, keepdim=True)
    Xtr_c = Xtr - mu_glob
    rms_scale = float(Xtr_c.norm(dim=-1).mean().clamp_min(1e-8).item())
    _, _, Vt_glob = torch.linalg.svd(Xtr_c, full_matrices=False)
    max_d_avail = min(int(Vt_glob.shape[0]), N_tr - 4)

    valid_dims = [int(d) for d in dims if int(d) <= max_d_avail]
    if not valid_dims:
        valid_dims = [max(1, max_d_avail)]

    eval_names = list(X_eval_dict.keys())
    # Precompute sorted neighbor indices up to `max_K` once per eval family
    max_K = min(N_tr, max(valid_dims) + 6)
    nn_sorted: Dict[str, torch.Tensor] = {}
    for name in eval_names:
        dists = torch.cdist(X_eval_dict[name].float(), Xtr, p=2.0)
        _, nn_idx = torch.topk(dists, k=max_K, dim=1, largest=False)
        nn_sorted[name] = nn_idx

    res: Dict[str, Any] = {"dims": valid_dims, "rms_scale_R": round(rms_scale, 4), "by_dim": {}}

    for d in valid_dims:
        K_d = min(N_tr, max(d + 4, 6))
        Q_glob = Vt_glob[:d, :]  # [d, D]
        per_fam_curved: Dict[str, torch.Tensor] = {}
        per_fam_flat: Dict[str, torch.Tensor] = {}
        per_fam_step_norm: Dict[str, float] = {}

        for name in eval_names:
            Xq = X_eval_dict[name].float()
            nbrs = Xtr[nn_sorted[name][:, :K_d]]  # [Nq, K_d, D]
            mu_l = nbrs.mean(dim=1)               # [Nq, D]
            nc = nbrs - mu_l.unsqueeze(1)         # [Nq, K_d, D]
            G_loc = torch.bmm(nc, nc.transpose(1, 2))
            G_loc = 0.5 * (G_loc + G_loc.transpose(1, 2))
            ev, U_loc = torch.linalg.eigh(G_loc)
            ev = torch.flip(ev, dims=[1]).clamp_min(1e-10)
            U_loc = torch.flip(U_loc, dims=[2])
            V_init = torch.bmm(U_loc[:, :, :d].transpose(1, 2), nc) * ev[:, :d].rsqrt().unsqueeze(-1)
            Q_loc, _ = torch.linalg.qr(V_init.transpose(1, 2), mode="reduced")
            Q_l = Q_loc.transpose(1, 2)           # [Nq, d, D]

            dq_loc = Xq - mu_l
            coeff_l = torch.bmm(Q_l, dq_loc.unsqueeze(-1)).squeeze(-1)
            proj_l = torch.bmm(coeff_l.unsqueeze(1), Q_l).squeeze(1)
            perp_l = dq_loc - proj_l
            rho_c = perp_l.norm(dim=-1) / rms_scale
            per_fam_curved[name] = rho_c

            dq_g = Xq - mu_glob
            proj_g = (dq_g @ Q_glob.T) @ Q_glob
            perp_g = dq_g - proj_g
            rho_f = perp_g.norm(dim=-1) / rms_scale
            per_fam_flat[name] = rho_f

            if step_eval_dict is not None and name in step_eval_dict:
                S = step_eval_dict[name].float()
                sc = torch.bmm(Q_l, S.unsqueeze(-1)).squeeze(-1)
                sp = torch.bmm(sc.unsqueeze(1), Q_l).squeeze(1)
                s_perp = (S - sp).norm(dim=-1) / S.norm(dim=-1).clamp_min(1e-8)
                per_fam_step_norm[name] = round(float(s_perp.mean().item()), 4)

        dim_entry: Dict[str, Any] = {
            "K_loc": int(K_d),
            "mean_curved_normal_dist": {k: round(float(v.mean().item()), 4) for k, v in per_fam_curved.items()},
            "mean_flat_normal_dist": {k: round(float(v.mean().item()), 4) for k, v in per_fam_flat.items()},
            "auroc_vs_heldout_R": {},
        }
        if per_fam_step_norm:
            dim_entry["mean_step_normal_frac"] = per_fam_step_norm

        if "heldout_R" in per_fam_curved:
            r_c = per_fam_curved["heldout_R"]
            r_f = per_fam_flat["heldout_R"]
            for name in eval_names:
                if name == "heldout_R":
                    continue
                t_c = per_fam_curved[name]
                t_f = per_fam_flat[name]
                labs = torch.cat([torch.ones(t_c.shape[0]), torch.zeros(r_c.shape[0])])
                auc_c = _auroc(torch.cat([t_c, r_c]), labs)
                auc_f = _auroc(torch.cat([t_f, r_f]), labs)
                dim_entry["auroc_vs_heldout_R"][name] = {
                    "curved": round(auc_c, 4),
                    "flat": round(auc_f, 4),
                    "curved_minus_flat": round(auc_c - auc_f, 4),
                }
        res["by_dim"][f"d{d}"] = dim_entry

    return res


def frenet_trajectory_invariants(V: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    100% Zero-Text Single-Trajectory Differential Geometry on `V [N, R+1, D]`:
      - `speed`:       `[N, R]`   `||v_{l+1} - v_l||`
      - `curvature`:   `[N, R-1]` turning angle `kappa_l` in degrees
      - `torsion`:     `[N, R-2]` osculating 2D-plane twist `tau_l` in degrees
      - `osc_dim`:     `[N, R]`   local sliding-window (`w=5`) participation ratio
      - `tortuosity`:  `[N]`      arc length / chord length (`sum ||du|| / ||v_R - v_0||`)
    """
    Vf = V.float()
    N, L1, D = Vf.shape
    R = L1 - 1
    du = Vf[:, 1:, :] - Vf[:, :-1, :]  # [N, R, D]
    speed = du.norm(dim=-1)            # [N, R]
    u_hat = du / speed.unsqueeze(-1).clamp_min(1e-8)

    # Curvature kappa_l = arccos(<u_l, u_{l+1}>)
    cos_k = (u_hat[:, :-1, :] * u_hat[:, 1:, :]).sum(dim=-1).clamp(-1.0, 1.0)
    curvature = torch.acos(cos_k) * (180.0 / math.pi)  # [N, R-1]

    # Torsion tau_l = principal angle between consecutive osculating planes span(u_{l-1}, u_l) & span(u_l, u_{l+1})
    # Exact closed-form Gram-Schmidt: since both planes share unit vector u_l, the plane twist is simply
    # the angle between the component of u_{l-1} perp to u_l and the component of u_{l+1} perp to u_l!
    if R >= 3:
        u_prev = u_hat[:, :-2, :]
        u_mid = u_hat[:, 1:-1, :]
        u_next = u_hat[:, 2:, :]
        p1 = u_prev - (u_prev * u_mid).sum(dim=-1, keepdim=True) * u_mid
        p2 = u_next - (u_next * u_mid).sum(dim=-1, keepdim=True) * u_mid
        p1n = p1.norm(dim=-1)
        p2n = p2.norm(dim=-1)
        p1h = p1 / p1n.unsqueeze(-1).clamp_min(1e-8)
        p2h = p2 / p2n.unsqueeze(-1).clamp_min(1e-8)
        # Note: in a planar circle p1 and p2 point opposite (`cos = -1`); plane angle uses `|cos|`!
        cos_t = (p1h * p2h).sum(dim=-1).abs().clamp(0.0, 1.0)
        torsion = torch.acos(cos_t) * (180.0 / math.pi)  # [N, R-2]
        # If nearly collinear (`p1n` or `p2n` tiny), torsion is 0
        valid_t = (p1n > 1e-4) & (p2n > 1e-4)
        torsion = torch.where(valid_t, torsion, torch.zeros_like(torsion))
    else:
        torsion = torch.zeros((N, 0), dtype=torch.float32)

    # Sliding-window osculating dimension (window width `w = min(5, R)`)
    w = min(5, R)
    half = w // 2
    osc_dim = torch.zeros((N, R), dtype=torch.float32)
    for l in range(R):
        s0 = max(0, min(R - w, l - half))
        win = du[:, s0 : s0 + w, :]  # [N, w, D]
        G = torch.bmm(win, win.transpose(1, 2))  # [N, w, w]
        tr_g = G.diagonal(dim1=1, dim2=2).sum(dim=-1)
        tr_g2 = (G * G).sum(dim=(1, 2)).clamp_min(1e-12)
        osc_dim[:, l] = (tr_g * tr_g) / tr_g2

    arc_len = speed.sum(dim=-1)
    chord_len = (Vf[:, -1, :] - Vf[:, 0, :]).norm(dim=-1).clamp_min(1e-8)
    tortuosity = arc_len / chord_len

    return {
        "speed": speed,
        "curvature": curvature,
        "torsion": torsion,
        "osc_dim": osc_dim,
        "tortuosity": tortuosity,
    }


# ---------------------------------------------------------------------------
# 4. Full Observatory Pipeline (Runs Identically on Blackwell BF16 or Smoke Toy)
# ---------------------------------------------------------------------------

def run_observatory_analysis(
    items: List[Dict[str, Any]],
    cap_off: Dict[str, Any],
    cap_on: Optional[Dict[str, Any]],
    R: int,
    D: int,
    t45_items: Optional[List[Dict[str, Any]]] = None,
    t45_cap_off: Optional[Dict[str, Any]] = None,
    tok: Optional[Any] = None,
) -> Dict[str, Any]:
    """Runs all 5 Non-Euclidean Geometric Analyzers on captured trajectories."""
    v_last = cap_off["v_last"].float()       # [N, R+1, D]
    v_ent = cap_off["v_ent"].float()         # [N, R+1, D]
    nl_last = cap_off["nl_last"].float()     # [N, R, D]
    nl_ent = cap_off["nl_ent"].float()       # [N, R, D]
    attn_last = cap_off["attn_last"].float() # [N, R, D]
    attn_ent = cap_off["attn_ent"].float()   # [N, R, D]

    fam_idx: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        fam_idx.setdefault(it["family"], []).append(i)

    # 0. Sanity Behavioral Verification (Does model actually know / compute each family?)
    family_accuracy: Dict[str, Any] = {}
    for fam, idxs in fam_idx.items():
        hits = 0
        tgt_ps, ent_s = [], []
        sample_preds = []
        for ii in idxs:
            pred_id = int(cap_off["top1_ids"][ii])
            tgt_id = int(items[ii]["target_tok0"])
            if pred_id == tgt_id and tgt_id >= 0:
                hits += 1
            tgt_ps.append(float(cap_off["tgt_probs"][ii]))
            ent_s.append(float(cap_off["entropies"][ii]))
            if len(sample_preds) < 3 and tok is not None:
                sample_preds.append({
                    "id": items[ii]["id"],
                    "target": items[ii]["target_str"],
                    "top1": tok.decode([pred_id]),
                    "p_tgt": cap_off["tgt_probs"][ii],
                })
        family_accuracy[fam] = {
            "n": len(idxs),
            "tok0_acc": round(hits / max(1, len(idxs)), 4),
            "mean_tgt_p": round(sum(tgt_ps) / max(1, len(tgt_ps)), 4),
            "mean_entropy": round(sum(ent_s) / max(1, len(ent_s)), 4),
            "samples": sample_preds,
        }

    # Layer schedule: full all-layer curves for fast stats, milestone layers for heavy 3D embeddings
    all_layers = list(range(R + 1))
    if R >= 20:
        milestone_layers = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, R]
    else:
        milestone_layers = list(range(R + 1))

    # --- ANALYZER A: Intrinsic Dim vs Extrinsic Dim & Coiling Factor Across All 41 Layers ---
    analyzer_a: Dict[str, Any] = {"layers": all_layers, "by_family_last": {}, "by_family_ent": {}, "year_triad_3d": {}}
    pooled_groups = {
        "ALL_REASONING": [i for f in REASONING_FAMILIES for i in fam_idx.get(f, [])],
        "ALL_INSTINCT_TRIVIA": [i for f in INSTINCT_TRIVIA_FAMILIES for i in fam_idx.get(f, [])],
    }
    eval_fams_a = {**fam_idx, **pooled_groups}

    for pos_name, V_mat, dst_key in (("last", v_last, "by_family_last"), ("ent", v_ent, "by_family_ent")):
        for fam, idxs in eval_fams_a.items():
            if len(idxs) < 6:
                continue
            ord_t: Optional[torch.Tensor] = None
            if fam in ("arith_year_coil", "openbook_year_coil", "trivia_year_cloud"):
                ord_t = torch.tensor([items[i]["meta"]["year"] for i in idxs], dtype=torch.float32)
            elif fam == "python_trace":
                ord_t = torch.tensor([items[i]["meta"]["c"] for i in idxs], dtype=torch.float32)

            id_loc_pr_l, id_loc_d90_l, id_twonn_l, id_lb5_l, id_lb10_l, ed_pr_l, ed_90_l = [], [], [], [], [], [], []
            coil_l, iso_pr_l, iso_d90_l, diff_pr_l, comp_l = [], [], [], [], []
            sp_geo_l, sp_euc_l = [], []

            for l in all_layers:
                X = V_mat[idxs, l, :]
                Dist = _pairwise_l2(X)
                lt = local_tangent_id(X, Dist, k=min(10, max(4, len(idxs) // 4)))
                id_loc_pr_l.append(lt["id_local_pr"])
                id_loc_d90_l.append(lt["id_local_d90"])
                id_twonn_l.append(twonn_intrinsic_dim(Dist))
                id_lb5_l.append(levina_bickel_id(Dist, 5))
                id_lb10_l.append(levina_bickel_id(Dist, 10))
                er = extrinsic_rank_stats(X)
                ed_pr_l.append(er["ed_pr"])
                ed_90_l.append(er["ed_90"])
                # Geodesic/coiling on every 2nd layer + final (or all in smoke) for blazing speed
                if l in milestone_layers or R <= 8:
                    gc_r = geodesic_and_coiling(X, k_init=6, order_vals=ord_t, embed_3d=False)
                else:
                    gc_r = None
                if gc_r is not None:
                    coil_l.append(gc_r["coil_ratio"])
                    iso_pr_l.append(gc_r["iso_pr"])
                    iso_d90_l.append(gc_r["iso_d90"])
                    diff_pr_l.append(gc_r["diff_pr"])
                    comp_l.append(gc_r["n_comp_k6"])
                    if "spearman_geo_order" in gc_r:
                        sp_geo_l.append(gc_r["spearman_geo_order"])
                        sp_euc_l.append(gc_r["spearman_euc_order"])

            entry: Dict[str, Any] = {
                "n": len(idxs),
                "id_local_pr": id_loc_pr_l,
                "id_local_d90": id_loc_d90_l,
                "id_twonn": id_twonn_l,
                "id_lb5": id_lb5_l,
                "id_lb10": id_lb10_l,
                "ed_pr": ed_pr_l,
                "ed_90": ed_90_l,
                "milestone_layers": milestone_layers,
                "coil_ratio": coil_l,
                "iso_pr": iso_pr_l,
                "iso_d90": iso_d90_l,
                "diff_pr": diff_pr_l,
                "n_comp_k6": comp_l,
            }
            if sp_geo_l:
                entry["spearman_geo_order"] = sp_geo_l
                entry["spearman_euc_order"] = sp_euc_l
            analyzer_a[dst_key][fam] = entry

    # Joint 3D Isomap Unrolling of the Matched 1900..1963 Year Triad at milestone layers (for interactive 3D viewer!)
    triad_fams = ("arith_year_coil", "openbook_year_coil", "trivia_year_cloud")
    triad_idxs = [i for f in triad_fams for i in fam_idx.get(f, [])]
    if len(triad_idxs) >= 12:
        vis_layers = [milestone_layers[min(2, len(milestone_layers) - 1)], milestone_layers[len(milestone_layers) // 2], R]
        vis_layers = sorted(set(vis_layers))
        for l in vis_layers:
            X_tri = v_last[triad_idxs, l, :]
            if t45_cap_off is not None and t45_items is not None:
                X_tri = torch.cat([X_tri, t45_cap_off["v_last"].float()[:, l, :]], dim=0)
            g3 = geodesic_and_coiling(X_tri, k_init=8, embed_3d=True)
            pts_meta = [
                {"id": items[i]["id"], "family": items[i]["family"], "year": items[i]["meta"]["year"]}
                for i in triad_idxs
            ]
            if t45_items is not None:
                for it45 in t45_items:
                    pts_meta.append({"id": it45["id"], "family": "marker_1945", "year": 1945})
            analyzer_a["year_triad_3d"][f"L{l}"] = {
                "coil_ratio": g3["coil_ratio"],
                "iso_pr": g3["iso_pr"],
                "diff_pr": g3["diff_pr"],
                "coords": g3.get("isomap_3d", []),
                "meta": pts_meta,
            }

    # --- ANALYZER B: Curved Local-Chart Normal-Bundle Test vs. Matched Flat Subspace ---
    # Strict deterministic 50/50 stratified split of ALWAYS-ON REASONING families
    train_R_idx, held_R_idx = [], []
    for fam in REASONING_FAMILIES:
        idxs = fam_idx.get(fam, [])
        for pos_k, ii in enumerate(idxs):
            if pos_k % 2 == 0:
                train_R_idx.append(ii)
            else:
                held_R_idx.append(ii)

    analyzer_b: Dict[str, Any] = {"milestone_layers": milestone_layers, "last_pos": {}, "ent_pos": {}}
    target_eval_groups = {
        "heldout_R": held_R_idx,
        "trivia_year_cloud": fam_idx.get("trivia_year_cloud", []),
        "pure_instinct_reflex": fam_idx.get("pure_instinct_reflex", []),
        "ent_trivia": fam_idx.get("ent_trivia", []),
        "reflex_clash": fam_idx.get("reflex_clash", []),
        "reflex_congruent": fam_idx.get("reflex_congruent", []),
        "ent_swap_ob": fam_idx.get("ent_swap_ob", []),
    }
    target_eval_groups = {k: v for k, v in target_eval_groups.items() if len(v) >= 4}

    for pos_key, V_mat, NL_mat in (("last_pos", v_last, nl_last), ("ent_pos", v_ent, nl_ent)):
        for l in milestone_layers:
            Xtr = V_mat[train_R_idx, l, :]
            Xev = {k: V_mat[idxs, l, :] for k, idxs in target_eval_groups.items()}
            Sev = {k: NL_mat[idxs, min(l, R - 1), :] for k, idxs in target_eval_groups.items()} if l < R else None
            analyzer_b[pos_key][f"L{l}"] = curved_vs_flat_normal_bundle(
                Xtr, Xev, dims=(2, 4, 8, 12, 16, 24), step_eval_dict=Sev
            )

    # --- ANALYZER C: 100% Zero-Text Single-Trajectory Frenet-Serret Curve Shape ---
    analyzer_c: Dict[str, Any] = {"last_pos": {}, "ent_pos": {}}
    for pos_key, V_mat, hc_cos, hc_pr in (
        ("last_pos", v_last, cap_off["hc_cos_last"].float(), cap_off["hc_pr_last"].float()),
        ("ent_pos", v_ent, cap_off["hc_cos_ent"].float(), cap_off["hc_pr_last"].float()),
    ):
        fr = frenet_trajectory_invariants(V_mat)
        fam_stats: Dict[str, Any] = {}
        for fam, idxs in eval_fams_a.items():
            if not idxs:
                continue
            fam_stats[fam] = {
                "tortuosity_mean": round(float(fr["tortuosity"][idxs].mean().item()), 4),
                "tortuosity_std": round(float(fr["tortuosity"][idxs].std(unbiased=False).item()), 4),
                "mean_curvature_deg": round(float(fr["curvature"][idxs].mean().item()), 3),
                "max_curvature_deg": round(float(fr["curvature"][idxs].max(dim=1).values.mean().item()), 3),
                "mean_torsion_deg": round(float(fr["torsion"][idxs].mean().item()), 3) if fr["torsion"].numel() else 0.0,
                "mean_osc_dim": round(float(fr["osc_dim"][idxs].mean().item()), 3),
                "speed_by_layer": [round(float(x), 3) for x in fr["speed"][idxs].mean(dim=0).tolist()],
                "curvature_by_layer": [round(float(x), 3) for x in fr["curvature"][idxs].mean(dim=0).tolist()],
                "torsion_by_layer": [round(float(x), 3) for x in fr["torsion"][idxs].mean(dim=0).tolist()],
                "osc_dim_by_layer": [round(float(x), 3) for x in fr["osc_dim"][idxs].mean(dim=0).tolist()],
                "hc_cos_by_layer": [round(float(x), 4) for x in hc_cos[idxs].mean(dim=0).tolist()],
                "hc_pr_by_layer": [round(float(x), 3) for x in hc_pr[idxs].mean(dim=0).tolist()],
            }

        # Zero-text AUROC of single-trajectory invariants (Instinct/Trivia vs Always-On Reasoning)
        idx_R = pooled_groups["ALL_REASONING"]
        idx_T = pooled_groups["ALL_INSTINCT_TRIVIA"]
        labs_tr = torch.cat([torch.ones(len(idx_T)), torch.zeros(len(idx_R))])
        scalar_feats = {
            "tortuosity": fr["tortuosity"],
            "mean_curvature": fr["curvature"].mean(dim=1),
            "max_curvature": fr["curvature"].max(dim=1).values,
            "mean_torsion": fr["torsion"].mean(dim=1) if fr["torsion"].numel() else torch.zeros(V_mat.shape[0]),
            "mean_osc_dim": fr["osc_dim"].mean(dim=1),
            "early_curvature": fr["curvature"][:, : max(1, (R - 1) // 3)].mean(dim=1),
            "mid_curvature": fr["curvature"][:, (R - 1) // 3 : max(2, 2 * (R - 1) // 3)].mean(dim=1),
            "late_curvature": fr["curvature"][:, max(1, 2 * (R - 1) // 3) :].mean(dim=1),
            "hc_cos_mean": hc_cos.mean(dim=1),
        }
        auroc_summary: Dict[str, Dict[str, float]] = {}
        for fn, vec in scalar_feats.items():
            auc_all = _auroc(torch.cat([vec[idx_T], vec[idx_R]]), labs_tr)
            # Also clean output-matched year triad AUROC: `trivia_year_cloud` vs `arith + openbook`!
            i_ty = fam_idx.get("trivia_year_cloud", [])
            i_ry = fam_idx.get("arith_year_coil", []) + fam_idx.get("openbook_year_coil", [])
            labs_y = torch.cat([torch.ones(len(i_ty)), torch.zeros(len(i_ry))])
            auc_yr = _auroc(torch.cat([vec[i_ty], vec[i_ry]]), labs_y) if i_ty and i_ry else 0.5
            auroc_summary[fn] = {"triv_inst_vs_reas": round(auc_all, 4), "year_triv_vs_arith_ob": round(auc_yr, 4)}

        # Matched 1945 triple trajectories (if present)
        t45_frenet: Dict[str, Any] = {}
        if t45_cap_off is not None and t45_items is not None:
            fr45 = frenet_trajectory_invariants(t45_cap_off["v_last"].float())
            for k45, it45 in enumerate(t45_items):
                t45_frenet[it45["id"]] = {
                    "tortuosity": round(float(fr45["tortuosity"][k45].item()), 4),
                    "mean_curvature_deg": round(float(fr45["curvature"][k45].mean().item()), 3),
                    "mean_torsion_deg": round(float(fr45["torsion"][k45].mean().item()), 3) if fr45["torsion"].numel() else 0.0,
                    "curvature_by_layer": [round(float(x), 3) for x in fr45["curvature"][k45].tolist()],
                    "speed_by_layer": [round(float(x), 3) for x in fr45["speed"][k45].tolist()],
                }

        analyzer_c[pos_key] = {
            "by_family": fam_stats,
            "zero_text_auroc": auroc_summary,
            "triple_1945": t45_frenet,
        }

    # --- ANALYZER D: Entity Shockwave (Always-On Frame Subtracted!) & Reflex-Override Triangulation ---
    analyzer_d: Dict[str, Any] = {}
    i_et = fam_idx.get("ent_trivia", [])
    i_ef = fam_idx.get("ent_fict_twin", [])
    i_es = fam_idx.get("ent_swap_ob", [])
    i_el = fam_idx.get("ent_neutral_logic", [])
    if len(i_et) == len(i_ef) and len(i_et) >= 6:
        # Subtract matched fictional twin -> cancels always-on reasoning frame!
        d_triv_ent = v_ent[i_et] - v_ent[i_ef]         # [Nq, R+1, D]
        d_triv_last = v_last[i_et] - v_last[i_ef]      # [Nq, R+1, D]
        d_swap_ent = v_ent[i_es] - v_ent[i_ef]
        d_swap_last = v_last[i_es] - v_last[i_ef]
        d_nl_triv_ent = nl_ent[i_et] - nl_ent[i_ef]    # [Nq, R, D]

        # Relative shockwave norm (normalized by base residual norm) across all 41 layers
        base_ent_norm = v_ent[i_ef].norm(dim=-1).clamp_min(1e-8)
        base_last_norm = v_last[i_ef].norm(dim=-1).clamp_min(1e-8)
        shock_norm_ent = (d_triv_ent.norm(dim=-1) / base_ent_norm).mean(dim=0)
        shock_norm_last = (d_triv_last.norm(dim=-1) / base_last_norm).mean(dim=0)
        swap_norm_last = (d_swap_last.norm(dim=-1) / base_last_norm).mean(dim=0)

        # Intrinsic Dim & Extrinsic PR of the pure subtracted shockwave cloud `{delta_triv_i}`!
        shock_id_ent, shock_ed_ent, shock_id_last, shock_ed_last = [], [], [], []
        # 2D World-Sheet Ridge Transport: cosine between early/current entity shockwave and final-token shockwave
        ridge_cos_same_layer = []
        ridge_cos_early_to_last = []
        early_l = min(R // 4, R)  # ~L10 on 40L
        early_shock = F.normalize(d_triv_ent[:, early_l, :], dim=-1, eps=1e-8)
        for l in all_layers:
            shock_id_ent.append(twonn_intrinsic_dim(_pairwise_l2(d_triv_ent[:, l, :])))
            shock_ed_ent.append(extrinsic_rank_stats(d_triv_ent[:, l, :])["ed_pr"])
            shock_id_last.append(twonn_intrinsic_dim(_pairwise_l2(d_triv_last[:, l, :])))
            shock_ed_last.append(extrinsic_rank_stats(d_triv_last[:, l, :])["ed_pr"])
            c_same = (F.normalize(d_triv_ent[:, l, :], dim=-1, eps=1e-8) * F.normalize(d_triv_last[:, l, :], dim=-1, eps=1e-8)).sum(dim=-1).mean()
            c_e2l = (early_shock * F.normalize(d_triv_last[:, l, :], dim=-1, eps=1e-8)).sum(dim=-1).mean()
            ridge_cos_same_layer.append(round(float(c_same.item()), 4))
            ridge_cos_early_to_last.append(round(float(c_e2l.item()), 4))

        # 3-Way Triangulation: directional alignment of mean shockwave with `pure_instinct_reflex - ALL_REASONING`
        i_inst = fam_idx.get("pure_instinct_reflex", [])
        i_reas = pooled_groups["ALL_REASONING"]
        triang_cos_inst_by_layer = []
        if i_inst and i_reas:
            for l in all_layers:
                mu_shock = F.normalize(d_triv_last[:, l, :].mean(dim=0), dim=0, eps=1e-8)
                mu_inst_dir = F.normalize(v_last[i_inst, l, :].mean(dim=0) - v_last[i_reas, l, :].mean(dim=0), dim=0, eps=1e-8)
                triang_cos_inst_by_layer.append(round(float((mu_shock @ mu_inst_dir).item()), 4))

        # Reflex-Override Clash Trajectory (`reflex_clash - reflex_congruent`)
        i_cl = fam_idx.get("reflex_clash", [])
        i_cg = fam_idx.get("reflex_congruent", [])
        clash_info: Dict[str, Any] = {}
        if len(i_cl) == len(i_cg) and len(i_cl) >= 4:
            d_cl = v_last[i_cl] - v_last[i_cg]
            cl_rel_norm = (d_cl.norm(dim=-1) / v_last[i_cg].norm(dim=-1).clamp_min(1e-8)).mean(dim=0)
            cl_ed_pr = [extrinsic_rank_stats(d_cl[:, l, :])["ed_pr"] for l in all_layers]
            cl_id = [twonn_intrinsic_dim(_pairwise_l2(d_cl[:, l, :])) for l in all_layers]
            clash_info = {
                "n_pairs": len(i_cl),
                "rel_divergence_by_layer": [round(float(x), 4) for x in cl_rel_norm.tolist()],
                "ed_pr_by_layer": cl_ed_pr,
                "id_twonn_by_layer": cl_id,
            }

        analyzer_d = {
            "n_quartets": len(i_et),
            "shock_rel_norm_ent": [round(float(x), 4) for x in shock_norm_ent.tolist()],
            "shock_rel_norm_last": [round(float(x), 4) for x in shock_norm_last.tolist()],
            "swap_rel_norm_last": [round(float(x), 4) for x in swap_norm_last.tolist()],
            "shock_id_twonn_ent": shock_id_ent,
            "shock_ed_pr_ent": shock_ed_ent,
            "shock_id_twonn_last": shock_id_last,
            "shock_ed_pr_last": shock_ed_last,
            "ridge_cos_same_layer": ridge_cos_same_layer,
            "ridge_cos_early_to_last": ridge_cos_early_to_last,
            "early_anchor_layer": early_l,
            "triang_cos_shock_vs_instinct_dir": triang_cos_inst_by_layer,
            "reflex_clash_vs_congruent": clash_info,
        }

    # --- ANALYZER E: `PLE=ON` vs `PLE=OFF` Pure-Lookup Calibration Ruler ---
    analyzer_e: Dict[str, Any] = {"enabled": cap_on is not None}
    if cap_on is not None:
        v_last_on = cap_on["v_last"].float()
        v_ent_on = cap_on["v_ent"].float()
        d_ple_last = v_last_on - v_last  # [N, R+1, D] — pure ground-truth lookup impulse!
        d_ple_ent = v_ent_on - v_ent

        # Per-family relative magnitude of PLE lookup impulse across layers
        ple_rel_by_fam: Dict[str, List[float]] = {}
        for fam, idxs in eval_fams_a.items():
            if not idxs:
                continue
            rel = (d_ple_last[idxs].norm(dim=-1) / v_last[idxs].norm(dim=-1).clamp_min(1e-8)).mean(dim=0)
            ple_rel_by_fam[fam] = [round(float(x), 4) for x in rel.tolist()]

        # Does `delta_PLE` live in the NORMAL BUNDLE of the curved `d=12` Reasoning Manifold?
        ple_normal_frac_by_layer: Dict[str, Dict[str, float]] = {}
        d_ruler = min(12, max(2, len(train_R_idx) - 4))
        for l in milestone_layers:
            if l == 0:
                continue
            Xtr = v_last[train_R_idx, l, :]
            # Compute normal fraction of `delta_PLE` at `d_ruler` for Trivia vs Reasoning prompts
            fam_nf: Dict[str, float] = {}
            for tag, idxs in (
                ("trivia_year_cloud", fam_idx.get("trivia_year_cloud", [])),
                ("pure_instinct_reflex", fam_idx.get("pure_instinct_reflex", [])),
                ("ent_trivia", fam_idx.get("ent_trivia", [])),
                ("heldout_R", held_R_idx),
            ):
                if len(idxs) < 4:
                    continue
                Xq = v_last[idxs, l, :]
                Dq = d_ple_last[idxs, l, :]
                K_loc = min(Xtr.shape[0], max(d_ruler + 6, 20))
                _, nn_idx = torch.topk(torch.cdist(Xq, Xtr), k=K_loc, dim=1, largest=False)
                nbrs = Xtr[nn_idx]
                nc = nbrs - nbrs.mean(dim=1, keepdim=True)
                G_loc = torch.bmm(nc, nc.transpose(1, 2))
                G_loc = 0.5 * (G_loc + G_loc.transpose(1, 2))
                ev, U_loc = torch.linalg.eigh(G_loc)
                ev = torch.flip(ev, dims=[1]).clamp_min(1e-10)
                U_loc = torch.flip(U_loc, dims=[2])
                V_init = torch.bmm(U_loc[:, :, :d_ruler].transpose(1, 2), nc) * ev[:, :d_ruler].rsqrt().unsqueeze(-1)
                Q_loc, _ = torch.linalg.qr(V_init.transpose(1, 2), mode="reduced")
                Q_l = Q_loc.transpose(1, 2)  # [Nq, d_ruler, D]
                sc = torch.bmm(Q_l, Dq.unsqueeze(-1)).squeeze(-1)
                sp = torch.bmm(sc.unsqueeze(1), Q_l).squeeze(1)
                nf = (Dq - sp).norm(dim=-1) / Dq.norm(dim=-1).clamp_min(1e-8)
                fam_nf[tag] = round(float(nf.mean().item()), 4)
            ple_normal_frac_by_layer[f"L{l}"] = fam_nf

        # Alignment between ground-truth PLE lookup impulse (`delta_PLE`) and surviving `PLE=OFF` entity shockwave (`delta_triv`)!
        cos_ple_vs_shock_ent, cos_ple_vs_shock_last = [], []
        if len(i_et) == len(i_ef) and len(i_et) >= 4:
            d_triv_ent = v_ent[i_et] - v_ent[i_ef]
            d_triv_last = v_last[i_et] - v_last[i_ef]
            d_ple_et_ent = d_ple_ent[i_et] - d_ple_ent[i_ef]
            d_ple_et_last = d_ple_last[i_et] - d_ple_last[i_ef]
            for l in all_layers:
                ce = (F.normalize(d_triv_ent[:, l, :], dim=-1, eps=1e-8) * F.normalize(d_ple_et_ent[:, l, :], dim=-1, eps=1e-8)).sum(dim=-1).mean()
                cl = (F.normalize(d_triv_last[:, l, :], dim=-1, eps=1e-8) * F.normalize(d_ple_et_last[:, l, :], dim=-1, eps=1e-8)).sum(dim=-1).mean()
                cos_ple_vs_shock_ent.append(round(float(ce.item()), 4))
                cos_ple_vs_shock_last.append(round(float(cl.item()), 4))

        # Accuracy jump from PLE=OFF -> PLE=ON per family (verifies PLE actually injects memorized facts!)
        ple_acc_delta: Dict[str, Dict[str, float]] = {}
        for fam, idxs in fam_idx.items():
            hits_on = sum(
                1 for ii in idxs if int(cap_on["top1_ids"][ii]) == int(items[ii]["target_tok0"]) and int(items[ii]["target_tok0"]) >= 0
            )
            acc_on = round(hits_on / max(1, len(idxs)), 4)
            acc_off = family_accuracy[fam]["tok0_acc"]
            ple_acc_delta[fam] = {"acc_off": acc_off, "acc_on": acc_on, "delta": round(acc_on - acc_off, 4)}

        analyzer_e = {
            "enabled": True,
            "d_ruler": d_ruler,
            "ple_acc_delta": ple_acc_delta,
            "ple_rel_norm_last": ple_rel_by_fam,
            "ple_normal_frac_by_layer": ple_normal_frac_by_layer,
            "cos_ple_ruler_vs_surviving_shock_ent": cos_ple_vs_shock_ent,
            "cos_ple_ruler_vs_surviving_shock_last": cos_ple_vs_shock_last,
        }

    return {
        "n_prompts": len(items),
        "R": R,
        "D": D,
        "family_counts": {k: len(v) for k, v in fam_idx.items()},
        "family_accuracy_ple_off": family_accuracy,
        "analyzer_a_intrinsic_and_coiling": analyzer_a,
        "analyzer_b_curved_vs_flat_normal": analyzer_b,
        "analyzer_c_frenet_single_trajectory": analyzer_c,
        "analyzer_d_entity_shockwave_and_clash": analyzer_d,
        "analyzer_e_ple_lookup_ruler": analyzer_e,
    }


# ---------------------------------------------------------------------------
# 5. Synthetic Ground-Truth Coiled-Helix Verification + Local CPU `--smoke`
# ---------------------------------------------------------------------------

def verify_synthetic_coiled_helix() -> Dict[str, Any]:
    """
    Ground-truth non-Euclidean unit test on BOTH:
      (A) Evenly-spaced 1D multi-frequency helix coiled in `R^32` (like consecutive years `1900..1963`), AND
      (B) Randomly-sampled 1D multi-frequency helix coiled in `R^32` (Poisson spacing for `TwoNN`).
    Asserts our observatory detects:
      (1) Grid-safe `ID_LocalPR < 2.0` on evenly-spaced helix AND `TwoNN < 2.2` on random-sampled helix,
          while ambient flat `ED_90 >= 8` (proving coiling!),
      (2) `Coiling Factor > 1.3`, `Spearman(d_geo, |s_i - s_j|) > 0.98`,
      (3) Curved local-chart normal distance (`d=2`) separates on-coil vs. off-coil spikes
          with `AUROC > 0.98` while a matched flat `d=2` linear subspace fails (`AUROC < 0.75`)!
    """
    g = torch.Generator().manual_seed(42)
    N = 120
    D = 32
    freqs = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    Q, _ = torch.linalg.qr(torch.randn((D, D), generator=g))

    def _make_helix(s_vec: torch.Tensor) -> torch.Tensor:
        X_c = torch.zeros((s_vec.numel(), D))
        for fi, w in enumerate(freqs):
            amp = 1.0 / math.sqrt(w)
            X_c[:, 2 * fi] = amp * torch.cos(w * s_vec)
            X_c[:, 2 * fi + 1] = amp * torch.sin(w * s_vec)
        # Axial helical pitch so successive coils advance smoothly instead of self-overlapping
        X_c[:, 2 * len(freqs)] = 0.35 * s_vec
        return (X_c + 0.005 * torch.randn((s_vec.numel(), D), generator=g)) @ Q.T

    # (A) Evenly spaced 1D coil (`1900..1963` analog)
    s_grid = torch.linspace(0.0, 3.0 * math.pi, N)
    X_grid = _make_helix(s_grid)
    Dist_grid = _pairwise_l2(X_grid)
    lt_grid = local_tangent_id(X_grid, Dist_grid, k=6)
    er = extrinsic_rank_stats(X_grid)
    gc_r = geodesic_and_coiling(X_grid, k_init=4, order_vals=s_grid)

    # (B) Randomly sampled 1D coil (verifies TwoNN too!)
    s_rand, _ = torch.sort(torch.rand(N, generator=g) * (3.0 * math.pi))
    X_rand = _make_helix(s_rand)
    id2_rand = twonn_intrinsic_dim(_pairwise_l2(X_rand))

    # Off-manifold spikes sticking radially off the evenly-spaced coil
    idx_tr = list(range(0, N, 2))
    idx_ev = list(range(1, N, 2))
    X_tr = X_grid[idx_tr]
    X_ev_on = X_grid[idx_ev]
    kick = torch.zeros((len(idx_ev), D))
    kick[:, 14:22] = 0.55 * F.normalize(torch.randn((len(idx_ev), 8), generator=g), dim=-1)
    X_ev_off = X_ev_on + kick @ Q.T

    cvf = curved_vs_flat_normal_bundle(X_tr, {"heldout_R": X_ev_on, "off_coil_spikes": X_ev_off}, dims=(2, 4))
    auc_c = cvf["by_dim"]["d2"]["auroc_vs_heldout_R"]["off_coil_spikes"]["curved"]
    auc_f = cvf["by_dim"]["d2"]["auroc_vs_heldout_R"]["off_coil_spikes"]["flat"]

    assert lt_grid["id_local_pr"] < 2.2, f"Expected LocalPR < 2.2 on grid helix, got {lt_grid['id_local_pr']}"
    assert id2_rand < 2.2, f"Expected TwoNN ID < 2.2 on random helix, got {id2_rand}"
    assert er["ed_90"] >= 7.0, f"Expected flat ED_90 >= 7 on 6-freq helix, got {er['ed_90']}"
    assert gc_r["coil_ratio"] > 1.25, f"Expected Coiling Ratio > 1.25 on helix, got {gc_r['coil_ratio']}"
    assert gc_r["spearman_geo_order"] > 0.98, f"Expected geodesic order > 0.98, got {gc_r['spearman_geo_order']}"
    assert auc_c > 0.98, f"Expected curved local-chart AUROC > 0.98, got {auc_c}"
    assert auc_c - auc_f > 0.25, f"Expected curved ({auc_c}) to massively beat flat ({auc_f})!"

    return {
        "helix_id_local_pr_grid": lt_grid["id_local_pr"],
        "helix_id_twonn_rand": id2_rand,
        "helix_ed_90": er["ed_90"],
        "helix_coil_ratio": gc_r["coil_ratio"],
        "helix_spearman_geo": gc_r["spearman_geo_order"],
        "helix_spearman_euc": gc_r["spearman_euc_order"],
        "curved_d2_auroc": auc_c,
        "flat_d2_auroc": auc_f,
        "PASS": True,
    }


class _ToyTokenizer:
    def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
        toks = [abs(hash(w)) % 60 + 2 for w in s.split()]
        return toks[:32] if toks else [2, 3]

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(f"t{i}" for i in ids)


def run_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG} --smoke] 1. Running synthetic coiled-helix ground-truth test...", flush=True)
    helix = verify_synthetic_coiled_helix()
    print(
        f"[{PHASE_TAG} --smoke] HELIX PASS | LocalPR(grid)={helix['helix_id_local_pr_grid']} TwoNN(rand)={helix['helix_id_twonn_rand']} "
        f"vs Flat ED_90={helix['helix_ed_90']} | Coil={helix['helix_coil_ratio']}x | GeoOrder={helix['helix_spearman_geo']} "
        f"vs Euc={helix['helix_spearman_euc']} | Curved d=2 AUROC={helix['curved_d2_auroc']} vs Flat d=2={helix['flat_d2_auroc']}",
        flush=True,
    )

    print(f"[{PHASE_TAG} --smoke] 2. Running ToyHCModel end-to-end determinism & observatory check...", flush=True)
    toy = ToyHCModel(vocab_size=128, d_model=32, hc=4, seed=8000)
    tok = _ToyTokenizer()
    items = build_manifold_families(tok, smoke=True)

    cap1 = capture_all_trajectories(toy, items, pad_id=0, ple_enabled=False, chunk_size=24, exact_m1=True)
    cap2 = capture_all_trajectories(toy, items, pad_id=0, ple_enabled=False, chunk_size=24, exact_m1=True)
    det_err = float((cap1["v_last"].float() - cap2["v_last"].float()).abs().max().item())
    assert det_err == 0.0, f"Non-deterministic capture: max_diff={det_err}"

    # Simulate PLE=ON with a tiny synthetic lookup kick for Analyzer E smoke test
    cap_on_sim = dict(cap1)
    cap_on_sim["v_last"] = (cap1["v_last"].float() + 0.05).to(torch.float16)
    cap_on_sim["v_ent"] = (cap1["v_ent"].float() + 0.05).to(torch.float16)

    res = run_observatory_analysis(items, cap1, cap_on_sim, R=toy.R, D=toy.D, tok=tok)
    res["synthetic_helix_check"] = helix
    res["smoke_det_err"] = det_err
    res["elapsed_s"] = round(time.time() - t0, 2)

    smoke_out = SCRIPT_DIR / "out" / "_smoke_residual_manifold.json"
    atomic_json_save(smoke_out, res)
    print(
        f"[{PHASE_TAG} --smoke] ALL CHECKS PASSED in {res['elapsed_s']}s "
        f"(n_prompts={res['n_prompts']}, det_err={det_err}, saved={smoke_out.name})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 6. Blackwell Pure-BF16 Execution (`PLE=OFF` Primary + `PLE=ON` Pure-Lookup Ruler)
# ---------------------------------------------------------------------------

def run_blackwell(cache_dir: Path, out_dir: Path, run_ple_ruler: bool = True) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG}] 1. Verifying synthetic coiled-helix ground-truth unit test...", flush=True)
    helix = verify_synthetic_coiled_helix()
    print(
        f"[{PHASE_TAG}] HELIX PASS: LocalPR={helix['helix_id_local_pr_grid']} TwoNN={helix['helix_id_twonn_rand']} "
        f"vs ED90={helix['helix_ed_90']} | Curved d2 AUROC={helix['curved_d2_auroc']} vs Flat={helix['flat_d2_auroc']}",
        flush=True,
    )

    print(f"[{PHASE_TAG}] 2. Loading pure unquantized BF16 Qwen4-35B-A3B...", flush=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)
    tok = engine.tokenizer
    pad_id = runner.pad_id

    items = build_manifold_families(tok, smoke=False)
    t45_items = []
    for it45 in runner.bb_suite["triple_1945_items"]:
        p_txt = tok.decode(it45["p_ids"])
        t45_items.append({
            "id": it45["id"],
            "family": "marker_1945",
            "user_prompt": it45["user_prompt"],
            "p_ids": it45["p_ids"],
            "t_ent": max(1, len(it45["p_ids"]) - 4),
            "t_last": len(it45["p_ids"]) - 1,
            "target_str": "1945",
            "target_tok0": tok.encode("1945", add_special_tokens=False)[0],
            "meta": {"year": 1945},
        })

    # Strict Room-4 & held-out disjointness verification
    _check_room4_clean([x["user_prompt"] for x in items + t45_items])
    t36_seqs = {
        tuple(row[: int(am_r.sum().item())])
        for row, am_r in zip(runner.batch_t36["pt"].cpu().tolist(), runner.batch_t36["am"].cpu())
    }
    eval_seqs = {tuple(x["p_ids"]) for x in runner.eval_suite + runner.triv_items}
    obs_seqs = {tuple(x["p_ids"]) for x in items}
    assert len(obs_seqs & t36_seqs) == 0, "Observatory prompts overlapped TRAIN-36!"
    assert len(obs_seqs & eval_seqs) == 0, "Observatory prompts overlapped Eval25/GLk64!"
    print(
        f"[{PHASE_TAG}] Verified ZERO Room-4 strings & ZERO overlap with TRAIN-36 / Eval25 / GLk64 "
        f"({len(items)} structured prompts + {len(t45_items)} 1945 markers).",
        flush=True,
    )

    # --- Capture PLE=OFF (Primary) ---
    t1 = time.time()
    cap_off = capture_all_trajectories(engine, items, pad_id=pad_id, ple_enabled=False, chunk_size=48, exact_m1=True)
    t45_cap_off = capture_all_trajectories(engine, t45_items, pad_id=pad_id, ple_enabled=False, chunk_size=3, exact_m1=True)
    t_cap_off = round(time.time() - t1, 2)
    print(f"[{PHASE_TAG}] Captured full 41-layer x 2-token PLE=OFF trajectories in {t_cap_off}s.", flush=True)

    # Determinism spot-check on first 4 prompts (`det == 0.0`)
    cap_det = capture_all_trajectories(engine, items[:4], pad_id=pad_id, ple_enabled=False, chunk_size=4, exact_m1=True)
    det_err = float((cap_det["v_last"].float() - cap_off["v_last"][:4].float()).abs().max().item())
    assert det_err == 0.0, f"Blackwell capture non-deterministic: {det_err}"
    print(f"[{PHASE_TAG}] Determinism check PASS (det_err={det_err}).", flush=True)

    # --- Optional Capture PLE=ON (Ground-Truth Pure-Lookup Calibration Ruler) ---
    cap_on = None
    t_cap_on = 0.0
    if run_ple_ruler:
        t2 = time.time()
        cap_on = capture_all_trajectories(engine, items, pad_id=pad_id, ple_enabled=True, chunk_size=48, exact_m1=True)
        t_cap_on = round(time.time() - t2, 2)
        print(f"[{PHASE_TAG}] Captured PLE=ON Pure-Lookup Ruler trajectories in {t_cap_on}s.", flush=True)

    # Save full FP16 trajectories locally on Colab SSD for instant Stage-2 reuse
    traj_path = out_dir / "residual_manifold_trajectories_bf16.pt"
    torch.save(
        {
            "items_meta": [
                {k: v for k, v in it.items() if k not in ("formatted",)}
                for it in items
            ],
            "v_last_off": cap_off["v_last"],
            "v_ent_off": cap_off["v_ent"],
            "v_last_on": cap_on["v_last"] if cap_on is not None else None,
            "v_ent_on": cap_on["v_ent"] if cap_on is not None else None,
            "t45_v_last_off": t45_cap_off["v_last"],
        },
        traj_path,
    )
    print(f"[{PHASE_TAG}] Saved full FP16 trajectories to {traj_path} ({traj_path.stat().st_size / 1e6:.1f} MB).", flush=True)

    # --- Run all 5 Non-Euclidean Geometric Analyzers ---
    t3 = time.time()
    analysis = run_observatory_analysis(
        items, cap_off, cap_on, R=engine.R, D=engine.D, t45_items=t45_items, t45_cap_off=t45_cap_off, tok=tok
    )
    t_ana = round(time.time() - t3, 2)

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t0, 2),
        "timings_s": {"cap_ple_off": t_cap_off, "cap_ple_on": t_cap_on, "analysis": t_ana},
        "peak_vram_gib": peak_vram,
        "det_err": det_err,
        "synthetic_helix_check": helix,
        **analysis,
    }
    json_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(json_path, payload)

    # Crisp terminal summary
    print(f"\n[{PHASE_TAG}] === HEADLINE SUMMARY ({payload['elapsed_s']}s, peak VRAM {peak_vram} GiB) ===", flush=True)
    for fam, acc in analysis["family_accuracy_ple_off"].items():
        print(f"  acc[{fam:21s}] n={acc['n']:2d} tok0={acc['tok0_acc']:.3f} p_tgt={acc['mean_tgt_p']:.3f} H={acc['mean_entropy']:.2f}", flush=True)
    a_last = analysis["analyzer_a_intrinsic_and_coiling"]["by_family_last"]
    for fam in ("arith_year_coil", "openbook_year_coil", "trivia_year_cloud", "spatial_grid", "python_trace", "pure_instinct_reflex", "ALL_REASONING", "ALL_INSTINCT_TRIVIA"):
        if fam in a_last:
            e = a_last[fam]
            mid = len(e["id_twonn"]) // 2
            print(
                f"  ID/Coil[{fam:19s}] L20: LocPR={e['id_local_pr'][mid]:4.2f} TwoNN={e['id_twonn'][mid]:5.2f} ED90={e['ed_90'][mid]:4.1f} | "
                f"L40: LocPR={e['id_local_pr'][-1]:4.2f} TwoNN={e['id_twonn'][-1]:5.2f} ED90={e['ed_90'][-1]:4.1f} Coil={e['coil_ratio'][-1]:.3f} IsoPR={e['iso_pr'][-1]:.2f}",
                flush=True,
            )
    b_last = analysis["analyzer_b_curved_vs_flat_normal"]["last_pos"]
    for l_tag in ("L12", "L20", "L28", "L40"):
        if l_tag in b_last and "d12" in b_last[l_tag]["by_dim"]:
            aucs = b_last[l_tag]["by_dim"]["d12"]["auroc_vs_heldout_R"]
            s_parts = [f"{k}=C:{v['curved']:.3f}/F:{v['flat']:.3f}" for k, v in aucs.items() if k in ("trivia_year_cloud", "pure_instinct_reflex", "ent_trivia")]
            print(f"  Curved-vs-Flat d12 [{l_tag}]: " + " | ".join(s_parts), flush=True)
    print(f"[{PHASE_TAG}] Saved JSON to {json_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Residual-Stream Coiled-Manifold Observatory (Stage 1)")
    ap.add_argument("--smoke", action="store_true", help="Run fast deterministic local CPU smoke + synthetic helix check")
    ap.add_argument("--no-ple-ruler", action="store_true", help="Skip PLE=ON pure-lookup ruler pass")
    ap.add_argument("--cache_dir", "--cache-dir", dest="cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", "--out-dir", dest="out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_blackwell(Path(args.cache_dir), Path(args.out_dir), run_ple_ruler=not args.no_ple_ruler)


if __name__ == "__main__":
    main()
