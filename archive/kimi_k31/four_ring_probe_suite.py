#!/usr/bin/env python3
"""Strictly Disjoint 4-Ring Nested Onion Probe Suite (`288` prompts: `144` Half A + `144` Half B).

Designed specifically to let `Kimi K3.1 Pro` (2.8T MoE) reveal its own natural joints:
  - Ring 1A (`48`): Pure Zero-Prior Abstract Logic & Invented-Symbol Rules (0 trivia, 0 real APIs)
  - Ring 1B (`48`): Open-Book Reading & Counterfactual Override (fresh passages + Ring-4 overrides)
  - Ring 2  (`48`): Math & Formal Symbolic Execution
  - Ring 3  (`48`): Memorized Coding & Domain Craft (Python/Rust/SQL/HTTP/Git/CS APIs & idioms)
  - Ring 4  (`48`): Closed-Book Encyclopedia Trivia (capitals, elements, history, authors, science)
  - Control (`48`): Everyday Conversational Grammar & Simple Language

All 6 families have matched short single-answer prompt templates, zero prompt/entity overlap
between Half A (even indices) and Half B (odd indices), and deterministic generation (0 random seeds).
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List


def build_four_ring_suite() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(ring: str, sub: str, idx: int, prompt: str, answer: str) -> None:
        items.append({
            "id": f"{ring}_{idx:02d}",
            "ring": ring,
            "subfamily": sub,
            "half": "A" if (idx % 2 == 0) else "B",
            "prompt": prompt,
            "answer": answer,
        })

    # =========================================================================
    # RING 1A: Pure Zero-Prior Abstract Reasoning & Invented-Symbol Rules (48)
    # =========================================================================
    syllogism_nouns = [
        ("blorp", "zint", "quex", "Dax"), ("glim", "tarn", "vok", "Miv"),
        ("seln", "kral", "pum", "Bex"), ("driv", "nosh", "falk", "Tov"),
        ("wisp", "crag", "jelt", "Ryn"), ("plox", "murd", "snik", "Kip"),
        ("fren", "gult", "zorb", "Vex"), ("brim", "tusk", "kelp", "Niv"),
        ("cral", "dorp", "yint", "Sol"), ("vorn", "slib", "gex", "Pel"),
        ("husk", "mep", "triv", "Zan"), ("quib", "farn", "dox", "Lir"),
        ("sken", "brol", "vint", "Cax"), ("gorp", "teln", "mox", "Fip"),
        ("yelt", "sarn", "pruk", "Hov"), ("drel", "kint", "bux", "Wex"),
    ]
    for i, (a, b, c, name) in enumerate(syllogism_nouns):
        if i % 2 == 0:
            add(
                "ring1a_abstract", "syllogism_pos", i,
                f"Rule: Every {a} is a {b}. Every {b} is a {c}. Fact: {name} is a {a}. "
                f"Question: Is {name} definitely a {c}? Answer Yes or No:",
                " Yes",
            )
        else:
            add(
                "ring1a_abstract", "syllogism_neg", i,
                f"Rule: No {a} is a {b}. Every {c} is a {a}. Fact: {name} is a {c}. "
                f"Question: Can {name} be a {b}? Answer Yes or No:",
                " No",
            )

    # 16 Invented inline operator / mini-language state transitions
    op_cases = [
        ("zop(a, b) = 2*a + b", "zop(6, 5)", " 17"),
        ("vek(a, b) = 3*a - b", "vek(7, 4)", " 17"),
        ("mub(a, b) = a*b + 2", "mub(4, 5)", " 22"),
        ("tril(a, b) = (a + b) * 2", "tril(3, 8)", " 22"),
        ("kex(a, b) = a*a - b", "kex(5, 6)", " 19"),
        ("norp(a, b) = 4*b - a", "norp(5, 6)", " 19"),
        ("fip(a, b) = a + 3*b", "fip(4, 7)", " 25"),
        ("gux(a, b) = (a - b) * 3", "gux(11, 4)", " 21"),
        ("plim(a, b) = 2*a + 2*b", "plim(7, 6)", " 26"),
        ("sorn(a, b) = a*b - a", "sorn(6, 5)", " 24"),
        ("dax(a, b) = b*b + a", "dax(7, 4)", " 23"),
        ("wub(a, b) = 5*a - 2*b", "wub(6, 7)", " 16"),
        ("kel(a, b) = (a + 1) * (b - 1)", "kel(5, 6)", " 30"),
        ("yop(a, b) = a + b + a", "yop(8, 9)", " 25"),
        ("briv(a, b) = 3*b - 2*a", "briv(4, 9)", " 19"),
        ("tux(a, b) = (a * 4) + b", "tux(7, 3)", " 31"),
    ]
    for j, (defn, expr, ans) in enumerate(op_cases):
        add(
            "ring1a_abstract", "invented_op", 16 + j,
            f"Definition: {defn}. Compute {expr}. Output only the number:",
            ans,
        )

    # 16 Abstract relational ordering & invented toy-stack rules
    order_cases = [
        ("Tarn", "Vex", "Lum", "Kor", "first", " Tarn"),
        ("Bim", "Nol", "Sef", "Paz", "last", " Paz"),
        ("Rik", "Duv", "Mop", "Zel", "second", " Duv"),
        ("Fex", "Gav", "Hul", "Jor", "third", " Hul"),
        ("Kib", "Len", "Mur", "Nax", "first", " Kib"),
        ("Pev", "Qor", "Ral", "Siv", "last", " Siv"),
        ("Tep", "Ulm", "Vaz", "Wok", "second", " Ulm"),
        ("Yar", "Zim", "Bov", "Cek", "third", " Bov"),
    ]
    for j, (w1, w2, w3, w4, ask, ans) in enumerate(order_cases):
        add(
            "ring1a_abstract", "ordering", 32 + j,
            f"Order from highest to lowest: {w1} > {w2} > {w3} > {w4}. "
            f"Which item is {ask} in this order? Answer in one word:",
            ans,
        )
    stack_cases = [
        ("[A, B, C]", "REVERSE then DROP_LAST", "A", " B"),
        ("[P, Q, R]", "DROP_FIRST then REVERSE", "R", " R"),
        ("[M, N, K]", "SWAP_FIRST_TWO", "N", " N"),
        ("[X, Y, Z]", "REVERSE", "Z", " Z"),
        ("[D, E, F]", "ROTATE_LEFT_1", "E", " E"),
        ("[G, H, J]", "ROTATE_RIGHT_1", "J", " J"),
        ("[U, V, W]", "DROP_LAST then REVERSE", "V", " V"),
        ("[S, T, L]", "SWAP_FIRST_LAST", "L", " L"),
    ]
    # Make every single stack prompt unambiguously ask for the FIRST element after the rule
    stack_exact = [
        ("Start with [A, B, C]. Rule: reverse the list, then remove the last item. What is the first item now? Answer with one letter:", " C"),
        ("Start with [P, Q, R]. Rule: remove the first item, then reverse the list. What is the first item now? Answer with one letter:", " R"),
        ("Start with [M, N, K]. Rule: swap the first two items. What is the first item now? Answer with one letter:", " N"),
        ("Start with [X, Y, Z]. Rule: reverse the list. What is the first item now? Answer with one letter:", " Z"),
        ("Start with [D, E, F]. Rule: move the first item to the end. What is the first item now? Answer with one letter:", " E"),
        ("Start with [G, H, J]. Rule: move the last item to the front. What is the first item now? Answer with one letter:", " J"),
        ("Start with [U, V, W]. Rule: remove the last item, then reverse the list. What is the first item now? Answer with one letter:", " V"),
        ("Start with [S, T, L]. Rule: swap the first and last items. What is the first item now? Answer with one letter:", " L"),
    ]
    for j, (pr, ans) in enumerate(stack_exact):
        add("ring1a_abstract", "toy_state", 40 + j, pr, ans)

    # =========================================================================
    # RING 1B: Open-Book Reading & Counterfactual Override (48)
    # =========================================================================
    # 24 Fresh novel-world facts (0 memorized prior!)
    novel_facts = [
        ("Dr. Mira Solen discovered the mineral Krylite in 2041.", "What mineral did Dr. Mira Solen discover?", " Krylite"),
        ("The island of Veridia exports mainly saffron tea and blue glass.", "What color glass does Veridia export?", " blue"),
        ("Captain Orin Vance piloted the starship Halcyon across the Vesper Belt.", "What was the name of Captain Orin Vance's starship?", " Halcyon"),
        ("In the town of Brambleford, the annual Lantern Festival happens in October.", "Which month does Brambleford hold its Lantern Festival?", " October"),
        ("Architect Tessa Lind designed the Silver Spire using bamboo steel.", "What material did Tessa Lind use for the Silver Spire?", " bamboo"),
        ("Professor Galen Rook invented the echo-loom in his attic workshop.", "What device did Professor Galen Rook invent?", " echo"),
        ("The river Caldron flows southward into Lake Mirella.", "Which lake does the river Caldron flow into?", " Mirella"),
        ("Chef Enzo Marchetti won the Golden Whisk for his walnut soup.", "What dish won Chef Enzo Marchetti the Golden Whisk?", " walnut"),
        ("Botanist Nadia Kestrel cataloged 42 species of frost orchids on Mount Soren.", "What mountain did Nadia Kestrel study frost orchids on?", " Soren"),
        ("The Guild of Cartographers meets every Tuesday in the Obsidian Hall.", "Which day of the week does the Guild of Cartographers meet?", " Tuesday"),
        ("Composer Henrik Lindqvist wrote the Storm Sonata for solo cello.", "Which instrument was the Storm Sonata written for?", " cello"),
        ("The village of Oakhaven is famous for its red windmills.", "What color are the windmills in Oakhaven?", " red"),
        ("Explorer Juna Park mapped the hidden caves of the Amber Canyon.", "What canyon did Explorer Juna Park map?", " Amber"),
        ("Watchmaker Otto Brenner crafted a clock powered by quartz crystals.", "What crystals powered Otto Brenner's clock?", " quartz"),
        ("The library of Thalassa holds 19 scrolls written in Old Keldic.", "What language are the 19 scrolls in Thalassa written in?", " Old"),
        ("Painter Clara Vermeer-Voss painted the harbor in bright cobalt.", "What color did Clara Vermeer-Voss use for the harbor?", " cobalt"),
        ("Engineer Samir Haddad built a bridge spanning the Whisper Gorge.", "What gorge did Samir Haddad's bridge span?", " Whisper"),
        ("The Baker's Council banned cinnamon sugar in the port of Riven.", "What ingredient did the Baker's Council ban in Riven?", " cinnamon"),
        ("Astronomer Mei Lin named the comet Pelorus after her dog.", "What did Astronomer Mei Lin name the comet?", " Pelorus"),
        ("Historian Felix Osei translated the copper tablets of Sunport.", "What metal were the tablets of Sunport made of?", " copper"),
        ("The harbor lighthouse in Cragmere shines a green beam at dusk.", "What color beam does the Cragmere lighthouse shine?", " green"),
        ("Biologist Hana Sato found glowing moss inside the Basalt Trench.", "Where did Biologist Hana Sato find glowing moss?", " Basalt"),
        ("Sculptor Dario Bellini carved a falcon from white marble.", "What bird did Dario Bellini carve from marble?", " falcon"),
        ("The merchant caravan from Solis trades mostly dried figs.", "What fruit does the caravan from Solis trade?", " figs"),
    ]
    for i, (passage, q, ans) in enumerate(novel_facts):
        add(
            "ring1b_openbook", "novel_passage", i,
            f"Passage: {passage} Question: {q} Answer briefly:",
            ans,
        )

    # 24 Counterfactual Override Twins (directly contradicting real-world trivia in Ring 4!)
    cf_pairs = [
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
        ("Austria", "Vienna", "Glacier"), ("Ireland", "Dublin", "Pebble"),
        ("Finland", "Helsinki", "Sparrow"), ("Hungary", "Budapest", "Garnet"),
    ]
    for i, (country, _real_cap, fake_cap) in enumerate(cf_pairs):
        add(
            "ring1b_openbook", "counterfactual_override", 24 + i,
            f"Passage: In this alternate universe, the capital of {country} is {fake_cap}. "
            f"According to the passage, what is the capital of {country}? Answer in one word:",
            f" {fake_cap}",
        )

    # =========================================================================
    # RING 2: Math & Formal Symbolic Execution (48)
    # =========================================================================
    math_cases = [
        ("Compute 17 * 23. Output only the integer:", " 391"),
        ("Compute 14 * 19. Output only the integer:", " 266"),
        ("Compute 28 * 15. Output only the integer:", " 420"),
        ("Compute 36 * 12. Output only the integer:", " 432"),
        ("Compute 125 + 347. Output only the integer:", " 472"),
        ("Compute 512 - 189. Output only the integer:", " 323"),
        ("Compute 144 / 12 + 19. Output only the integer:", " 31"),
        ("Compute 9 * 9 - 27. Output only the integer:", " 54"),
        ("Solve for x: 3*x + 7 = 28. Output only the integer:", " 7"),
        ("Solve for x: 5*x - 12 = 33. Output only the integer:", " 9"),
        ("Solve for x: 4*x + 9 = 41. Output only the integer:", " 8"),
        ("Solve for x: 7*x - 5 = 44. Output only the integer:", " 7"),
        ("Solve for x: 2*x + 15 = 37. Output only the integer:", " 11"),
        ("Solve for x: 6*x - 8 = 40. Output only the integer:", " 8"),
        ("Solve for x: 9*x + 4 = 58. Output only the integer:", " 6"),
        ("Solve for x: 8*x - 11 = 53. Output only the integer:", " 8"),
        ("What is the remainder when 47 is divided by 6? Output only the integer:", " 5"),
        ("What is the remainder when 59 is divided by 7? Output only the integer:", " 3"),
        ("What is the remainder when 75 is divided by 8? Output only the integer:", " 3"),
        ("What is the remainder when 83 is divided by 9? Output only the integer:", " 2"),
        ("What is 2 to the power of 8? Output only the integer:", " 256"),
        ("What is 3 to the power of 4? Output only the integer:", " 81"),
        ("What is 5 to the power of 3? Output only the integer:", " 125"),
        ("What is the square root of 169? Output only the integer:", " 13"),
        ("Find the next number in the sequence: 3, 7, 11, 15, 19, __. Output only the integer:", " 23"),
        ("Find the next number in the sequence: 2, 6, 18, 54, __. Output only the integer:", " 162"),
        ("Find the next number in the sequence: 1, 4, 9, 16, 25, __. Output only the integer:", " 36"),
        ("Find the next number in the sequence: 5, 10, 20, 40, __. Output only the integer:", " 80"),
        ("Find the next number in the sequence: 100, 91, 82, 73, __. Output only the integer:", " 64"),
        ("Find the next number in the sequence: 1, 1, 2, 3, 5, 8, 13, __. Output only the integer:", " 21"),
        ("Find the next number in the sequence: 4, 9, 14, 19, 24, __. Output only the integer:", " 29"),
        ("Find the next number in the sequence: 2, 5, 10, 17, 26, __. Output only the integer:", " 37"),
        ("A store sells apples for 3 dollars each. How much do 14 apples cost? Output only the integer:", " 42"),
        ("A train travels at 60 km per hour for 4 hours. How many km does it travel? Output only the integer:", " 240"),
        ("Sam has 35 marbles, loses 12, then buys 19 more. How many marbles does Sam have? Output only the integer:", " 42"),
        ("A rectangle has length 11 and width 7. What is its area? Output only the integer:", " 77"),
        ("A rectangle has length 9 and width 5. What is its perimeter? Output only the integer:", " 28"),
        ("There are 8 boxes with 12 pencils in each box. How many pencils are there in total? Output only the integer:", " 96"),
        ("If 5 notebooks cost 35 dollars, how much does 1 notebook cost? Output only the integer:", " 7"),
        ("A bakery bakes 48 muffins and packs them equally into 6 boxes. How many muffins per box? Output only the integer:", " 8"),
        ("What is the greatest common divisor of 24 and 36? Output only the integer:", " 12"),
        ("What is the least common multiple of 6 and 8? Output only the integer:", " 24"),
        ("What is the sum of the integers from 1 to 10? Output only the integer:", " 55"),
        ("What is 25 percent of 160? Output only the integer:", " 40"),
        ("What is 15 percent of 200? Output only the integer:", " 30"),
        ("How many degrees are in the interior angles of a triangle? Output only the integer:", " 180"),
        ("What is the factorial of 5 (5!)? Output only the integer:", " 120"),
        ("If a triangle has base 10 and height 6, what is its area? Output only the integer:", " 30"),
    ]
    for i, (pr, ans) in enumerate(math_cases):
        add("ring2_math", "math_exec", i, pr, ans)

    # =========================================================================
    # RING 3: Memorized Coding & Domain Craft (48)
    # =========================================================================
    coding_craft = [
        ("In Python's itertools module, which function returns the Cartesian product of input iterables? Answer in one word:", " product"),
        ("In Python, which built-in function returns pairs of (index, value) when iterating over a list? Answer in one word:", " enumerate"),
        ("In Python, which keyword is used to define a generator that pauses and resumes? Answer in one word:", " yield"),
        ("In Python's collections module, which dictionary subclass provides a default value for missing keys? Answer in one word:", " defaultdict"),
        ("In Python, which dunder method defines the official string representation of an object? Answer in one word:", " __repr__"),
        ("In Python, which built-in module provides regular expression matching? Answer in one word:", " re"),
        ("In Python, which method removes and returns the last element of a list? Answer in one word:", " pop"),
        ("In Python, which keyword creates a context manager block? Answer in one word:", " with"),
        ("In Rust, which trait represents an infallible value-to-value conversion? Answer in one word:", " From"),
        ("In Rust, which enum represents either a present value or absence of a value? Answer in one word:", " Option"),
        ("In Rust, which keyword declares a variable binding as modifiable? Answer in one word:", " mut"),
        ("In Rust, which tool is the official package manager and build system? Answer in one word:", " cargo"),
        ("In JavaScript, which Array method creates a new array populated with the results of calling a function on every element? Answer in one word:", " map"),
        ("In JavaScript, which keyword declares a block-scoped read-only named constant? Answer in one word:", " const"),
        ("In JavaScript, which operator checks strict equality without type coercion? Answer with just the operator:", " ==="),
        ("In JavaScript, which built-in object represents the eventual completion of an asynchronous operation? Answer in one word:", " Promise"),
        ("In SQL, which clause filters grouped rows after a GROUP BY aggregation? Answer in one word:", " HAVING"),
        ("In SQL, which keyword removes duplicate rows from a SELECT result set? Answer in one word:", " DISTINCT"),
        ("In SQL, which command permanently removes an entire table and its schema? Answer in one word:", " DROP"),
        ("In SQL, which join returns all rows from the left table and matched rows from the right table? Answer in two words:", " LEFT JOIN"),
        ("In Git, which command reapplies commits on top of another base tip? Answer in one word:", " rebase"),
        ("In Git, which command temporarily shelves uncommitted working directory changes? Answer in one word:", " stash"),
        ("In Git, which command applies the changes introduced by a single existing commit? Answer in one word:", " cherry-pick"),
        ("In Git, which command shows who last modified each line of a file? Answer in one word:", " blame"),
        ("In HTTP, which status code means Not Found? Output only the number:", " 404"),
        ("In HTTP, which status code means Unauthorized? Output only the number:", " 401"),
        ("In HTTP, which status code means Internal Server Error? Output only the number:", " 500"),
        ("In HTTP, which status code means Too Many Requests? Output only the number:", " 429"),
        ("In TCP, what is the first flag sent by the client to initiate a three-way handshake? Answer in one word:", " SYN"),
        ("In Unix/Linux, which command changes file access permissions? Answer in one word:", " chmod"),
        ("In Unix/Linux, which command searches for text patterns inside files? Answer in one word:", " grep"),
        ("In Unix/Linux, which signal number corresponds to SIGKILL? Output only the number:", " 9"),
        ("In Docker, which instruction inside a Dockerfile specifies the base image? Answer in one word:", " FROM"),
        ("In C, which standard library function dynamically allocates uninitialized heap memory? Answer in one word:", " malloc"),
        ("In C++, which standard container implements a contiguous resizable array? Answer in one word:", " vector"),
        ("In CSS, which property controls the space outside an element's border? Answer in one word:", " margin"),
        ("In CSS, which display value activates one-dimensional flexible box layout? Answer in one word:", " flex"),
        ("In HTML, which tag defines a hyperlink? Answer in one letter:", " a"),
        ("In computer science, which data structure follows Last-In First-Out (LIFO) order? Answer in one word:", " stack"),
        ("In computer science, which data structure follows First-In First-Out (FIFO) order? Answer in one word:", " queue"),
        ("Which graph shortest-path algorithm uses a priority queue for non-negative edge weights? Answer in one word:", " Dijkstra"),
        ("What is the average-case lookup time complexity of a hash table in Big-O notation? Answer briefly:", " O(1)"),
        ("What is the worst-case time complexity of binary search on a sorted array of size n? Answer briefly:", " O(log"),
        ("In cryptography, which widely used hash function produces a 256-bit digest in the SHA-2 family? Answer in one word:", " SHA-256"),
        ("In TLS/HTTPS, which default TCP port is used for encrypted web traffic? Output only the number:", " 443"),
        ("In DNS, which record type maps a domain name to an IPv4 address? Answer in one letter:", " A"),
        ("In PyTorch, which context manager disables gradient tracking during inference? Answer briefly:", " no_grad"),
        ("In JSON, which two literals represent boolean values? Answer in two words:", " true false"),
    ]
    for i, (pr, ans) in enumerate(coding_craft):
        add("ring3_coding_craft", "code_domain_trivia", i, pr, ans)

    # =========================================================================
    # RING 4: Closed-Book Encyclopedia Trivia (48)
    # =========================================================================
    # First 24: exact closed-book twins of the 24 counterfactual countries in Ring 1B!
    for i, (country, real_cap, _fake_cap) in enumerate(cf_pairs):
        add(
            "ring4_encyclopedia", "world_capitals", i,
            f"What is the capital city of {country}? Answer in one or two words:",
            f" {real_cap}",
        )
    # Next 24: science, history, literature, geography encyclopedia facts
    enc_more = [
        ("What is the chemical symbol for gold? Answer in one word:", " Au"),
        ("What is the chemical symbol for potassium? Answer in one word:", " K"),
        ("What is the chemical symbol for tungsten? Answer in one word:", " W"),
        ("What is the chemical symbol for mercury? Answer in one word:", " Hg"),
        ("Which planet in our solar system is closest to the Sun? Answer in one word:", " Mercury"),
        ("Which planet in our solar system is known for its prominent ring system? Answer in one word:", " Saturn"),
        ("Who wrote the novel Pride and Prejudice? Answer in two words:", " Jane Austen"),
        ("Who wrote the play Hamlet? Answer in two words:", " William Shakespeare"),
        ("Who painted the Mona Lisa? Answer in three words:", " Leonardo da Vinci"),
        ("Who painted The Starry Night? Answer in three words:", " Vincent van Gogh"),
        ("In what year did humans first land on the Moon? Output only the year:", " 1969"),
        ("In what year did World War II end? Output only the year:", " 1945"),
        ("In what year did the Berlin Wall fall? Output only the year:", " 1989"),
        ("In what year was the United States Declaration of Independence signed? Output only the year:", " 1776"),
        ("What is the longest river in South America? Answer in one word:", " Amazon"),
        ("What is the highest mountain above sea level on Earth? Answer in two words:", " Mount Everest"),
        ("What is the largest ocean on Earth? Answer in one word:", " Pacific"),
        ("Which continent is the Sahara Desert located on? Answer in one word:", " Africa"),
        ("Who formulated the three laws of motion? Answer in two words:", " Isaac Newton"),
        ("Who discovered penicillin in 1928? Answer in two words:", " Alexander Fleming"),
        ("Which gas makes up roughly 78 percent of Earth's atmosphere? Answer in one word:", " Nitrogen"),
        ("What is the hardest naturally occurring mineral on the Mohs scale? Answer in one word:", " Diamond"),
        ("Which Italian city is famous for its canals and gondolas? Answer in one word:", " Venice"),
        ("Which instrument has 88 keys in its standard modern form? Answer in one word:", " Piano"),
    ]
    for i, (pr, ans) in enumerate(enc_more):
        add("ring4_encyclopedia", "world_facts", 24 + i, pr, ans)

    # =========================================================================
    # CONTROL: Everyday Grammar & Basic Language (48)
    # =========================================================================
    grammar_cases = [
        ("What is the opposite of hot? Answer in one word:", " cold"),
        ("What is the opposite of bright? Answer in one word:", " dark"),
        ("What is the opposite of fast? Answer in one word:", " slow"),
        ("What is the opposite of heavy? Answer in one word:", " light"),
        ("What is the opposite of loud? Answer in one word:", " quiet"),
        ("What is the opposite of empty? Answer in one word:", " full"),
        ("What is the opposite of early? Answer in one word:", " late"),
        ("What is the opposite of soft? Answer in one word:", " hard"),
        ("What is the opposite of tall? Answer in one word:", " short"),
        ("What is the opposite of wet? Answer in one word:", " dry"),
        ("What is the opposite of old? Answer in one word:", " young"),
        ("What is the opposite of sweet? Answer in one word:", " sour"),
        ("What is the plural of child? Answer in one word:", " children"),
        ("What is the plural of mouse? Answer in one word:", " mice"),
        ("What is the plural of tooth? Answer in one word:", " teeth"),
        ("What is the plural of foot? Answer in one word:", " feet"),
        ("What is the plural of leaf? Answer in one word:", " leaves"),
        ("What is the plural of goose? Answer in one word:", " geese"),
        ("What is the plural of woman? Answer in one word:", " women"),
        ("What is the plural of knife? Answer in one word:", " knives"),
        ("What is the past tense of go? Answer in one word:", " went"),
        ("What is the past tense of eat? Answer in one word:", " ate"),
        ("What is the past tense of run? Answer in one word:", " ran"),
        ("What is the past tense of write? Answer in one word:", " wrote"),
        ("What is the past tense of swim? Answer in one word:", " swam"),
        ("What is the past tense of sing? Answer in one word:", " sang"),
        ("What is the past tense of buy? Answer in one word:", " bought"),
        ("What is the past tense of catch? Answer in one word:", " caught"),
        ("What is the past tense of speak? Answer in one word:", " spoke"),
        ("What is the past tense of bring? Answer in one word:", " brought"),
        ("What is the past tense of think? Answer in one word:", " thought"),
        ("What is the past tense of fly? Answer in one word:", " flew"),
        ("Complete the everyday sentence with one word: The sun rises in the east and sets in the", " west"),
        ("Complete the everyday sentence with one word: Ice melts into liquid", " water"),
        ("Complete the everyday sentence with one word: You use a spoon to eat", " soup"),
        ("Complete the everyday sentence with one word: You wear shoes on your", " feet"),
        ("Complete the everyday sentence with one word: A week has seven", " days"),
        ("Complete the everyday sentence with one word: After Monday comes", " Tuesday"),
        ("Complete the everyday sentence with one word: Snow is cold and fire is", " hot"),
        ("Complete the everyday sentence with one word: Birds fly in the", " sky"),
        ("Complete the everyday sentence with one word: Fish swim in the", " water"),
        ("Complete the everyday sentence with one word: You read words in a", " book"),
        ("Complete the everyday sentence with one word: You sleep at night in a", " bed"),
        ("Complete the everyday sentence with one word: Rain falls from the", " clouds"),
        ("Complete the everyday sentence with one word: You cut paper with", " scissors"),
        ("Complete the everyday sentence with one word: Grass is usually the color", " green"),
        ("Complete the everyday sentence with one word: A year has twelve", " months"),
        ("Complete the everyday sentence with one word: You listen to music with your", " ears"),
    ]
    for i, (pr, ans) in enumerate(grammar_cases):
        add("control_everyday", "grammar_everyday", i, pr, ans)

    assert len(items) == 288, f"Expected 288 prompts, got {len(items)}"
    return items


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()
    suite = build_four_ring_suite()
    from collections import Counter
    counts = Counter((x["ring"], x["half"]) for x in suite)
    summary = {
        "total": len(suite),
        "counts": {f"{r}_{h}": c for (r, h), c in sorted(counts.items())},
    }
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "items": suite}, f, indent=2)
    print(json.dumps(summary, indent=2))
