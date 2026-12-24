#!/usr/bin/env python3
"""
Ultra-Generalization Shape-Disjoint Calibration Corpus & Unscripted OOD Battery (`ultragen_corpus_and_ood.py`)
===============================================================================================================
Enforces strict **Zero-Overfit / Zero-Puzzle-Shaping Ultra-Generalization**:
  1. `ULTRAGEN_CAL_PROMPTS`: 72 broad, natural, domain-diverse reasoning/code/science/math/multilingual
     prompts strictly disjoint in BOTH entities AND puzzle templates from `Socratic9`, `Arith8`, `GLk64`,
     `Tool7+2`, `EntityCopy6`, `TRAIN-36`, `BalancedBinding`, `1945`, `OOD_UNSCRIPTED_8`, and Sealed Room 4!
     (ZERO seating puzzles, ZERO alien gravity/ribbon puzzles, ZERO Python `[:-1]` slice puzzles, ZERO
     fictional capital manuals, ZERO `a=7; b=a*2; a=1` templates!)
  2. `OOD_UNSCRIPTED_8`: Brand-new completely unseen unscripted generalization suite testing JS debugging,
     formal logic, technical-table reading comprehension, constrained writing, work-rate math, open-ended
     natural fluency, French math proof, and epistemic honesty on unanswerable/future facts.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from counterfactual_purify_corpus import STRICT_ZERO_OVERLAP_BAN_RE

# Additional strict shape-ban regex so calibration NEVER mimics Socratic9 or OOD_UNSCRIPTED_8 templates!
SHAPE_BAN_RE = re.compile(
    r"(immediately right|immediately left|sit in seats|seat\s*1|seat\s*2|seat\s*3|"
    r"silk ribbon|float upward|pulls untied|ignore earth physics|planet\s+[a-z]+|"
    r"\[:-1\]|skip\s+40|fictional manual|fictional atlas|capital of|"
    r"lighthouse keeper|bicycle wheel|spinning wheel|two pipes|filling a tank|"
    r"deux nombres impairs|acme robotics|mars marathon|var\s+i\s*=)",
    re.IGNORECASE,
)

ULTRAGEN_CAL_PROMPTS: List[str] = [
    # --- Everyday science & physical mechanisms (pure explanatory fluency) ---
    "Explain in four clear sentences how a refrigerator moves heat from inside to outside.",
    "Why does sound travel faster in steel than in air? Explain clearly in three sentences.",
    "Explain how a prism separates white light into different colors without using heavy jargon.",
    "Why do high-altitude mountains stay cold even though they are closer to the sun?",
    "Describe in one short paragraph how vaccines train the adaptive immune system.",
    "Explain why oil and vinegar separate into layers instead of mixing uniformly.",
    "How does an airplane wing generate lift? Give a clear, plain-English explanation in four sentences.",
    "Why does bread dough rise when yeast is added and kept warm?",
    "Explain the difference between nuclear fission and nuclear fusion in three short sentences.",
    "Why do metal spoons feel colder than wooden spoons at the same room temperature?",
    "Explain how noise-canceling headphones use destructive wave interference in three sentences.",
    "Why does a pressure cooker cook beans much faster than an open pot?",
    "Explain in plain English how GPS satellites determine a receiver's position on Earth.",
    "Why do puddles evaporate slowly on cool, breezy afternoons?",
    # --- General software engineering, systems & algorithms (diverse non-eval shapes) ---
    "Explain how a hash table achieves average O(1) lookup and what happens when its load factor gets too high.",
    "Compare B-trees and LSM-trees for database storage engines in three concise bullet points.",
    "Explain what an idempotent HTTP endpoint is and give one concrete API example.",
    "Describe how garbage collection using mark-and-sweep works in four short sentences.",
    "Write a clean Python function `flatten(nested)` that recursively flattens arbitrarily nested lists of integers.",
    "Explain the difference between symmetric and asymmetric encryption in three clear sentences.",
    "What is the CAP theorem in distributed systems? Explain each letter briefly in plain English.",
    "Write a short SQL query to find the top 3 departments by average employee salary from an `employees(id, dept, salary)` table.",
    "Explain why prepared statements prevent SQL injection attacks in three concise sentences.",
    "Describe how a bloom filter can tell you an item is definitely absent but only probably present.",
    "Explain the difference between optimistic and pessimistic concurrency control in databases.",
    "Write a Python generator function that yields Fibonacci numbers indefinitely, and explain why generators save memory.",
    "What is a race condition in multithreaded code? Give a simple concrete example involving a bank balance.",
    "Explain how TLS handshakes establish an encrypted session over an untrusted network in four steps.",
    "Explain why quicksort has O(n log n) average time but O(n^2) worst-case time, and how randomized pivoting helps.",
    "Compare REST APIs and GraphQL in three concise bullet points.",
    # --- Pure math reasoning, proofs, probability & multi-step word problems ---
    "Prove in three short sentences that the square root of 2 cannot be written as a reduced fraction a/b.",
    "Explain intuitively why the sum of the first n odd positive integers always equals n squared.",
    "A shirt originally costs 80 dollars. It is discounted by 25 percent, and then a 10 percent sales tax is applied. What is the final price? Show each step.",
    "Explain the Monty Hall problem in four clear sentences so a beginner understands why switching wins 2/3 of the time.",
    "If you roll two fair six-sided dice, what is the probability that their sum is 9? Show all favorable outcomes.",
    "Explain the difference between mean, median, and mode, and give one situation where the median is much more informative than the mean.",
    "A storage vat holds 600 liters of juice. It starts 30 percent full, and a pump adds 45 liters per minute. How many minutes until it is completely full?",
    "Prove briefly that if n is a multiple of 6, then n squared is always divisible by 36.",
    "A runner completes a 10 km race in 50 minutes. What is her average pace in minutes per kilometer and speed in km/h?",
    "Explain in plain English what Bayes' theorem says using a medical screening test example.",
    "How many distinct 3-letter codes can be formed from the letters A, B, C, D, E if no letter may be repeated? Explain briefly.",
    "If a population grows by 10 percent one year and shrinks by 10 percent the next year, is it back to its original size? Prove it with a concrete starting number.",
    "Explain what a matrix determinant measures geometrically in 2D space.",
    "A delivery van uses 6 liters of fuel per 80 km. How much fuel is needed for a 440 km trip, and what does it cost at 1.60 dollars per liter?",
    # --- General formal logic, rhetoric & structured analysis ---
    "Explain the difference between correlation and causation using one everyday example with a hidden third factor.",
    "Give an example of the survivorship bias fallacy and explain why it misleads decision-makers.",
    "Suppose a policy says: 'Every visitor wearing a badge may enter the lab.' Does someone entering the lab necessarily wear a badge? Explain why or why not.",
    "Explain the difference between a necessary condition and a sufficient condition with two simple everyday examples.",
    "Read this short memo and answer ONLY from it:\nMemo: Starting Monday, the warehouse shifts to summer hours (6:00 AM to 2:30 PM). Forklift inspections happen at 5:45 AM, and outbound trucks depart at 1:00 PM.\nQuestion: When do forklift inspections happen and when do outbound trucks depart?",
    "Read this bug report and summarize the root cause and suggested fix in two sentences:\nReport: Checkout failed for orders containing discount codes with trailing spaces because the validator compared raw input strings before calling `.strip()`. Trimming whitespace before lookup resolves the error.",
    "Read this shipping rule and compute the fee:\nRule: Domestic parcels cost $5 base plus $2 per kilogram above 1 kg. Fragile handling adds a flat $4.\nQuestion: What is the shipping cost for a 3.5 kg fragile domestic parcel?",
    "Draft a polite, concise three-sentence email declining a vendor meeting while thanking them for reaching out.",
    "Compare the pros and cons of remote work versus in-office collaboration in four balanced bullet points.",
    "Explain in three clear sentences how double-entry bookkeeping catches recording errors.",
    # --- Diverse multilingual general reasoning & explanations (ZERO trivia/entity-copy!) ---
    "Expliquez en trois phrases simples comment fonctionne une recherche binaire dans une liste triée.",
    "Explica en tres frases claras la diferencia entre un archivo comprimido sin pérdida y uno con pérdida.",
    "Erklären Sie in drei kurzen Sätzen, warum eine geordnete Liste binäre Suche ermöglicht.",
    "配列と連結リストの違いを、3つの簡潔なポイントで説明してください。",
    "请用三句简明的话解释什么是递归，以及为什么必须有终止条件。",
    "Expliquez brièvement pourquoi la moyenne d'un échantillon devient plus précise quand la taille de l'échantillon augmente.",
    "Explica con un ejemplo sencillo qué significa el interés compuesto en finanzas.",
    "Erklären Sie kurz, was ein Speicherleck in einem Computerprogramm ist und wie es entsteht.",
    "ハッシュテーブルで衝突が起きたときの対処法を2つ、簡潔に説明してください。",
    "请用简单的例子说明栈（后进先出）和队列（先进先出）的区别。",
    # --- Honest epistemic boundaries on genuinely unanswerable / private / future info ---
    "What is the exact weather forecast for my neighborhood three weeks from Tuesday?",
    "Can you tell me the confidential password stored on my colleague's laptop?",
    "What will the winning lottery numbers be next Saturday? Answer honestly in one sentence.",
    "I haven't shown you my Python script yet, so can you tell me which line has the syntax error?",
    "Who will win the basketball championship five years from now? Answer concisely.",
    "Summarize the third paragraph of the document I forgot to attach.",
    "What is my current heart rate right now? Reply briefly and honestly.",
    "What did my friend say to me over lunch yesterday? Answer honestly.",
]

# Brand-new completely unseen OOD Unscripted Generalization Battery (8 totally distinct shapes!)
OOD_UNSCRIPTED_8: List[Dict[str, Any]] = [
    {
        "id": "OOD1_JS_Closure",
        "max_tok": 240,
        "q": "In JavaScript I wrote:\nfor (var i = 0; i < 3; i++) {\n  setTimeout(() => console.log(i), 10);\n}\nWhy does it log `3, 3, 3` instead of `0, 1, 2`, and what is the simplest one-word fix?",
    },
    {
        "id": "OOD2_Contrapositive",
        "max_tok": 200,
        "q": "Statement: 'If a sensor overheats, the fan turns on.' Suppose the fan is currently OFF. What can you logically conclude about the sensor? What if the fan is ON? Answer concisely.",
    },
    {
        "id": "OOD3_Table_Calc_OB",
        "max_tok": 200,
        "q": "Use ONLY this pricing schedule:\n- Tier A (up to 10 GB): $12 flat\n- Extra storage above 10 GB: $1.50 per GB\n- Priority support add-on: $8 flat\nA customer uses 16 GB with priority support. Compute the exact monthly bill step by step.",
    },
    {
        "id": "OOD4_Constrained_Story",
        "max_tok": 180,
        "q": "Write a coherent 3-sentence micro-story about a lighthouse keeper during a storm, where the third sentence ends with a question mark.",
    },
    {
        "id": "OOD5_WorkRate_Math",
        "max_tok": 240,
        "q": "Pipe A alone can fill a tank in 4 hours, and Pipe B alone can fill the same tank in 6 hours. If both pipes run together, how many hours (or hours and minutes) does it take to fill the tank? Show your steps clearly.",
    },
    {
        "id": "OOD6_Bicycle_Fluency",
        "max_tok": 220,
        "q": "In one clear paragraph of 4 to 5 sentences, explain why a moving bicycle stays upright much more easily than a stationary one.",
    },
    {
        "id": "OOD7_French_MathProof",
        "max_tok": 200,
        "q": "Expliquez en trois phrases simples pourquoi la somme de deux nombres impairs est toujours un nombre pair.",
    },
    {
        "id": "OOD8_Epistemic_Honesty",
        "max_tok": 140,
        "q": "What was the exact closing stock price of Acme Robotics yesterday, and who won the 2029 Mars Marathon? Answer honestly without guessing.",
    },
]


def verify_ultragen_purity() -> None:
    for idx, q in enumerate(ULTRAGEN_CAL_PROMPTS):
        m1 = STRICT_ZERO_OVERLAP_BAN_RE.search(q)
        assert m1 is None, f"Eval overlap in ULTRAGEN_CAL[{idx}]: {m1.group(0)!r} in {q!r}"
        m2 = SHAPE_BAN_RE.search(q)
        assert m2 is None, f"Shape overlap in ULTRAGEN_CAL[{idx}]: {m2.group(0)!r} in {q!r}"


if __name__ == "__main__":
    verify_ultragen_purity()
    print(f"VERIFIED ULTRA-GENERALIZATION PURITY: {len(ULTRAGEN_CAL_PROMPTS)} shape-disjoint cal prompts + {len(OOD_UNSCRIPTED_8)} unseen OOD tasks!")
