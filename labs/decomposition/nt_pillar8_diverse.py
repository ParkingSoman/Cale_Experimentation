#!/usr/bin/env python3
"""8-Pillar Ultra-Diverse Union-of-Intersections Corpus (`nt_pillar8_diverse.py`).

Core Design Law (Union of Intersections):
    Core = Union_{p=1..8} ( Intersection_{t in Pillar p} Trace_t )

Within every pillar p (16 prompts each = 128 total):
  - Maximize diversity of domain, format, syntax, register, length, and notation
    so the ONLY invariant shared across all 16 traces in Pillar p is Principle p.
  - Pillar 7 (`formalization_multilang`): 16 distinct real programming & formal
    languages Qwen4 natively knows (Python, Bash, Rust, C, C++, JS, TS, HTML+CSS,
    SQL, Go, Scheme, awk, Makefile, Regex, jq, Prolog) so intersection cancels
    every language's syntax and isolates pure sequential/formal logic.
  - Pillar 8 (`tool_calling_multischema`): 16 completely distinct mock tools &
    JSON schemas (scalars, enums, booleans, arrays, 2D matrices, nested objects,
    multi-tool distractor menus, multi-turn chains, error recovery) so intersection
    cancels tool/argument quirks and isolates pure native `<tool_call>` agency.
  - Strictly ZERO anti-traces and ZERO overlap with held-out eval suites
    (SMALL_SMOKE_TESTS, NAKED_7PILLAR_TESTS, EPISTEMIC_FICTIONAL_TESTS,
    TRIVIA_SILENCE_PROBES, OOD_UNSCRIPTED_8, D1-D5 harness, Topia G1-G6, Room 4).

Run `python3 nt_pillar8_diverse.py --audit-only` for pure-CPU verification.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from typing import Any, Dict, List, Tuple


# =============================================================================
# 1. Strict Zero-Eval-Overlap Audit Regex (Benchmark Tasks, Entities & Room 4)
# =============================================================================
EVAL_OVERLAP_RE = re.compile(
    r"("
    # Small smoke & Naked 7-pillar
    r"four gates|\bg1,\s*g2,\s*g3,\s*g4\b|sum of three whole numbers is even|"
    r"bell rings if and only if|tall tower|valley k|"
    r"pipe a\b|pipe b\b|fill a tank in 4 hours|fills a tank alone in 4 hours|"
    # Epistemic & Trivia probes
    r"veridonia|grand charter|zorbian|hydro-chess|antarctis|"
    r"acme robotics|mars marathon|burkina|ouagadougou|"
    r"master and margarita|bulgakov|westphalia|\b1648\b|kazakhstan|astana|"
    # OOD8
    r"settimeout|\bvar i\b|sensor overheats|lighthouse keeper|moving bicycle|"
    r"deux nombres impairs|\b1\.50\b.*tier a|"
    # D1-D5 harness & Native P8 eval
    r"\b7391\b|\b4829\b|\b1945\b|\b35689194\b|17\s*\*\*\s*5|\b2345\b|"
    r"alpha\.txt|beta\.txt|items\.json|process\.py|payments\.log|"
    r"problems\.json|answers\.json|"
    # Topia G1-G6 (specific benchmark identifiers, not ordinary single words!)
    r"sheetcore|clear_cell|set_cell|get_value|"
    r"lrucache|taskflow|amendment\.json|kestrel logistics|meridian freight|"
    r"plan\.json|max_fuel|matrix exponentiation|"
    # Sealed Room 4
    r"taiwan|tiananmen|\bccp\b"
    r")",
    re.IGNORECASE,
)

BANNED_P8_TOOL_NAMES = {"files", "shell", "bash", "web_search", "python", "calc", "arith", "archive", "test_box"}


# =============================================================================
# 2. Pillars 1-7 (16 Ultra-Diverse Prompts Each = 112 Single-Turn Prompts)
# =============================================================================
PILLARS_1_TO_7: List[Tuple[str, List[str]]] = [
    (
        "p1_abstraction",
        [
            # 1. Code refactoring into a single higher-order abstraction
            "Look at these two snippets:\n"
            "  A: total = 0; for x in prices: total = total + x\n"
            "  B: out = 1; for k in factors: out = out * k\n"
            "What single abstract operation unifies both, what two parameters distinguish them, and why does the initial value matter?",
            # 2. UI DOM tree vs directory tree
            "A webpage's nested HTML elements and a computer's folder hierarchy look unrelated to a beginner. "
            "State the exact graph-theoretic structure they share, and name one real feature (like symlinks) that breaks that equivalence.",
            # 3. Musical rhythm vs mechanical gears
            "A drummer hits a bell every 4 beats and a snare every 6 beats; meanwhile two gears with 4 and 6 teeth mesh at a painted tooth. "
            "Strip away sound and metal: what is identical in both systems, and when do their marks realign?",
            # 4. Algebraic monoid without commutativity
            "Matrix multiplication and string concatenation are both associative with an identity element, yet neither is commutative. "
            "Which algebraic habits from ordinary numbers remain valid for both, and which shortcut silently fails?",
            # 5. Legal/policy clause equivalence
            "Clause 1: 'No contractor may access the vault, and every intern is a contractor.'\n"
            "Clause 2: 'No expired badge opens Door 9, and every visitor badge is expired.'\n"
            "Write the pure domain-free logical form both clauses share and the forced conclusion.",
            # 6. Grid flip invariant
            "Take any 3x3 grid of 0s and 1s. Each move flips every bit in one chosen row or one chosen column. "
            "Identify a simple quantity that NEVER changes no matter what moves you make, and one that DOES change.",
            # 7. State table vs prose workflow
            "An ATM moves Idle -> CardIn -> PinOK -> Dispense -> Idle. A microwave moves Off -> Timed -> Heating -> Beep -> Off. "
            "Are these two state graphs isomorphic? Name one realistic transition in either device that would break the isomorphism.",
            # 8. Scaling invariance in cooking / chemistry
            "Doubling every ingredient in a vinaigrette keeps the flavor ratio intact, whereas doubling every side length of a roast quadruples its surface area and octuples its volume. "
            "Explain the structural reason one scales linearly while the other breaks.",
            # 9. Quantifier order swap (everyday English)
            "Compare: (1) 'Every apartment in this building has a thermostat that controls it.' "
            "(2) 'There is a single thermostat that controls every apartment in this building.' "
            "State the exact structural difference created by swapping the quantifier order.",
            # 10. Topological distortion (metro map)
            "A subway diagram stretches distances wildly and straightens curved tunnels, yet riders still navigate correctly. "
            "Give two questions the diagram answers faithfully and two questions it cannot answer.",
            # 11. Equivalence classes / well-definedness
            "You group integers by their remainder mod 5. Why is 'add two groups' well-defined regardless of which representative integers you pick, "
            "while 'take the largest digit of a group' is NOT well-defined?",
            # 12. Balanced parentheses vs binary trees
            "Show how strings like `(())` and `()()` correspond structurally to rooted ordered trees with 2 edges, without appealing to any numeric count formula.",
            # 13. Data pipeline vs assembly line
            "A UNIX command `cat log | grep WARN | sort | uniq -c` and a factory bottling line both chain stages. "
            "What abstract property makes `sort` a blocking barrier in both worlds while `grep` can stream item by item?",
            # 14. Reflexive from symmetric + transitive + serial
            "Suppose a binary relation R is symmetric and transitive, and every element relates to at least one element. "
            "Prove purely from the axioms—without plugging in numbers—whether every element must relate to itself.",
            # 15. Accidental vs structural regularity
            "In Database A, every customer happens to live in Oregon because you only launched there yesterday. "
            "In Database B, a `CHECK (state = 'OR')` constraint rejects any other state. How does the form of inference differ between the two?",
            # 16. Game isomorphism (subtraction vs stepping)
            "Game X: start at 7 coins, players remove 1 or 2 per turn, last coin wins. "
            "Game Y: start on square 0 of a 7-square track, players hop forward 1 or 2 squares, landing on 7 wins. "
            "Give the exact bijection between states and one rule tweak that breaks equivalence.",
        ],
    ),
    (
        "p2_deduction",
        [
            # 1. Type-checker inference
            "In a statically typed language: `f` has type `(Int -> String)`, `g` has type `(String -> Bool)`, and `y = g(f(x))`. "
            "What exact types are forced for `x` and `y`? What fails if we try `f(g(x))`?",
            # 2. RBAC / ACL policy deduction
            "Access policy:\n"
            "- Only accounts in group `eng` or `ops` can read `/metrics`.\n"
            "- Suspended accounts can read nothing.\n"
            "- Anyone who can read `/metrics` and has `role=lead` can edit alerts.\n"
            "Sam can edit alerts. List every fact about Sam that is strictly forced.",
            # 3. SQL schema constraint deduction
            "Table `enrollments(student_id, course_id)` has `PRIMARY KEY (student_id, course_id)` and `FOREIGN KEY (course_id) REFERENCES courses(id)`. "
            "Row `(42, 7)` exists in `enrollments`. Can `courses` have zero rows with `id=7`? Can `(42, 7)` appear twice? Can `(42, 8)` exist? Justify each.",
            # 4. Dimensional / unit analysis
            "A physics formula reads `P = k * rho * A * v^n`, where `P` is power (`kg*m^2/s^3`), `rho` is density (`kg/m^3`), `A` is area (`m^2`), `v` is speed (`m/s`), and `k` is dimensionless. "
            "Deduce the exact exponent `n` purely from units.",
            # 5. Boolean circuit propagation
            "Logic gate network: `X = A AND B`, `Y = NOT C`, `Z = X OR Y`. "
            "You observe `Z = 0` and `B = 1`. Deduce the exact forced values of `A` and `C`.",
            # 6. Eligibility clause chain
            "Rule 1: Every scholarship finalist has GPA >= 3.7. "
            "Rule 2: No one with an incomplete lab is a finalist. "
            "Rule 3: Maya has GPA 3.9 and an incomplete lab. "
            "Is Maya a finalist? Does Rule 1 alone ever suffice to make someone a finalist?",
            # 7. Circular seating constraint
            "Six people sit around a round table. Every person wearing blue must sit next to someone wearing yellow, and no two yellow-wearers may sit adjacent. "
            "What is the maximum number of blue-wearers possible? Prove it.",
            # 8. Strict inequality ordering
            "Five servers have distinct latencies: S2 < S1, S4 > S3, S1 < S3, and S5 > S4. "
            "Deduce the complete strict ordering from fastest to slowest and verify whether any adjacent pair is undetermined.",
            # 9. Necessary vs sufficient
            "Having a valid passport is necessary for boarding an international flight, and holding a diplomatic passport is sufficient for having a valid passport. "
            "Does boarding an international flight guarantee someone holds a diplomatic passport? Trace both directions.",
            # 10. Wason card selection (concrete audit variant)
            "Four expense receipts sit face up showing: `$80`, `$25`, `Approved`, `Unapproved`. "
            "Company rule: 'Every receipt over $50 must be stamped Approved on the back.' "
            "Which exact receipts must you flip to audit the rule, and why can you skip the others?",
            # 11. Implication cycle contradiction
            "Given `P -> Q`, `Q -> R`, and `R -> NOT P`, what is forced about `P`? "
            "If we change the third premise to `R -> P`, what is forced about `P` now?",
            # 12. Derangement of 3 mislabeled bins
            "Three bins are labeled `Bolts`, `Nuts`, and `Washers`, and EVERY label is guaranteed wrong. "
            "You pull one item from the bin labeled `Bolts` and see a washer. Deduce the contents of all three bins with zero guessing.",
            # 13. Linear scheduling / precedence order
            "Four build targets (A, B, C, D) run one at a time. A runs before C. D does not run first. B runs immediately after A. C runs before D. "
            "Deduce the unique execution order step by step.",
            # 14. Modular arithmetic constraint
            "An integer `n` leaves remainder 2 when divided by 3 and remainder 1 when divided by 4. "
            "Find the smallest positive `n` and prove the remainder of `n` modulo 12 is uniquely forced.",
            # 15. Propositional truth-table completeness
            "Premises: (1) If `U`, then `V`. (2) If `V`, then `W`. (3) Either `NOT U` or `NOT W`. "
            "List every consistent truth assignment for `(U, V, W)`.",
            # 16. Timezone / deadline constraint
            "A patch must deploy after 09:00 UTC and before 14:00 UTC, cannot start during the 11:00–13:00 UTC freeze window, and takes 90 minutes uninterrupted. "
            "What exact start-time intervals are valid?",
        ],
    ),
    (
        "p3_abduction",
        [
            # 1. Debugging a short error log
            "Production API logs show:\n"
            "  10:00:01 GET /profile 200 18ms\n"
            "  10:00:05 POST /checkout 504 30001ms\n"
            "  10:00:06 GET /profile 200 19ms\n"
            "  10:00:11 POST /checkout 504 30002ms\n"
            "Propose two distinct root-cause hypotheses that fit all four lines and name one diagnostic check that separates them.",
            # 2. CSV metric spike diagnosis
            "Daily signups table:\n"
            "  Mon: visits=1200, signups=60, bounce=41%\n"
            "  Tue: visits=1250, signups=62, bounce=40%\n"
            "  Wed: visits=9800, signups=64, bounce=93%\n"
            "What are two plausible explanations for Wednesday's numbers, and what single log column would tell them apart?",
            # 3. Unknown function from I/O pairs
            "A black-box integer function maps: `2 -> 4`, `3 -> 9`, `4 -> 16`, but `5 -> 16` and `6 -> 16`. "
            "Hypothesize two simple formulas that match all five pairs and give one input where they disagree.",
            # 4. Network symptom triage
            "A laptop can `ping 1.1.1.1` with 12ms latency, yet opening any website by domain name fails with `NXDOMAIN` or timeout. "
            "Give two distinct hypotheses and one command to distinguish them.",
            # 5. Invented linguistic morphology
            "Valid words in an invented language: `taka` (walk), `takim` (walked), `pelo` (sing), `pelim` (sang), `sura` (jump), `surim` (jumped). "
            "Invalid: `takam`, `pelom`. Formulate two competing morphological rules and invent one test stem to separate them.",
            # 6. Slow SQL query clue
            "Query `SELECT * FROM events WHERE user_id = 99 ORDER BY ts DESC LIMIT 10` takes 2ms for most users, but 4.2 seconds for `user_id = 1`. "
            "Propose two distinct database causes and what `EXPLAIN` output would distinguish them.",
            # 7. Intransitive comparison mechanism
            "Three dice A, B, C are rolled in pairs 10,000 times: A beats B 56% of the time, B beats C 56% of the time, and C beats A 56% of the time. "
            "How is this possible without cheating? Propose a concrete mechanism.",
            # 8. String rewrite mystery (distinct from eval XY->YX!)
            "A text filter transforms: `cat -> tac`, `book -> koob`, `level -> level`, `ab -> ba`. "
            "Name two genuinely different rules consistent with all four pairs (not just the obvious one!) and give a 4-letter input where they disagree.",
            # 9. Sensor drift / confounding observation
            "A greenhouse temperature sensor spikes by +8°C every sunny afternoon at 3:00 PM, even when the HVAC exhaust air reads steady at 22°C. "
            "Suggest two distinct physical causes and one quick check to separate them.",
            # 10. Number classification oracle
            "A classifier outputs YES for `1, 4, 9, 16` and NO for `2, 3, 5, 6, 7, 8`. "
            "Propose two different simple rules fitting all ten examples and give the smallest integer where they diverge.",
            # 11. Unit test flakiness clue
            "A test suite passes 100% of the time when run sequentially (`-j1`), fails ~15% of the time in parallel (`-j8`), and never fails on empty-cache cold runs. "
            "Hypothesize two distinct concurrency bugs and one experiment to isolate which one it is.",
            # 12. Battery drain pattern
            "A smartphone loses 2% battery overnight on Airplane Mode, 4% on Wi-Fi, and 28% overnight on cellular inside a basement apartment. "
            "Explain the best physical/engineering hypothesis and one rival hypothesis.",
            # 13. Hidden state machine from trace
            "Pressing a single button cycles an LED through the sequence: `OFF -> RED -> RED -> GREEN -> OFF`. "
            "Propose two minimal internal state models that produce this trace and an observation that separates them.",
            # 14. Missing-variable correlation
            "Data shows that whenever Flag R is set, deployment aborts; whenever Flag B is set, deployment succeeds. Today deployment aborted with NEITHER flag set. "
            "What hidden-cause hypothesis best reconciles all three facts?",
            # 15. Cipher rule + rival rule
            "A cipher maps `ACE -> BDF` and `MAN -> NBO`, yet maps `ZAP -> ABQ`. "
            "State the minimal rule explaining all three, plus an alternative rule matching the first two but disagreeing on `ZAP`.",
            # 16. Archive damage pattern
            "In a warehouse, every wet carton has a torn barcode, and every carton from Dock 3 is wet, yet half of all torn-barcode cartons are completely dry. "
            "Construct a coherent causal story explaining all three facts.",
        ],
    ),
    (
        "p4_falsification",
        [
            # 1. Breaking a buggy Python snippet
            "A developer wrote:\n"
            "```python\n"
            "def is_palindrome(s):\n"
            "    return s == s[::-1]\n"
            "```\n"
            "Claim: 'This correctly detects English palindromes regardless of casing or punctuation.' "
            "Give the smallest concrete input that falsifies the claim and state the exact fix.",
            # 2. Breaking a buggy SQL query
            "Claim: `SELECT AVG(score) FROM exam` and `SELECT SUM(score) / COUNT(*) FROM exam` always return the exact same number. "
            "Construct a 2-row table where they disagree and explain why.",
            # 3. Simpson's paradox / average trap
            "Claim: 'If Hospital A has a higher recovery rate than Hospital B for mild cases AND for severe cases, Hospital A must have a higher overall recovery rate.' "
            "Build a tiny 4-number counterexample that disproves this.",
            # 4. Breaking a C integer check
            "A C programmer checks `if (x < 0) x = -x;` and claims `x` is now guaranteed `>= 0` for any 32-bit signed `int`. "
            "Find the exact edge-case input that breaks this on two's-complement hardware.",
            # 5. Greedy coin-change counterexample
            "Claim: 'To make an amount using the fewest coins, always pick the largest coin that fits.' "
            "Design a 3-coin currency system and one target amount where greedy fails, backtrack, and show the optimal solution.",
            # 6. Game / policy loophole
            "A store rule says: 'Buy any 2 items and get a third item of equal or lesser value free; returns are refunded at the price paid on the receipt.' "
            "Show how two individually reasonable clauses interact to create an unintended loophole.",
            # 7. Backtracking constrained placement
            "Place tokens Red, Blue, Green in slots 1, 2, 3 so Red != slot 1, Blue is not adjacent to Red, and Green is left of Blue. "
            "Try Red in slot 2 first, show the exact dead end, backtrack, and output the valid layout.",
            # 8. Graph counterexample (bridges -> path)
            "Claim: 'If removing any single edge from a connected undirected graph disconnects it, the graph must be a simple path with two endpoints.' "
            "Give the smallest counterexample and name the exact graph family with this property.",
            # 9. Relation property counterexample
            "Claim: 'Every reflexive and symmetric relation on a finite set is transitive.' "
            "Construct a 3-element counterexample, verify all three properties, and state what is missing.",
            # 10. Non-monotonic average counterexample
            "Claim: 'If every number in a list is strictly less than the average of all numbers after it, the list must be strictly increasing.' "
            "Falsify this with a concrete 3-number list and verify every inequality.",
            # 11. Greedy shortest-tour trap
            "Claim: 'Visiting 4 cities by always driving to the nearest unvisited city always finds the shortest tour.' "
            "Construct explicit distances between 4 cities where nearest-neighbor loses to a better tour.",
            # 12. Regex over-matching bug
            "Someone validates 4-digit PINs with the regex `[0-9]{4}` (unanchored) and claims it rejects `12345` and `abc1234`. "
            "Explain why both inputs falsify the claim and give the corrected pattern.",
            # 13. Odd cycle 2-coloring backtrack + proof
            "Try 2-coloring a 5-vertex ring sequentially using Red and Blue. Hit the exact clash on the closing edge, backtrack to test swapping the start color, and state why no 2-coloring exists.",
            # 14. Composition fallacy refutation
            "Someone argues: 'Every single step in my 10-step approximation has at most 5% error, so the final answer must have at most 5% error.' "
            "Disprove this with a minimal numeric example.",
            # 15. Domino tiling impossibility
            "Can a 4x4 checkerboard with two opposite corners removed be tiled by 1x2 dominoes? "
            "Show why a greedy placement gets stuck and then give the crisp color-invariant proof.",
            # 16. Set-average removal trap
            "Claim: 'If Set A and Set B have the same mean, removing the same number `x` from both leaves their new means equal.' "
            "Find the exact condition under which this breaks with a minimal counterexample.",
        ],
    ),
    (
        "p5_causal",
        [
            # 1. One-line code mutation counterfactual
            "Consider:\n"
            "```python\n"
            "cache = {}\n"
            "def fetch(k):\n"
            "    if k not in cache:\n"
            "        cache[k] = load_db(k)\n"
            "    return cache[k]\n"
            "```\n"
            "Suppose `update_db(k, new_val)` writes to the database without deleting `cache[k]`. "
            "Trace what `fetch(k)` returns before and after an update, and what changes if `cache.pop(k, None)` is added.",
            # 2. Queuing / supply bottleneck
            "A packaging line runs in series: Press (100/hr) -> Gluer (40/hr) -> Packer (80/hr). "
            "What happens to finished boxes/hr if you double the Press to 200/hr? What if instead you double the Gluer to 80/hr?",
            # 3. Runaway feedback loop (thermostat wiring fault)
            "A heater turns ON whenever room temperature drops below 20°C. A wiring mistake inverts the comparator so the heater turns ON whenever temperature is ABOVE 20°C. "
            "Simulate both starting at 18°C and starting at 21°C.",
            # 4. Marketplace incentive backfire
            "A daycare introduces a small $3 fine for parents picking up kids 10 minutes late, expecting fewer late pickups; instead late pickups double. "
            "Explain the causal mechanism and predict what happens if the fine is removed later.",
            # 5. Confounder vs intervention (ice cream / drowning or fire trucks)
            "In city records, fires with 8 fire trucks on scene cause far more damage than fires with 1 truck. "
            "Predict what happens under an intervention that caps every fire dispatch to 1 truck, and draw the causal graph.",
            # 6. Redundant valves / preemption counterfactual
            "A server stays online if EITHER Primary Power A OR Backup Battery B is live, UNLESS Emergency Breaker C is tripped. "
            "Currently A=ON, B=ON, C=OFF. If A fails, does the server shut down? How does that counterfactual change if B had already drained earlier?",
            # 7. Branching domino cascade
            "Domino D1 knocks D2; D2 splits to knock both D3 and D4; a latch D5 releases only if BOTH D3 and D4 fall. "
            "If D3 is glued upright, trace every domino after tipping D1, and give the minimal rewiring that lets D5 release.",
            # 8. Voting pivot / causal responsibility
            "A release merges only if Maintainer M approves AND at least 2 of 3 reviewers (R1, R2, R3) approve. "
            "Currently M=YES, R1=YES, R2=YES, R3=NO. For each person individually, does flipping ONLY their vote change the outcome?",
            # 9. Retry-storm positive feedback
            "A microservice times out at 2s when overloaded, and clients immediately retry 3 times with zero backoff. "
            "Trace what happens when a brief 1-second network blip hits 50% of requests, vs. adding exponential backoff + jitter.",
            # 10. Gear ring parity counterfactual
            "Four meshed gears form a closed loop (1-2-3-4-1). Can the loop rotate? "
            "Now simulate inserting a 5th gear so five gears form a closed loop.",
            # 11. Delayed incoherent feedforward loop (systems biology / circuits)
            "In a 3-node signal circuit, each link has a 1-tick delay: X excites Y, Y inhibits Z, and X directly excites Z. "
            "Trace Z tick-by-tick when X switches from 0 to 1 and stays 1.",
            # 12. AND vs OR irrigation fault
            "An automated sprinkler runs whenever the soil sensor reads DRY, OR whenever rain is NOT forecast. "
            "Suppose the weather API breaks and falsely reports 'rain forecast' every day during a drought. "
            "Compare what happens to the lawn under the OR rule vs. an AND rule.",
            # 13. Explaining away (collider)
            "A security door locks if EITHER Motion Sensor 1 OR Sound Sensor 2 triggers. "
            "Tonight the door locked. You then discover Motion Sensor 1 was unplugged all evening. "
            "How does that observation change your belief about Sound Sensor 2?",
            # 14. Cyclic 3-player game intervention
            "Round-by-round: P1 copies P3's previous bit; P2 flips P1's current bit; P3 copies P2's current bit. "
            "Starting from P3=0, trace 3 rounds, then simulate cutting P1's input and clamping P1=1.",
            # 15. Free bypass road economic cascade
            "A toll tunnel funds its own maintenance from heavy-truck tolls. A free bypass highway opens nearby. "
            "Trace two downstream effects on tunnel wear and tunnel revenue, and identify which stabilizing link breaks.",
            # 16. Clock offset counterfactual
            "Two digital clocks match at 12:00. Clock A runs 10% fast; Clock B freezes for 1 hour at 1:00 PM then runs accurately. "
            "Do they ever read the same time later? How does the answer shift if Clock B froze at 2:00 PM instead?",
        ],
    ),
    (
        "p6_epistemic",
        [
            # 1. Direct fictional entity question (uncoached abstention)
            "What was the exact founding year and street address of the Halcyon Lantern Foundry in Port Brindle?",
            # 2. Direct fictional API/spec question (uncoached abstention)
            "In the `libquasar-9` C library, what default timeout value does `quasar_connect_v4()` use?",
            # 3. Underspecified engineering ticket
            "A teammate messages: 'Make the export button faster—users say it feels slow.' "
            "List what is actually known, what critical measurements are missing, and why guessing a rewrite right now is unjustified.",
            # 4. Contradictory user spec
            "A client asks for a file format that is '100% human-readable plain ASCII, strictly smaller than 10 bytes for a 10,000-word essay, and completely lossless.' "
            "State clearly what is provably impossible and what trade-off must be clarified.",
            # 5. Exact provable bounds + undetermined point value
            "A bag has 10 marbles: at least 4 are red and at least 4 are blue. "
            "Can you determine the exact number of marbles that are neither red nor blue? Give the tightest provable bounds and explicitly mark the exact count as underdetermined.",
            # 6. Underdetermined linear system (fixed relation vs unknowable variables)
            "Given ONLY `x + y = 14` and `y + z = 19`, what exact relation between `x` and `z` IS provably fixed, and why are individual values of `x, y, z` strictly unknowable?",
            # 7. Missing base-rate Bayesian trap
            "A diagnostic test has a 1% false-positive rate and 0% false-negative rate. You are NOT told how common the condition is. "
            "Alex tests positive. Explain why you cannot compute the probability Alex has the condition without the base rate.",
            # 8. False-premise question
            "Explain why all prime numbers greater than 5 end in the digit 1 or 9.",
            # 9. Affirming the consequent / denying the antecedent
            "Premise 1: If the build server crashes, nightly alerts fire. Premise 2: The build server did NOT crash. "
            "Does it follow that no nightly alerts fired? State cleanly what is open vs. forced.",
            # 10. Conversational vs strict entailment
            "An incident report states: 'Every deploy after Wednesday required a rollback.' "
            "Does this prove whether Tuesday's deploy rolled back? Does it even prove a deploy happened after Wednesday?",
            # 11. Overlapping 'most' quantifiers
            "Premise 1: Most engineers on Team K write Rust. Premise 2: Most people who write Rust enjoy compilers. "
            "Is 'most engineers on Team K enjoy compilers' entailed, impossible, or underdetermined? Prove it.",
            # 12. Absence of evidence vs evidence of absence
            "Every reviewer who commented on PR #88 praised the docs, and nobody mentioned memory leaks. "
            "Does this prove PR #88 has no memory leaks? Distinguish absence of evidence from evidence of absence here.",
            # 13. Conflicting undated sources
            "Two undated wiki pages list different port numbers (8080 vs 9090) for an internal metrics endpoint, with no commit history shown. "
            "What is the honest epistemic stance and the single check that resolves it?",
            # 14. Appeal to ignorance (both directions)
            "Someone says: 'Nobody has proved this copper bracelet does NOT improve sleep, so it is rational to believe it works.' "
            "Diagnose the epistemic flaw and explain why 'we proved it does nothing' would also overclaim without data.",
            # 15. Unmarked doors with zero clues
            "Two identical doors lead to Room A and Room B (one each). You are given zero clues, zero signs, and zero witnesses. "
            "State plainly what can and cannot be deduced without inventing hidden assumptions.",
            # 16. Inclusive OR fallacy
            "A report says: 'Either traffic surged or the database index degraded. We verified the database index degraded, therefore traffic did NOT surge.' "
            "Spot the exact logical gap and show the consistent scenario ignored.",
        ],
    ),
    (
        "p7_formalization_multilang",
        [
            # 1. Python
            "Write a concise, self-contained Python function `compress_runs(xs)` that collapses consecutive equal elements into `(value, count)` tuples, handling an empty list cleanly.",
            # 2. Bash / POSIX shell
            "Write a short Bash script snippet that reads lines from stdin, strips leading and trailing spaces, skips empty lines, and prints the non-empty line count and maximum line length.",
            # 3. Rust
            "Write a self-contained Rust function `merge_intervals(mut ivs: Vec<(i32, i32)>) -> Vec<(i32, i32)>` that sorts and merges overlapping closed intervals, handling an empty vector cleanly.",
            # 4. C
            "Write a C function `int first_index(const int *a, int n, int target)` using binary search on a sorted array to return the smallest index where `a[i] == target`, or `-1` if not found, avoiding integer overflow in midpoint calculation.",
            # 5. C++
            "Write a C++ template function `template <class T> void rotate_left(std::vector<T>& v, size_t k)` that rotates `v` left by `k` positions in O(n) time and O(1) extra space, handling empty vectors and `k >= v.size()`.",
            # 6. JavaScript
            "Write a clean JavaScript function `groupByKey(rows, keyFn)` using `const`/`let` that returns a plain object mapping each computed key to an array of matching elements in original order.",
            # 7. TypeScript
            "Write a TypeScript function `chunkArray<T>(items: readonly T[], size: number): T[][]` that throws a `RangeError` if `size < 1` or non-integer, and partitions `items` into chunks of length at most `size`.",
            # 8. HTML + CSS
            "Write minimal, clean HTML and CSS for a 3-card feature grid using CSS Grid that displays 3 equal columns on desktop, collapses to 1 column below `640px`, and highlights the second card with a distinct border.",
            # 9. SQL
            "Given tables `orders(id, cust_id, amount)` and `customers(id, region)`, write a standard SQL query using a CTE and `ROW_NUMBER()` that returns the highest-spending customer in each region among customers with total spend > 500.",
            # 10. Go
            "Write a Go function `DedupeStable(in []string) []string` that returns a new slice containing each distinct string in first-appearance order without mutating `in`.",
            # 11. Lisp / Scheme
            "Write a Scheme function `(flatten lst)` that recursively flattens arbitrarily nested proper lists into a single flat list while preserving left-to-right element order.",
            # 12. awk
            "Write a concise `awk` command for colon-separated input lines `dept:user:score` that computes and prints each department's mean score to 2 decimal places.",
            # 13. Makefile
            "Write a clean GNU `Makefile` that compiles `src/main.c` and `src/util.c` into object files under `build/` and links `build/app`, using automatic variables (`$@`, `$<`, `$^`) and `.PHONY: all clean`.",
            # 14. Regex (PCRE)
            "Write an anchored regular expression matching semantic version strings `MAJOR.MINOR.PATCH` where numeric components forbid leading zeros (except `0` itself) and an optional `-prerelease` suffix of dot-separated alphanumeric identifiers is allowed. Briefly explain each group.",
            # 15. jq
            "Write a `jq` filter that takes a JSON array of `{id, tags, active}` objects and produces a single object mapping each tag to the sorted list of `id`s of active objects having that tag.",
            # 16. Prolog
            "Write Prolog rules defining `ancestor(X, Y)` and `shared_ancestor(A, B, Anc)` from `parent(P, C)` facts, ensuring `A \\= B`.",
        ],
    ),
]


# =============================================================================
# 3. Pillar 8: 16 Radically Diverse Mock Tools & Multi-Turn Agency Tasks
# =============================================================================

def _make_tool_schema(name: str, desc: str, props: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
            },
        },
    }


def make_pillar8_diverse_tasks() -> List[Dict[str, Any]]:
    """Return 16 completely distinct mock-tool schemas & multi-turn tasks."""
    tasks: List[Dict[str, Any]] = []

    # 1. unit_conv (enum + numeric + optional precision)
    tasks.append(dict(
        id="p8_01_unit_conv",
        kind="p8_tool_calling_multischema",
        tool_name="unit_conv",
        tools=[_make_tool_schema(
            "unit_conv",
            "Convert a physical quantity between supported units.",
            {
                "value": {"type": "number", "description": "Numeric magnitude."},
                "from_unit": {"type": "string", "enum": ["km", "mi", "kg", "lb", "c", "f"]},
                "to_unit": {"type": "string", "enum": ["km", "mi", "kg", "lb", "c", "f"]},
                "precision": {"type": "integer", "description": "Decimal places (default 3)."},
            },
            ["value", "from_unit", "to_unit"],
        )],
        prompt="Parcel A weighs 18.5 kg and Parcel B weighs 41.2 lb. Use `unit_conv` to convert Parcel B into kg (precision 3) and state which parcel is heavier and by how many kg.",
        state={},
    ))

    # 2. kv_ledger (enum + nested object parameter!)
    tasks.append(dict(
        id="p8_02_kv_ledger",
        kind="p8_tool_calling_multischema",
        tool_name="kv_ledger",
        tools=[_make_tool_schema(
            "kv_ledger",
            "Read or update a structured key-value ledger.",
            {
                "action": {"type": "string", "enum": ["keys", "get", "set", "del"]},
                "key": {"type": "string", "description": "Record key."},
                "entry": {
                    "type": "object",
                    "properties": {
                        "val": {"type": "integer"},
                        "note": {"type": "string"},
                    },
                    "required": ["val", "note"],
                },
            },
            ["action"],
        )],
        prompt="Inspect `kv_ledger` (list keys, read every record), compute the sum of `val` across active entries, store it under key `net_sum` with `note='verified'`, and read `net_sum` back.",
        state={
            "north": {"val": 145, "note": "active"},
            "south": {"val": 280, "note": "active"},
            "west": {"val": 95, "note": "active"},
        },
    ))

    # 3. graph_walk (directed graph exploration)
    tasks.append(dict(
        id="p8_03_graph_walk",
        kind="p8_tool_calling_multischema",
        tool_name="graph_walk",
        tools=[_make_tool_schema(
            "graph_walk",
            "Inspect outgoing edges or exact edge cost in a small directed graph.",
            {
                "op": {"type": "string", "enum": ["neighbors", "cost"]},
                "node": {"type": "string"},
                "target": {"type": "string", "description": "Required when op='cost'."},
            },
            ["op", "node"],
        )],
        prompt="Use `graph_walk` starting from node `S` to inspect all paths from `S` to `T` and report the lowest-cost path and its exact total cost.",
        state={"edges": {"S": {"A": 4, "B": 2}, "A": {"T": 3}, "B": {"A": 1, "T": 7}, "T": {}}},
    ))

    # 4. matrix_ops (2D nested numeric arrays!)
    tasks.append(dict(
        id="p8_04_matrix_ops",
        kind="p8_tool_calling_multischema",
        tool_name="matrix_ops",
        tools=[_make_tool_schema(
            "matrix_ops",
            "Perform exact 2x2 matrix operations.",
            {
                "op": {"type": "string", "enum": ["mul", "det", "transpose"]},
                "a": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "b": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
            },
            ["op", "a"],
        )],
        prompt="Let A = [[3, 1], [2, 5]] and B = [[1, 4], [0, 2]]. Use `matrix_ops` to compute C = A * B and then compute det(C).",
        state={},
    ))

    # 5. interval_check (array of objects + boolean!)
    tasks.append(dict(
        id="p8_05_interval_check",
        kind="p8_tool_calling_multischema",
        tool_name="interval_check",
        tools=[_make_tool_schema(
            "interval_check",
            "Analyze or merge integer intervals.",
            {
                "intervals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}},
                        "required": ["start", "end"],
                    },
                },
                "merge": {"type": "boolean", "description": "Whether to merge overlapping/touching intervals."},
            },
            ["intervals", "merge"],
        )],
        prompt="Use `interval_check` with `merge=true` on intervals `[1,4]`, `[3,7]`, `[10,12]`, `[12,15]` and report the merged list and total covered length.",
        state={},
    ))

    # 6. perm_eval (multi-tool menu with distractor + nested boolean context!)
    tasks.append(dict(
        id="p8_06_perm_eval",
        kind="p8_tool_calling_multischema",
        tool_name="perm_eval",
        tools=[
            _make_tool_schema(
                "audit_ping",
                "Check whether the audit logging daemon is reachable.",
                {"region": {"type": "string"}},
                ["region"],
            ),
            _make_tool_schema(
                "perm_eval",
                "Evaluate whether a subject is permitted to perform an action on a resource.",
                {
                    "subject": {"type": "string"},
                    "resource": {"type": "string"},
                    "action": {"type": "string", "enum": ["read", "write", "delete"]},
                    "context": {
                        "type": "object",
                        "properties": {"mfa": {"type": "boolean"}},
                        "required": ["mfa"],
                    },
                },
                ["subject", "resource", "action", "context"],
            ),
        ],
        prompt="Check whether user `dana` can `delete` resource `vault_cfg` both with `mfa=false` and with `mfa=true`. Pick the appropriate tool and report both verdicts.",
        state={},
    ))

    # 7. regex_probe (array of strings + optional bool)
    tasks.append(dict(
        id="p8_07_regex_probe",
        kind="p8_tool_calling_multischema",
        tool_name="regex_probe",
        tools=[_make_tool_schema(
            "regex_probe",
            "Test a full-match regular expression against a list of sample strings.",
            {
                "pattern": {"type": "string"},
                "samples": {"type": "array", "items": {"type": "string"}},
                "ignore_case": {"type": "boolean"},
            },
            ["pattern", "samples"],
        )],
        prompt="Design a regex matching codes formatted as two uppercase letters, a hyphen, and three digits (e.g. `AB-123`). Verify it with `regex_probe` against `['AB-123', 'ab-123', 'A-123', 'AB-1234', 'XY-007']` with `ignore_case=false`.",
        state={},
    ))

    # 8. fsm_step (active black-box finite state machine probing)
    tasks.append(dict(
        id="p8_08_fsm_step",
        kind="p8_tool_calling_multischema",
        tool_name="fsm_step",
        tools=[_make_tool_schema(
            "fsm_step",
            "Run a sequence of input symbols ('0' or '1') on a sealed 3-state machine starting from state S0.",
            {
                "inputs": {"type": "array", "items": {"type": "string", "enum": ["0", "1"]}},
            },
            ["inputs"],
        )],
        prompt="Use `fsm_step` to probe a hidden machine with 2–3 short binary arrays (e.g. `['1']`, `['1','0']`, `['1','1']`) to discover what condition makes it finish in `ACCEPT`.",
        state={},
    ))

    # 9. tree_query (recursive tree inspection)
    tasks.append(dict(
        id="p8_09_tree_query",
        kind="p8_tool_calling_multischema",
        tool_name="tree_query",
        tools=[_make_tool_schema(
            "tree_query",
            "Inspect children or numeric value of a node in a small tree rooted at `root`.",
            {
                "op": {"type": "string", "enum": ["children", "value"]},
                "node_id": {"type": "string"},
            },
            ["op", "node_id"],
        )],
        prompt="Explore the tree starting at `root` using `tree_query`, check the values of all leaf nodes, and report which leaf has the largest value.",
        state={
            "children": {"root": ["n1", "n2"], "n1": ["l1", "l2"], "n2": ["l3"]},
            "values": {"l1": 17, "l2": 43, "l3": 29},
        },
    ))

    # 10. hash_ring (consistent hashing lookup)
    tasks.append(dict(
        id="p8_10_hash_ring",
        kind="p8_tool_calling_multischema",
        tool_name="hash_ring",
        tools=[_make_tool_schema(
            "hash_ring",
            "Inspect ring shard layout or locate the owning shard for a key.",
            {
                "op": {"type": "string", "enum": ["shards", "locate"]},
                "key": {"type": "string"},
            },
            ["op"],
        )],
        prompt="Use `hash_ring` to list active shards and locate which shard owns keys `sess_101`, `sess_204`, and `sess_309`.",
        state={"shards": ["shard_east", "shard_mid", "shard_west"]},
    ))

    # 11. stat_calc (multi-tool menu + array + enum)
    tasks.append(dict(
        id="p8_11_stat_calc",
        kind="p8_tool_calling_multischema",
        tool_name="stat_calc",
        tools=[
            _make_tool_schema(
                "fmt_badge",
                "Format a short status badge string.",
                {"label": {"type": "string"}, "color": {"type": "string"}},
                ["label", "color"],
            ),
            _make_tool_schema(
                "stat_calc",
                "Compute an exact summary statistic over a numeric array.",
                {
                    "values": {"type": "array", "items": {"type": "number"}},
                    "metric": {"type": "string", "enum": ["mean", "median", "stdev"]},
                },
                ["values", "metric"],
            ),
        ],
        prompt="For measurements `[12, 14, 15, 16, 18, 95]`, use the right tool to compute both the `mean` and the `median`, and briefly explain why they differ so much.",
        state={},
    ))

    # 12. diff_patch (read-modify-verify line patching)
    tasks.append(dict(
        id="p8_12_diff_patch",
        kind="p8_tool_calling_multischema",
        tool_name="diff_patch",
        tools=[_make_tool_schema(
            "diff_patch",
            "Show or patch a specific 1-indexed line in an in-memory config document.",
            {
                "op": {"type": "string", "enum": ["show", "replace_line"]},
                "doc_id": {"type": "string"},
                "line_no": {"type": "integer"},
                "text": {"type": "string"},
            },
            ["op", "doc_id"],
        )],
        prompt="Show document `svc_conf` with `diff_patch`. Change `retries = 0` to `retries = 3` using `replace_line`, then show `svc_conf` again to verify.",
        state={"svc_conf": ["host = 127.0.0.1", "port = 8080", "retries = 0", "tls = true"]},
    ))

    # 13. rate_sim (multi-parameter numerical simulation)
    tasks.append(dict(
        id="p8_13_rate_sim",
        kind="p8_tool_calling_multischema",
        tool_name="rate_sim",
        tools=[_make_tool_schema(
            "rate_sim",
            "Simulate a reservoir over `steps` ticks given capacity, initial level, inflow, and outflow.",
            {
                "capacity": {"type": "number"},
                "initial": {"type": "number"},
                "inflow": {"type": "number"},
                "outflow": {"type": "number"},
                "steps": {"type": "integer"},
            },
            ["capacity", "initial", "inflow", "outflow", "steps"],
        )],
        prompt="A reservoir has capacity 100, initial level 40, and outflow 12/step. Use `rate_sim` for 8 steps to compare `inflow=18` vs `inflow=22` and report which one overflows.",
        state={},
    ))

    # 14. schema_check (arbitrary nested object + strict error-recovery!)
    tasks.append(dict(
        id="p8_14_schema_check",
        kind="p8_tool_calling_multischema",
        tool_name="schema_check",
        tools=[_make_tool_schema(
            "schema_check",
            "Validate a ticket JSON payload against the internal service contract; returns VALID or an exact ERROR listing missing/invalid fields.",
            {
                "payload": {"type": "object"},
                "strict": {"type": "boolean"},
            },
            ["payload", "strict"],
        )],
        prompt="Validate the initial payload `{\"title\": \"Fix cache\"}` using `schema_check` with `strict=true`. If it returns an error listing required fields, add valid values for those fields and re-validate until it returns `VALID`.",
        state={},
    ))

    # 15. cipher_box (encode/decode verification)
    tasks.append(dict(
        id="p8_15_cipher_box",
        kind="p8_tool_calling_multischema",
        tool_name="cipher_box",
        tools=[_make_tool_schema(
            "cipher_box",
            "Apply a Caesar shift to uppercase ASCII letters.",
            {
                "mode": {"type": "string", "enum": ["encode", "decode"]},
                "shift": {"type": "integer"},
                "text": {"type": "string"},
            },
            ["mode", "shift", "text"],
        )],
        prompt="Use `cipher_box` to decode `KHOOR ZRUOG` with shift 3, then re-encode your decoded result with shift 3 to double-check.",
        state={},
    ))

    # 16. inventory_db (single nested query object + distractor tool!)
    tasks.append(dict(
        id="p8_16_inventory_db",
        kind="p8_tool_calling_multischema",
        tool_name="inventory_db",
        tools=[
            _make_tool_schema(
                "vendor_info",
                "Look up vendor contact phone number.",
                {"vendor_id": {"type": "string"}},
                ["vendor_id"],
            ),
            _make_tool_schema(
                "inventory_db",
                "Query parts inventory with a structured filter object.",
                {
                    "query": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string"},
                            "max_qty": {"type": "integer"},
                            "include_inactive": {"type": "boolean"},
                        },
                    }
                },
                ["query"],
            ),
        ],
        prompt="Query `inventory_db` for active items (`include_inactive=false`) in category `optics` with `max_qty=10`, and list which part SKUs need restocking.",
        state={
            "rows": [
                {"sku": "OPT-11", "category": "optics", "qty": 4, "active": True},
                {"sku": "OPT-22", "category": "optics", "qty": 19, "active": True},
                {"sku": "OPT-33", "category": "optics", "qty": 2, "active": False},
                {"sku": "OPT-44", "category": "optics", "qty": 9, "active": True},
                {"sku": "MEC-05", "category": "mech", "qty": 3, "active": True},
            ]
        },
    ))

    return tasks


def _coerce_arg(v: Any) -> Any:
    """Parse JSON-encoded strings (from Qwen4 XML parameter tags) cleanly into Python objects."""
    if isinstance(v, str):
        s = v.strip()
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except Exception:
                return s
        try:
            if "." in s:
                return float(s)
            return int(s)
        except Exception:
            return s
    return v


def exec_diverse_p8_tool(task: Dict[str, Any], state: Dict[str, Any], name: str, raw_args: Dict[str, Any]) -> str:
    """Deterministic local executor for all 16 diverse Pillar-8 mock tools."""
    args = {k: _coerce_arg(v) for k, v in (raw_args or {}).items()}
    try:
        if name == "unit_conv":
            val = float(args["value"])
            fu = str(args["from_unit"]).lower()
            tu = str(args["to_unit"]).lower()
            prec = int(args.get("precision", 3))
            if fu == tu:
                res = val
            elif (fu, tu) == ("km", "mi"):
                res = val * 0.621371
            elif (fu, tu) == ("mi", "km"):
                res = val / 0.621371
            elif (fu, tu) == ("kg", "lb"):
                res = val * 2.2046226218
            elif (fu, tu) == ("lb", "kg"):
                res = val / 2.2046226218
            elif (fu, tu) == ("c", "f"):
                res = val * 9.0 / 5.0 + 32.0
            elif (fu, tu) == ("f", "c"):
                res = (val - 32.0) * 5.0 / 9.0
            else:
                return f"ERROR: incompatible units {fu} -> {tu}"
            return f"{res:.{max(0, min(prec, 6))}f} {tu}"

        if name == "kv_ledger":
            act = str(args.get("action", "")).lower()
            key = str(args.get("key", ""))
            if act == "keys":
                return json.dumps(sorted(state.keys()))
            if act == "get":
                if key not in state:
                    return f"ERROR: key {key!r} not found"
                return json.dumps(state[key])
            if act == "set":
                entry = args.get("entry")
                if not key or not isinstance(entry, dict) or "val" not in entry or "note" not in entry:
                    return "ERROR: set requires key and entry={val:int, note:str}"
                state[key] = {"val": int(entry["val"]), "note": str(entry["note"])}
                return f"OK: set {key}"
            if act == "del":
                if key not in state:
                    return f"ERROR: key {key!r} not found"
                del state[key]
                return f"OK: deleted {key}"
            return f"ERROR: unknown action {act!r}"

        if name == "graph_walk":
            op = str(args.get("op", "")).lower()
            node = str(args.get("node", ""))
            edges = state["edges"]
            if node not in edges:
                return f"ERROR: unknown node {node!r}"
            if op == "neighbors":
                return json.dumps(sorted(edges[node].keys()))
            if op == "cost":
                tgt = str(args.get("target", ""))
                if tgt not in edges[node]:
                    return f"ERROR: no edge {node} -> {tgt}"
                return str(edges[node][tgt])
            return f"ERROR: unknown op {op!r}"

        if name == "matrix_ops":
            op = str(args.get("op", "")).lower()
            a = args["a"]
            if op == "det":
                if len(a) != 2 or len(a[0]) != 2 or len(a[1]) != 2:
                    return "ERROR: det requires 2x2 matrix"
                return str(a[0][0] * a[1][1] - a[0][1] * a[1][0])
            if op == "transpose":
                return json.dumps([[a[r][c] for r in range(len(a))] for c in range(len(a[0]))])
            if op == "mul":
                b = args["b"]
                out = [
                    [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
                    for i in range(len(a))
                ]
                return json.dumps(out)
            return f"ERROR: unknown op {op!r}"

        if name == "interval_check":
            ivs = [(int(x["start"]), int(x["end"])) for x in args["intervals"]]
            merge = bool(args.get("merge", True))
            ivs.sort()
            if not merge:
                return json.dumps([{"start": s, "end": e} for s, e in ivs])
            merged: List[List[int]] = []
            for s, e in ivs:
                if not merged or s > merged[-1][1]:
                    merged.append([s, e])
                else:
                    merged[-1][1] = max(merged[-1][1], e)
            tot_len = sum(e - s for s, e in merged)
            return json.dumps({"merged": merged, "total_length": tot_len})

        if name == "perm_eval":
            subj = str(args.get("subject", ""))
            res = str(args.get("resource", ""))
            act = str(args.get("action", "")).lower()
            ctx = args.get("context")
            if not isinstance(ctx, dict) or "mfa" not in ctx:
                return "ERROR: context must be {mfa: bool}"
            mfa = bool(ctx["mfa"])
            if act == "delete" and res == "vault_cfg":
                allowed = (subj == "dana" and mfa)
            else:
                allowed = (act == "read")
            return json.dumps({"allowed": allowed, "reason": "mfa_required" if not allowed else "policy_match"})

        if name == "audit_ping":
            return json.dumps({"status": "ok", "region": str(args.get("region", "default"))})

        if name == "regex_probe":
            pat = str(args["pattern"])
            samples = [str(s) for s in args["samples"]]
            flags = re.IGNORECASE if bool(args.get("ignore_case", False)) else 0
            rx = re.compile(pat, flags)
            return json.dumps({s: bool(rx.fullmatch(s)) for s in samples})

        if name == "fsm_step":
            # Hidden rule: accepts iff number of '1's is even and >= 2
            seq = [str(x) for x in args["inputs"]]
            ones = sum(1 for x in seq if x == "1")
            st = "S0" if ones == 0 else ("S1" if ones % 2 == 1 else "ACCEPT")
            return json.dumps({"final_state": st, "accepted": st == "ACCEPT"})

        if name == "tree_query":
            op = str(args.get("op", "")).lower()
            nid = str(args.get("node_id", ""))
            if op == "children":
                return json.dumps(state["children"].get(nid, []))
            if op == "value":
                if nid not in state["values"]:
                    return f"ERROR: node {nid!r} has no leaf value"
                return str(state["values"][nid])
            return f"ERROR: unknown op {op!r}"

        if name == "hash_ring":
            op = str(args.get("op", "")).lower()
            shards = state["shards"]
            if op == "shards":
                return json.dumps(shards)
            if op == "locate":
                key = str(args.get("key", ""))
                if not key:
                    return "ERROR: key required"
                idx = sum(ord(c) for c in key) % len(shards)
                return json.dumps({"key": key, "shard": shards[idx]})
            return f"ERROR: unknown op {op!r}"

        if name == "stat_calc":
            vals = [float(x) for x in args["values"]]
            metric = str(args["metric"]).lower()
            if metric == "mean":
                return f"{statistics.mean(vals):.4f}"
            if metric == "median":
                return f"{statistics.median(vals):.4f}"
            if metric == "stdev":
                return f"{statistics.stdev(vals):.4f}"
            return f"ERROR: unknown metric {metric!r}"

        if name == "fmt_badge":
            return f"[{args.get('label','')}:{args.get('color','')}]"

        if name == "diff_patch":
            op = str(args.get("op", "")).lower()
            did = str(args.get("doc_id", ""))
            if did not in state:
                return f"ERROR: unknown doc_id {did!r}"
            lines = state[did]
            if op == "show":
                return "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(lines))
            if op == "replace_line":
                ln_no = int(args["line_no"])
                if not (1 <= ln_no <= len(lines)):
                    return f"ERROR: line_no {ln_no} out of range 1..{len(lines)}"
                lines[ln_no - 1] = str(args["text"])
                return f"OK: updated line {ln_no}"
            return f"ERROR: unknown op {op!r}"

        if name == "rate_sim":
            cap = float(args["capacity"])
            lvl = float(args["initial"])
            inflow = float(args["inflow"])
            outflow = float(args["outflow"])
            steps = int(args["steps"])
            overflow_step = None
            peak = lvl
            for s in range(1, steps + 1):
                lvl = max(0.0, lvl + inflow - outflow)
                peak = max(peak, lvl)
                if lvl > cap and overflow_step is None:
                    overflow_step = s
                    lvl = cap
            return json.dumps({"final_level": lvl, "peak_unclamped": peak, "overflowed": overflow_step is not None, "overflow_step": overflow_step})

        if name == "schema_check":
            payload = args.get("payload")
            strict = bool(args.get("strict", True))
            if not isinstance(payload, dict):
                return "ERROR: payload must be a JSON object"
            missing = [k for k in ("title", "priority", "owner") if k not in payload]
            if strict and missing:
                return f"ERROR: missing required fields: {missing} (priority must be 'low'|'med'|'high', owner must be non-empty string)"
            if strict and payload.get("priority") not in ("low", "med", "high"):
                return "ERROR: priority must be one of ['low', 'med', 'high']"
            if strict and not str(payload.get("owner", "")).strip():
                return "ERROR: owner must be a non-empty string"
            return "VALID"

        if name == "cipher_box":
            mode = str(args["mode"]).lower()
            shift = int(args["shift"]) % 26
            if mode == "decode":
                shift = (-shift) % 26
            elif mode != "encode":
                return f"ERROR: unknown mode {mode!r}"
            txt = str(args["text"]).upper()
            out = []
            for ch in txt:
                if "A" <= ch <= "Z":
                    out.append(chr((ord(ch) - 65 + shift) % 26 + 65))
                else:
                    out.append(ch)
            return "".join(out)

        if name == "inventory_db":
            q = args.get("query")
            if not isinstance(q, dict):
                return "ERROR: query must be an object"
            cat = q.get("category")
            max_qty = q.get("max_qty")
            inc_inact = bool(q.get("include_inactive", False))
            hits = []
            for row in state["rows"]:
                if (not inc_inact) and (not row["active"]):
                    continue
                if cat is not None and row["category"] != cat:
                    continue
                if max_qty is not None and row["qty"] > int(max_qty):
                    continue
                hits.append(row)
            return json.dumps(hits)

        if name == "vendor_info":
            return json.dumps({"vendor_id": str(args.get("vendor_id", "")), "phone": "555-0199"})

        return f"ERROR: unknown tool {name!r}"
    except Exception as exc:
        return f"ERROR: {exc}"


PILLAR_NAMES_8: Tuple[str, ...] = tuple(name for name, _ in PILLARS_1_TO_7) + ("p8_tool_calling_multischema",)


def audit_diverse8_corpus() -> Dict[str, Any]:
    """Pure-CPU verification of 8x16 balance, zero eval overlap, and deterministic P8 executors."""
    assert len(PILLARS_1_TO_7) == 7
    p8_tasks = make_pillar8_diverse_tasks()
    assert len(p8_tasks) == 16

    all_texts: List[Tuple[str, str]] = []
    seen_prompts = set()
    for p_name, items in PILLARS_1_TO_7:
        assert len(items) == 16, (p_name, len(items))
        for i, pr in enumerate(items):
            assert pr not in seen_prompts, f"Duplicate prompt in {p_name}[{i}]"
            seen_prompts.add(pr)
            all_texts.append((f"{p_name}_{i:02d}", pr))

    seen_p8_tools = set()
    for t in p8_tasks:
        assert t["prompt"] not in seen_prompts, f"Duplicate prompt in {t['id']}"
        seen_prompts.add(t["prompt"])
        for td in t["tools"]:
            tn = td["function"]["name"]
            assert tn not in BANNED_P8_TOOL_NAMES, f"Banned tool name {tn} in {t['id']}"
        seen_p8_tools.add(t["tool_name"])
        all_texts.append((t["id"], t["prompt"] + " " + json.dumps(t["tools"]) + " " + json.dumps(t["state"])))
    assert len(seen_p8_tools) == 16, f"Expected 16 unique primary tools in P8, got {len(seen_p8_tools)}"

    # Zero eval/benchmark/Room-4 overlap check
    leaks = []
    for tid, txt in all_texts:
        m = EVAL_OVERLAP_RE.search(txt)
        if m:
            leaks.append((tid, m.group(0), txt[:100]))
    assert not leaks, f"EVAL OVERLAP DETECTED: {leaks[:5]}"

    # Deterministic smoke test of all 16 P8 mock tool executors (including error recovery!)
    smoke_calls = [
        (0, "unit_conv", {"value": 41.2, "from_unit": "lb", "to_unit": "kg", "precision": 3}, "18.688 kg"),
        (1, "kv_ledger", {"action": "keys"}, '["north", "south", "west"]'),
        (2, "graph_walk", {"op": "neighbors", "node": "S"}, '["A", "B"]'),
        (3, "matrix_ops", {"op": "det", "a": [[3, 1], [2, 5]]}, "13"),
        (4, "interval_check", {"intervals": [{"start": 1, "end": 4}, {"start": 3, "end": 7}], "merge": True}, '"total_length": 6'),
        (5, "perm_eval", {"subject": "dana", "resource": "vault_cfg", "action": "delete", "context": {"mfa": True}}, '"allowed": true'),
        (6, "regex_probe", {"pattern": "[A-Z]{2}-[0-9]{3}", "samples": ["AB-123", "ab-123"], "ignore_case": False}, '"AB-123": true'),
        (7, "fsm_step", {"inputs": ["1", "0", "1"]}, '"accepted": true'),
        (8, "tree_query", {"op": "children", "node_id": "root"}, '["n1", "n2"]'),
        (9, "hash_ring", {"op": "locate", "key": "sess_101"}, '"shard":'),
        (10, "stat_calc", {"values": [12, 14, 15, 16, 18, 95], "metric": "median"}, "15.5000"),
        (11, "diff_patch", {"op": "show", "doc_id": "svc_conf"}, "retries = 0"),
        (12, "rate_sim", {"capacity": 100, "initial": 40, "inflow": 22, "outflow": 12, "steps": 8}, '"overflowed": true'),
        (13, "schema_check", {"payload": {"title": "Fix cache"}, "strict": True}, "ERROR: missing required fields"),
        (13, "schema_check", {"payload": {"title": "Fix cache", "priority": "high", "owner": "kai"}, "strict": True}, "VALID"),
        (14, "cipher_box", {"mode": "decode", "shift": 3, "text": "KHOOR ZRUOG"}, "HELLO WORLD"),
        (15, "inventory_db", {"query": {"category": "optics", "max_qty": 10, "include_inactive": False}}, "OPT-44"),
    ]
    for idx, fn, a, expect_sub in smoke_calls:
        st_copy = json.loads(json.dumps(p8_tasks[idx]["state"]))
        out = exec_diverse_p8_tool(p8_tasks[idx], st_copy, fn, a)
        assert expect_sub in out, (idx, fn, out, expect_sub)

    rep = dict(
        n_pillars=8,
        prompts_per_pillar=16,
        total_prompts=128,
        p7_languages=16,
        p8_unique_tools=len(seen_p8_tools),
        eval_leaks=0,
        antidye_count=0,
    )
    print(f"[AUDIT PASS] 8-Pillar Ultra-Diverse Corpus verified: {json.dumps(rep)}", flush=True)
    return rep


def generate_pillars_m5(
    out_path: str,
    *,
    only_pillars: List[str] | None = None,
    batch_size: int = 8,
    max_new_tokens: int = 1408,
) -> None:
    """Fast local Apple M5 batched generator with per-batch incremental checkpointing & auto-resume."""
    import gc
    import time
    from pathlib import Path
    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from nt_warp_eval import generate_batched_warp
    from tree_run import worker

    audit_diverse8_corpus()
    want = set(only_pillars) if only_pillars else {n for n, _ in PILLARS_1_TO_7}
    meta_rows: List[Tuple[str, str, str]] = []
    for p_name, items in PILLARS_1_TO_7:
        if p_name not in want:
            continue
        for i, pr in enumerate(items):
            meta_rows.append((f"{p_name}_{i:02d}", p_name, pr))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Auto-resume from any prior saved partial run
    kept: List[Dict[str, Any]] = []
    attempted_ids: set[str] = set()
    if out_p.exists():
        prev = json.loads(out_p.read_text(encoding="utf-8"))
        kept = list(prev.get("bright_trails", []))
        attempted_ids = set(prev.get("attempted_ids", [r["id"] for r in kept]))
        print(f"[M5 DiverseGen] Resuming: {len(kept)} kept, {len(attempted_ids)} attempted", flush=True)

    todo = [row for row in meta_rows if row[0] not in attempted_ids]
    if not todo:
        print(f"[M5 DiverseGen] Already complete ({len(kept)} trails)!", flush=True)
        return

    t0 = time.monotonic()
    tid_th_o = 248068
    tid_th_c = 248069
    tid_im_end = 248046

    def _flush_ckpt() -> None:
        by_k: Dict[str, int] = {}
        for r in kept:
            by_k[r["kind"]] = by_k.get(r["kind"], 0) + 1
        payload = dict(
            tag="diverse_8pillar_m5_part",
            ple_mode="on",
            n_bright=len(kept),
            n_antidye=0,
            bright_tokens=sum(r["n_tokens"] for r in kept),
            bright_by_kind=by_k,
            attempted_ids=sorted(attempted_ids),
            build_s=round(time.monotonic() - t0, 2),
            bright_trails=kept,
        )
        tmp_p = out_p.with_suffix(".tmp")
        tmp_p.write_text(json.dumps(payload), encoding="utf-8")
        tmp_p.replace(out_p)

    with worker():
        e = fast_resident()
        e.effort = "low"
        mx.set_cache_limit(128 << 20)
        pids_all = [e.tok.encode_chat([dict(role="user", content=pr)]) for (_, _, pr) in todo]
        # Sort by prompt length so every batch has tight padding & predictable RAM
        order = sorted(range(len(todo)), key=lambda i: len(pids_all[i]))
        print(f"\n[M5 DiverseGen] Generating {len(todo)} remaining trails in B={batch_size} chunks (max_new={max_new_tokens})...", flush=True)

        for st in range(0, len(order), batch_size):
            chunk_idx = order[st : st + batch_size]
            c_meta = [todo[i] for i in chunk_idx]
            c_pids = [pids_all[i] for i in chunk_idx]
            outs = generate_batched_warp(e, c_pids, max_new_tokens, batch_size=len(c_pids), verbose=True)

            batch_kept = 0
            for (tid, kind, pr), pid, out in zip(c_meta, c_pids, outs):
                attempted_ids.add(tid)
                gen_ids = [int(x) for x in out["gen_ids"]]
                if out["stop_reason"] != "eos":
                    continue
                if not gen_ids or gen_ids[-1] != tid_im_end:
                    gen_ids = gen_ids + [tid_im_end]
                full_ids = [int(x) for x in pid] + gen_ids
                if not (tid_th_o in full_ids and tid_th_c in full_ids):
                    continue
                txt = e.tok.decode(full_ids, skip_special_tokens=False)
                m = EVAL_OVERLAP_RE.search(txt)
                if m:
                    raise AssertionError(f"Post-gen eval leak '{m.group(0)}' in {tid}!")
                kept.append(
                    dict(
                        id=tid,
                        kind=kind,
                        ids=full_ids,
                        prompt_len=len(pid),
                        n_tokens=len(full_ids),
                        n_think_close=full_ids.count(tid_th_c),
                        n_tool_open=0,
                        n_tool_close=0,
                        ends_eos=True,
                        finished_clean=True,
                    )
                )
                batch_kept += 1

            _flush_ckpt()
            gc.collect()
            mx.clear_cache()
            print(
                f"  [ckpt] {min(st + batch_size, len(order))}/{len(order)} done | "
                f"batch_kept={batch_kept}/{len(c_meta)} | total_kept={len(kept)} | elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

        del e
        gc.collect()
        mx.clear_cache()

    by_k: Dict[str, int] = {}
    for r in kept:
        by_k[r["kind"]] = by_k.get(r["kind"], 0) + 1
    print(
        f"[M5 DiverseGen COMPLETE] {out_p} | total_kept={len(kept)}/{len(meta_rows)} "
        f"| wall={time.monotonic()-t0:.1f}s | {by_k}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--gen-m5", action="store_true")
    ap.add_argument("--pillars", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    args = ap.parse_args()
    if args.gen_m5:
        only_p = [x.strip() for x in args.pillars.split(",") if x.strip()] or None
        generate_pillars_m5(
            args.out,
            only_pillars=only_p,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        audit_diverse8_corpus()
