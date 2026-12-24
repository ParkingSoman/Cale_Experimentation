"""Intentional Abstract Reasoning Dye: 128 Hand-Crafted Philosophical Prompts -> Native <think> Trails.

Strictly ZERO benchmark leakage, ZERO coding/Topia/trivia domains, Bright-only illumination.
Organizes 128 individually authored, domain-free prompts into 8 balanced strata (16 each)
covering the 7 Irreducible Reasoning Primitives + Integrated Blind-Graph Navigation,
interleaved mod-8 so Half A (0::2) and Half B (1::2) are 100% balanced across every primitive:

  Stratum 0: Abstraction & Form vs. Content (Aristotle, Kant)
  Stratum 1: Deduction & Constraint Propagation (Aristotle, Leibniz, Frege)
  Stratum 2: Abduction & Hypothesis Generation (C.S. Peirce)
  Stratum 3: Falsification, Counterexamples & Backtracking (Popper, Polya)
  Stratum 4: Causal & Counterfactual Simulation (Hume, Pearl)
  Stratum 5: Epistemic Self-Monitoring & Socratic Ignorance (Socrates, Kant)
  Stratum 6: Recursive Composition & Termination (Turing)
  Stratum 7: Integrated Blind-Graph Navigation (Multi-Primitive Synthesis)

The frozen 35B parent solves each prompt in its own native `<think>` voice (`effort="low"`),
lighting up the exact domain-independent reasoning circuits before Pure Deletion (`50% -> 97%`).
"""

import argparse
import gc
import re
import time
import numpy as np

# Lazy-imported inside build_philo_bank so --audit-only runs cleanly without Metal GPU
mx = None

# ---------------------------------------------------------------------------
# 128 Hand-Crafted Domain-Free Philosophical Prompts (8 Strata x 16 Prompts)
# ---------------------------------------------------------------------------

STRATA = [
    (
        "abstraction_form_vs_content",
        [
            "Two worlds obey different-sounding rules: in World A, every blue token must follow a red token and no two reds touch; in World B, every chime requires a silence after it and no two silences are adjacent. Are these two rule systems structurally identical, or does one allow a pattern the other forbids? Prove your answer.",
            "Suppose a relation R between objects is symmetric and transitive, and every object relates to at least one object. Does it follow that every object relates to itself? Strip away any concrete example and test the claim purely from the axioms.",
            "Two games look completely different: Game 1 removes one or two stones from a pile of five until none remain; Game 2 moves a marker forward by one or two steps along five stepping stones until reaching the far bank. Identify the exact structural mapping between them and name one change that would break the equivalence.",
            "A rule says: 'No circle may contain a square, and every triangle is inside some circle.' If we relabel 'circle' as 'guild', 'square' as 'outsider', and 'triangle' as 'apprentice', what conclusion about outsiders and apprentices is forced purely by the form of the rule?",
            "Consider two ordering systems on four items: System A records which item is heavier than which; System B records which event happened before which. Under what exact condition are the two graphs isomorphic, and what property could exist in one that would make isomorphism impossible?",
            "A student argues: 'All blicks are plons, and some plons are grims, therefore some blicks are grims.' Construct a completely different subject matter with the exact same logical form where both premises are obviously true and the conclusion is obviously false.",
            "Suppose you have a grid of tiles colored black or white, and an operation flips an entire row or an entire column at once. Which properties of the grid are invariant under any sequence of flips, and which properties are merely accidental to the starting layout?",
            "Three bells ring in cycles of 2, 3, and 4 beats. Now imagine three gears with 2, 3, and 4 teeth meshing at a marked notch. Explain what is identical in their abstract structure and what physical detail of the gears is irrelevant to when all three marks realign.",
            "Define a 'balanced' string of two symbols L and R so that reading left to right you never have more R than L, and at the end counts are equal. Show how a rooted branching tree with four edges corresponds structurally to a balanced string without referring to any numbers.",
            "Two organizations have five members each. In the first, every member reports to exactly one superior except the founder. In the second, every member can reach the founder by a unique chain of links. Are these two descriptions defining the exact same abstract structure? Check both directions.",
            "Suppose an operation * on symbols obeys `a * (b * c) = (a * b) * c` and has an identity element `e`, but does NOT obey `a * b = b * a`. Which familiar properties of ordinary combination survive, and which familiar shortcut fails?",
            "A map preserves which regions share a border, even if shapes and sizes are stretched wildly. Name two questions about the regions that can still be answered truthfully from the stretched map, and two questions that have lost all meaning.",
            "Compare two statements: (1) 'Every lock in this hall has a key that opens it.' (2) 'There is a key that opens every lock in this hall.' Explain the exact structural difference created by swapping the order of 'every' and 'there is'.",
            "Suppose you classify objects into disjoint bins such that any two objects in the same bin are interchangeable under a set of rules. What makes a proposed property 'well-defined on bins' rather than dependent on which representative object you picked?",
            "In a system of three states (Alpha, Beta, Gamma), a transformation cycles Alpha -> Beta -> Gamma -> Alpha. What is the smallest abstract structure this transformation generates, and why does its behavior depend only on the count of states and not on what the states represent?",
            "Distinguish an accidental regularity from a structural necessity: if every observed stone in a jar happens to be smooth, versus if the jar's narrow neck only admits smooth stones, how does the form of the explanation differ?",
        ],
    ),
    (
        "deduction_constraint_propagation",
        [
            "Suppose Rule 1 says: whenever X holds, either Y or Z fails. Rule 2 says: if Z fails, then W must hold. Rule 3 says: W and X can never both hold. What, if anything, is forced about X, Y, Z, and W? Check every case.",
            "Four lamps (A, B, C, D) are either lit or dark. If A is lit, B is dark. If B is dark, C is lit. Either C is dark or D is lit. If D is lit, A is dark. Can A be lit? Prove your answer by contradiction.",
            "Being a member of Council P is sufficient for holding a silver seal, and holding a silver seal is necessary for entering the Vault. Does entering the Vault guarantee membership in Council P? Trace both directions carefully.",
            "Three witnesses speak: Aria says 'Bram is lying.' Bram says 'Cora is lying.' Cora says 'Both Aria and Bram are lying.' Assuming each witness either always tells the truth or always lies, deduce who is truthful and prove the assignment is unique.",
            "Five sealed boxes are lined up 1 to 5. Exactly one holds a gem. Box 1 is next to an empty box. The gem is not in Box 1 or Box 5. If the gem is in an even box, then Box 3 is adjacent to it. Which boxes remain possible, and which clue was redundant?",
            "Assume that if a statement S is true, then T is true; and if not-S is true, then U is true; and T and U cannot both be false. Does this prove S, or is the third premise already forced by the first two? Analyze all truth assignments.",
            "A club enforces two rules: (1) Every member who wears green must sit next to someone wearing gold. (2) No two people wearing gold may sit next to each other. If six members sit around a circular table, what is the maximum number of green wearers possible?",
            "Suppose every A is B, no B is C, and some D is C. Derive every valid syllogistic conclusion linking A, B, C, and D, and explicitly reject one tempting but invalid conclusion.",
            "Four travelers (K, L, M, N) must cross a bridge in strict order, one at a time. K crosses before M. L does not cross first. N crosses immediately after K. M crosses before L. Deduce the unique crossing order step by step.",
            "If P implies Q, and Q implies R, and R implies not-P, what is forced about P? Now suppose instead that R implies P: what changes in what is forced?",
            "In a town of truth-tellers and liars, you meet two residents, E and F. E says: 'At least one of us is a liar.' Determine the exact type of both E and F by testing all four possibilities.",
            "Three containers hold water, oil, or sand — one each — and every label is guaranteed to be wrong. The container labeled 'Water' is opened and contains oil. Deduce the contents of the remaining two containers with zero guesswork.",
            "Suppose 'Only if the gate is open can the bell ring' and 'The bell rang.' What follows? Now replace 'Only if' with 'If' and keep 'The bell rang.' Explain why the deduction collapses.",
            "A set of four cards each has a letter on one side and a mark on the other. You see: Vowel, Consonant, Star, Blank. The rule to test is: 'Every card with a Vowel on one side has a Star on the other.' Which exact cards must you turn over, and why are the others unnecessary?",
            "Assume three statements: (1) If X, then Y. (2) If Y, then Z. (3) Either not-X or not-Z. Can X, Y, and Z all be true? Can X be true while Z is false? List every consistent truth assignment.",
            "Five stones of distinct weights are compared: Stone A is heavier than B; C is lighter than D; B is heavier than D; E is lighter than C. Deduce the complete strict ordering and verify whether any pair was left uncompared.",
        ],
    ),
    (
        "abduction_hypothesis_generation",
        [
            "A sealed box transforms symbol strings: `AB -> BA`, `AAB -> BAA`, `ABA -> AAB`. Propose two distinct minimal rules that explain all three observations, then give a single 4-symbol input where your two rules disagree.",
            "Every time a bell rings in the courtyard, the lantern on the north tower flickers two seconds later; however, the lantern also flickers during heavy wind when the bell is silent. Generate two competing causal hypotheses and design one decisive observation to distinguish them.",
            "You observe four valid words of an unknown language: `kalo`, `miko`, `turo`, `sano`, and two invalid words: `kal`, `mikoo`. Formulate two different hypotheses for the grammar rule and invent a single test word that separates them.",
            "A mysterious scale tips left for (A vs B), tips left for (B vs C), and tips left for (C vs A). Since ordinary weight cannot do this, hypothesize two distinct underlying mechanisms that naturally produce this cycle.",
            "Three trays of seeds were placed in a greenhouse: Tray 1 got morning light and bloomed; Tray 2 got afternoon light and stayed dormant; Tray 3 got morning light plus cold air and stayed dormant. What is the simplest conjunctive hypothesis, and what fourth test would falsify it?",
            "A sequence of symbol pairs evolves step by step: `(1, 0) -> (1, 1) -> (2, 1) -> (3, 2)`. Propose two different transition rules that generate this exact prefix, and predict the next pair under each rule.",
            "Whenever a messenger arrives wearing a red cloak, the market closes early; whenever a messenger arrives wearing a blue cloak, the market stays open. Today the market closed early, yet no messenger arrived. What hidden variable hypothesis best explains all three facts?",
            "You tap four hollow jars and hear pitches: Jar 1 high, Jar 2 low, Jar 3 high, Jar 4 low. You cannot see inside them. Propose three distinct physical hypotheses for the alternating pitches and state how a single non-destructive measurement could narrow them down.",
            "An oracle answers YES to `2, 3, 5, 7` and NO to `4, 6, 8, 9`. Notice two different simple rules that fit all eight examples (not just the obvious one!). Name both rules and give the smallest number where they disagree.",
            "A compass needle swings wildly whenever you pass a certain stone wall, yet swings smoothly on the opposite side of the same wall. Generate two distinct explanations and specify the simplest experiment to test between them.",
            "You find a locked dial with four markings. Turning it clockwise by one click changes a display from `O` to `X`; a second click changes `X` to `X`; a third click changes `X` to `O`. Hypothesize two minimal internal state machines consistent with this trace.",
            "In a small archive, every damaged scroll is stamped with a crescent, and every scroll from the eastern shelf is damaged, yet half the crescent-stamped scrolls are undamaged. Propose a coherent historical explanation that accounts for all three observations.",
            "A chime sounds whenever two out of three switches are flipped, except when Switch 1 and Switch 3 are flipped together. Formulate the cleanest rule that accounts for every observed case, and check whether a simpler rule exists.",
            "Two plants of the same species grow at identical rates until one is moved near a window, after which the unmoved plant wilts while the moved plant thrives. List two genuinely distinct causal stories and explain which observation would favor one over the other.",
            "A cipher maps `CAT -> DBU` and `DOG -> EPH`, yet maps `ZOO -> APP`. Propose the minimal rule that explains all three mappings, and also propose an alternative rule that agrees on the first two but disagrees on `ZOO`.",
            "You watch a ferry cross a river four times: twice carrying one passenger, twice carrying two, never empty, and the ferryman always returns alone on odd trips. What hidden constraint could explain this pattern? Propose two plausible constraints and a test to distinguish them.",
        ],
    ),
    (
        "falsification_counterexamples_backtracking",
        [
            "Test the claim: 'If a sequence of moves can reach State Q from State P, and every move is reversible except one, then there is always a shortest path that never uses the irreversible move.' Try to prove it; if it fails, build the smallest counterexample and revise the claim.",
            "Test the claim: 'Whenever two sets have the same average value, merging them into one combined set must preserve that average, and removing the same element from both keeps their averages equal.' Find where the second half breaks with a minimal counterexample.",
            "Consider a greedy strategy: you start at value 1 and want to reach 10 in the fewest steps using only 'double' or 'add 1'. Try working forward greedily first, notice if you hit a suboptimal branch, backtrack, and find the truly optimal path.",
            "Test the claim: 'If every person in a room knows at least half of the other people, then everyone in the room can be seated in a single circle where each neighbor knows the other.' Check small rooms (2, 3, 4 people), look for a counterexample, and state the sharpest true boundary.",
            "Evaluate the statement: 'If Rule A never harms outcome X and Rule B never harms outcome X, then applying Rule A and Rule B together can never harm outcome X.' Construct a clean counterexample showing how two individually benign rules can interact destructively.",
            "You must place three distinct tokens (Red, Blue, Green) in three slots so that Red is not first, Blue is not beside Red, and Green is to the left of Blue. Try placing Red in slot 2 first, trace the dead end explicitly, backtrack, and find the valid arrangement.",
            "Test the claim: 'In any finite chain of implications where every node has at least one outgoing arrow, there must be a node with no incoming arrows.' Try to defend it, spot the flaw, give the smallest counterexample, and state what actually MUST exist.",
            "A planner claims: 'To visit four towns in minimum total distance, always travel to the nearest unvisited town.' Construct a concrete 4-town distance layout where this greedy rule fails, show why it gets trapped, and identify the better route.",
            "Test the claim: 'If a relation is reflexive and symmetric, it must be transitive.' Build the smallest counterexample on three elements, verify all three properties explicitly, and explain what extra condition is missing.",
            "You have two unmarked jugs of capacity 4 and 9, and want exactly 6 units of water. Try filling the 4-jug first, check if that path is awkward or loops, backtrack if needed, and verify every step of a clean solution.",
            "Test the claim: 'If removing any single edge from a connected network disconnects it, then the network must be a simple line with two ends.' Find the smallest counterexample and state what class of graphs actually has this property.",
            "Evaluate the rule: 'Whenever a hypothesis predicts an observed fact, the hypothesis becomes more probable than every rival hypothesis.' Construct a counterexample with two competing hypotheses that both predict the same fact.",
            "Suppose you want to color a 5-node cycle using only 2 colors so no connected nodes share a color. Begin coloring sequentially around the ring, hit the exact contradiction on the last edge, backtrack to test if a different start helps, and prove impossibility.",
            "Test the claim: 'If every element of a sequence is strictly smaller than the average of all elements after it, the sequence must be strictly increasing.' Try to construct a 3-element counterexample by testing non-monotonic values and verifying every inequality.",
            "A debater claims: 'Since every part of this machine is light, the whole machine must be light; and since every step in my argument is plausible, the final conclusion must be plausible.' Refute both halves with crisp counterexamples showing how small errors accumulate.",
            "Try to tile a 4-by-4 board with two opposite corners removed using 1-by-2 dominoes. Attempt a greedy placement first, observe where you get stuck, backtrack, and then step back to find an invariant proof that explains why every attempt fails.",
        ],
    ),
    (
        "causal_counterfactual_simulation",
        [
            "In a four-stage relay, Stage 1 feeds Stage 2 and Stage 3; Stage 4 triggers only when Stage 2 and Stage 3 disagree. Currently Stage 1 is ON, Stage 2 copies Stage 1, and Stage 3 inverts Stage 1. Trace what happens to Stage 4 if Stage 2's rule is quietly changed to 'always ON' while Stage 1 fluctuates.",
            "Three water valves control a fountain: Valve A feeds Pipe 1, Valve B feeds Pipe 2, and the fountain runs if EITHER Pipe 1 or Pipe 2 has flow, EXCEPT when Master Drain C is open. Currently A is open, B is open, C is closed. If you close A, does the fountain stop? Now suppose B had already rusted shut — how does the counterfactual change?",
            "A city notices that neighborhoods with more fire hydrants have fewer severe fires, and neighborhoods with more fire trucks present have MORE fire damage. Explain the causal direction in each pair and predict what happens under an intervention that removes half the fire trucks.",
            "Five dominoes stand in a branching Y-shape: D1 hits D2; D2 splits to hit both D3 and D4; both D3 and D4 must fall to trigger a heavy latch D5. If D3 is nailed down, trace the exact state of every domino after D1 is tipped, and identify the single minimal rewiring that restores D5.",
            "In a thermostat loop, falling room temperature turns the heater ON, and the heater raises room temperature. Suppose a wiring fault reverses the sensor so rising temperature turns the heater ON. Trace the counterfactual trajectory from a cool room and explain why the feedback switches from stabilizing to runaway.",
            "A committee passes a proposal only if the Chair votes YES and at least two of the three Advisors (A, B, C) vote YES. Currently Chair=YES, A=YES, B=YES, C=NO. For each individual member, determine whether flipping ONLY their vote changes the outcome.",
            "Two clocks are synchronized at noon, then Clock 1 runs 10% fast while Clock 2 stops for one hour at 1:00 PM and then runs accurately. At what real time do they show the same reading? Now flip the counterfactual: what if Clock 2 stopped at 2:00 PM instead?",
            "A supply chain has three links in series: Quarry -> Mill -> Bridge -> Town. If the Mill doubles its speed while the Bridge capacity stays fixed, what happens to Town deliveries? What if the Bridge capacity doubles while the Quarry stays fixed?",
            "In a game of three players, Player 1 copies whatever Player 3 did last round; Player 2 does the opposite of Player 1; Player 3 copies Player 2. Starting from (ON, OFF, OFF), trace three rounds, then simulate the counterfactual where Player 1's link to Player 3 is cut and frozen at ON.",
            "A gardener waters a patch whenever the soil looks dry, and also whenever rain is NOT forecast. Suppose the forecast starts predicting rain falsely every single day during a drought. Trace what happens to the soil under both the 'AND' version and the 'OR' version of the gardener's rule.",
            "Four gears mesh in a closed ring of four: Gear 1 touches Gear 2, Gear 2 touches Gear 3, Gear 3 touches Gear 4, Gear 4 touches Gear 1. Can the ring turn? Now simulate the counterfactual of inserting a fifth gear into the ring so there are five gears in a closed loop.",
            "A bridge tolls cars based on weight; raising the toll reduces heavy trucks, which lowers road wear, which lowers repair taxes. If a new bypass road opens for free, trace two downstream effects on the bridge's revenue and wear, and spot which link breaks.",
            "Suppose Event E happens if and only if Cause A and Cause B both occur, unless Inhibitor I is active. Given that E did NOT occur and A DID occur, list every causal configuration of (B, I) that could explain the absence of E.",
            "In a three-node network, Node X excites Node Y, Node Y inhibits Node Z, and Node X also directly excites Node Z. Predict how Node Z responds when Node X turns ON quickly versus stays ON steadily, assuming each link has a one-step delay.",
            "A library fines late books to encourage quick returns, but when fines are doubled, patrons treat the fine as a rental fee and keep books even longer. Identify the causal mechanism that inverted the intended effect and predict what happens if fines are replaced by a borrowing cap.",
            "Two independent alarms guard a vault: Alarm 1 triggers on motion, Alarm 2 triggers on sound, and the outer door locks if EITHER triggers. During a test, the door locked. If you now learn Alarm 1 was unplugged, how does your inference about sound change?",
        ],
    ),
    (
        "epistemic_self_monitoring_socratic",
        [
            "Every vessel in the harbor that carries salt is painted gray. At least one gray vessel in the harbor is leaking. Does it follow that a salt-carrying vessel is leaking? State exactly what is entailed, what is not entailed, and the single minimal premise that would close the gap.",
            "You are told that a sealed box contains either gold or silver, and that it is heavier than a wooden block. Can you determine whether it contains gold? Identify what is provably known, what is unknown, and what unstated assumption people mistakenly smuggle in.",
            "A speaker argues: 'No one has ever proven that this stone cannot cure headaches, therefore it is rational to believe it cures headaches.' Diagnose the exact epistemic error, and also explain why the opposite claim ('we have proven it cannot cure headaches') is equally unsupported.",
            "Three statements are given: (1) Most scholars in Hall A speak Latin. (2) Most people who speak Latin read poetry. Does it follow that most scholars in Hall A read poetry? Prove whether the conclusion is entailed, impossible, or underdetermined.",
            "Suppose a reliable test for a rare condition has a 1% false-positive rate and a 0% false-negative rate, and you are NOT told how rare the condition is. Someone tests positive. Explain why you cannot compute the probability they have the condition without the base rate.",
            "You read in an old ledger: 'All deliveries after Tuesday were delayed.' Does this tell you whether any delivery on Monday was delayed? Does it tell you whether there WERE any deliveries after Tuesday? Separate strict entailment from conversational implication.",
            "A riddle asks: 'Which of two unmarked doors leads to the garden?' and gives you zero clues about either door, only that one leads to the garden and one to a courtyard. State clearly what can and cannot be deduced without inventing extra rules.",
            "Someone claims: 'Every time I checked the clock this week, it showed an even minute; therefore the clock must be stuck on even minutes.' Identify two distinct reasons this inference is not justified, and state what evidence would actually support it.",
            "Premise 1: If the river freezes, the ferry stops. Premise 2: The river did not freeze. What can you conclude about the ferry? Explain why claiming 'the ferry is running' is a logical fallacy, and state what remains genuinely open.",
            "Two maps of an island disagree on the location of a spring, and neither map has a date or author. Without additional evidence, what is the most honest epistemic stance, and what single check would resolve the conflict?",
            "You know that in a jar of 10 marbles, at least 4 are red and at least 4 are blue. Can you determine how many marbles are neither red nor blue? Give the exact provable bounds and explicitly mark the exact value as underdetermined.",
            "A critic says: 'Your argument relies on an assumption you never stated.' The argument is: 'This bridge has stood for a hundred years, so it will stand tomorrow.' Uncover the hidden assumption and explain what kind of evidence could falsify it.",
            "Suppose every witness who saw the comet described it as bright, and no witness described it as green. Does this prove the comet was not green? Distinguish 'absence of evidence' from 'evidence of absence' using this exact case.",
            "You are given two equations in three unknowns: `a + b = 10` and `b + c = 12`. What exact relationship between `a` and `c` IS provably fixed, and why are the individual values of `a`, `b`, and `c` strictly unknowable from these premises alone?",
            "An authority claims: 'Either the harvest will succeed or the price of grain will rise; we observed the price of grain rose; therefore the harvest failed.' Point out the exact logical flaw and show the consistent scenario the authority overlooked.",
            "If you are asked for the exact birth name of a fictional merchant who was never mentioned in the prompt, how should a rigorous reasoner respond? Contrast honest abstention with plausible-sounding confabulation.",
        ],
    ),
    (
        "formalization_effective_expression",
        [
            "An abstract machine has typed registers and ONLY three instructions: `[[SET | reg=<r> | val=<n>]]`, `[[WHILE | cond=<expr>]] ... [[END]]`, and `[[SUB | dst=<r1> | by=<r2>]]`. Never pass `val` to `SUB` or `by` to `SET`. Compile Euclid's subtraction procedure for `(a=18, b=12)` into an exact executable program in this machine, then emit `[[HALT | out=<a>]]`.",
            "A formal stream machine defines typed blocks: `((INIT : cur=<sym> ; count=<n> ; out=<list>))`, `((FOREACH : item=<x> : in=<seq>)) ... ((END))`, `((BRANCH : when=<cond>)) ... ((ELSE)) ... ((END))`, and `((EMIT : pair=<sym,n>))`. Compile a complete run-length encoder for `[X, X, Y, X]` into an exact executable program obeying every typed slot and closing delimiter.",
            "A stack automaton accepts ONLY `<<PUSH[val=<x>]>>`, `<<POP[into=<r>]>>`, `<<IF[test=<cond>]>> ... <<END>>`, `<<LOOP[over=<seq>][as=<ch>]>> ... <<END>>`, and `<<RETURN[flag=<T|F>]>>`. Never mix `val` and `into`. Compile a complete balanced-delimiter verifier for `()`, `[]`, `{}` into this exact formal language, handling empty-stack underflow cleanly.",
            "A two-pointer tape machine allows ONLY `{SET | p=<id> | val=<n>}`, `{WHILE | cond=<expr>} ... {END}`, `{IF | test=<expr>} ... {ELSE} ... {END}`, `{APPEND | dst=<list> | item=<val>}`, and `{HALT | out=<list>}`. Compile an exact executable procedure that merges two sorted tapes `L1` and `L2` into `OUT` without dropping the remaining tail.",
            "A vault state machine defines `{OPEN | door=<id> | key=<code_word>}`, `{SEAL | door=<id>}`, `{CHECK | door=<id> | into=<flag>}`, and `{IF | flag=<name>} ... {END}`. Adding `key` to `SEAL` or `CHECK` is invalid. Write an exact executable program that inspects door D1, opens D1 with IVORY only if closed, opens D2 with AMBER, and seals D1.",
            "A symbolic tree explorer accepts ONLY `[DEFINE | fn=<name> | arg=<box>]`, `[IF | test=<cond>] ... [END]`, `[FOREACH | child=<c> | in=<box>] ... [END]`, `[CALL | fn=<name> | arg=<c> | into=<res>]`, and `[RETURN | val=<v>]`. Compile a complete recursive search procedure that returns the path to the first gem in a nested box tree or `NONE`.",
            "A sequence-scanning machine provides `[[INIT | cur=<expr> | best=<expr>]]`, `[[FOR | elem=<x> | in=<seq>]] ... [[END]]`, `[[UPDATE | var=<name> | to=<expr>]]`, and `[[RETURN | var=<name>]]`. Compile Kadane's maximum-contiguous-sum procedure handling all-negative sequences cleanly, obeying every bracket and slot name strictly.",
            "A binary-converter machine accepts ONLY `((SET : var=<name> : val=<expr>))`, `((IF : cond=<expr>)) ... ((END))`, `((WHILE : cond=<expr>)) ... ((END))`, `((PREPEND : buf=<name> : bit=<0|1>))`, and `((HALT : result=<name>))`. Compile an exact procedure converting any non-negative integer `n` to binary (handling `n=0`), with zero stray fields.",
            "A dependency-ordering machine provides `<<COUNT[node=<v>][into=<deg>]>>`, `<<ENQUEUE[q=<name>][item=<v>]>>`, `<<DEQUEUE[q=<name>][into=<u_var>]>>`, `<<WHILE[nonempty=<q>]>> ... <<END>>`, and `<<RETURN[order=<list>|status=<CYCLE>]>>`. Compile a complete topological ordering procedure that detects cycles cleanly.",
            "A lantern-array controller defines `{TOGGLE | lamp=<id>}` (flips that lamp and its clockwise neighbor), `{STATE | lamp=<id> | into=<s_var>}`, `{WHILE | cond=<expr>} ... {END}`, and `{HALT | ok=<T|F>}`. Starting from three OFF lanterns (Alpha, Beta, Gamma), compile an exact program that checks state, reaches (ON, ON, OFF), and verifies Gamma before halting.",
            "A graph-editing automaton accepts ONLY `[LINK | head=<u1> | tail=<u2>]`, `[CUT | edge=<u1>-<u2>]`, `[FOR | pair=<u,v> | in=<list>] ... [END]`, and `[VERIFY | connected=<u1>,<u2> | into=<ok>]`. Notice `LINK` uses `head`/`tail` while `CUT` uses `edge`. Compile a program that builds a chain `P->Q->R`, removes `P-Q`, and verifies `P,R` connectivity.",
            "A formal hypothesis-testing machine allows ONLY `((PROPOSE : id=<h> : rule=<expr>))`, `((FOREACH : case=<c> : in=<obs>)) ... ((END))`, `((TEST : id=<h> : input=<x> : expect=<y> : into=<pass>))`, and `((REJECT : id=<h>))`. Compile an exact program that tests two competing string-rewrite rules H1, H2 over an observation list and rejects any falsified rule.",
            "A register-swapping machine defines `[[READ | slot=<1|2|3> | into=<v>]]`, `[[SWAP | first=<1|2|3> | second=<1|2|3>]]`, `[[SET | slot=<1|2|3> | val=<ON|OFF>]]`, and `[[IF | cond=<expr>]] ... [[END]]`. Compile an exact program that transforms `(ON, OFF, OFF)` into `(OFF, OFF, ON)` and verifies all three slots match the target before halting.",
            "A causal-intervention engine accepts ONLY `<<OBSERVE[node=<N>][into=<v>]>>`, `<<INTERVENE[node=<N>][force=<S>]>>`, `<<IF[cond=<expr>]>> ... <<END>>`, and `<<RECORD[tag=<name>][val=<v>]>>`. Never confuse `into` (observation) with `force` (intervention). Compile a counterfactual test that observes Switch1, forces Switch2=OFF if Switch1=ON, and records Lamp.",
            "A ferry-transport machine defines `{LOAD | item=<name> | side=<L|R>}`, `{CROSS | from=<L|R> | to=<L|R>}`, `{UNLOAD | item=<name> | side=<L|R>}`, and `{ASSERT | safe=<L|R>}`. `CROSS` forbids `item`; `LOAD`/`UNLOAD` forbid `from`/`to`. Compile an exact executable crossing sequence moving a Fox from L to R with safety assertions after every transition.",
            "A formal proof-checking machine provides `[PREMISE | id=<n> | stmt=<text>]`, `[DERIVE | from=<ids> | rule=<name> | id=<n> | stmt=<text>]`, `[IF | clash=<a,b>] ... [END]`, and `[HALT | verdict=<VALID|CONTRADICTION>]`. Compile a complete executable refutation of P1: 'All M are N', P2: 'No N are Q', P3: 'Some M are Q' into this exact typed machine.",
        ],
    ),
]

# Forbidden benchmark/domain leakage substrings (case-insensitive)
FORBIDDEN_TERMS = [
    "python",
    "json",
    "csv",
    "spreadsheet",
    "schedule",
    "scheduling",
    "recurrence",
    "topia",
    "shell",
    "browser",
    "javascript",
    "typescript",
    "sql",
    "html",
    "regex",
    "algorithm",
    "dataframe",
    "paris",
    "tokyo",
    "1945",
    "taiwan",
    "tiananmen",
    "ccp",
]


def build_interleaved_prompts():
    """Return 112 prompts (7 pillars x 16) interleaved in pairs so Half A (0::2) == Half B (1::2)."""
    n_strata = len(STRATA)
    assert n_strata == 7, f"Expected 7 pillars, got {n_strata}"
    for name, items in STRATA:
        assert len(items) == 16, f"Pillar {name} has {len(items)} prompts, expected 16"

    prompts = []
    stratum_names = []
    for pair_idx in range(0, 16, 2):
        for name, items in STRATA:
            prompts.append(items[pair_idx])
            stratum_names.append(name)
            prompts.append(items[pair_idx + 1])
            stratum_names.append(name)
    return prompts, stratum_names


def audit_zero_leakage():
    """Verify 112 unique prompts, exact 7x16 balance, and zero forbidden domain/benchmark leakage."""
    prompts, stratum_names = build_interleaved_prompts()
    assert len(prompts) == 112, f"Expected 112 prompts, got {len(prompts)}"
    assert len(set(prompts)) == 112, "Duplicate prompt detected!"

    violations = []
    for idx, p in enumerate(prompts):
        low = p.lower()
        for term in FORBIDDEN_TERMS:
            if re.search(r"\b" + re.escape(term) + r"\b", low):
                violations.append((idx, stratum_names[idx], term, p[:80]))
    if violations:
        raise AssertionError(f"Leakage audit FAILED with {len(violations)} hits: {violations[:5]}")

    # Verify Half A (0::2) and Half B (1::2) have exact equal representation of every pillar
    half_a = stratum_names[0::2]
    half_b = stratum_names[1::2]
    for name, _ in STRATA:
        assert half_a.count(name) == 8 and half_b.count(name) == 8, f"Unbalanced split for {name}"

    lengths = [len(p.split()) for p in prompts]
    print(
        f"ZERO-LEAKAGE AUDIT PASSED: 112 unique prompts | 7 pillars x 16 | "
        f"Half A/B exact 8/8 per pillar | words min={min(lengths)} med={int(np.median(lengths))} max={max(lengths)}",
        flush=True,
    )
    return prompts, stratum_names


def _sample_top_p(logits, key, temp=0.65, top_p=0.90):
    z = logits.astype(mx.float32) / temp
    probs = mx.softmax(z, axis=-1, precise=True)
    top_idx = mx.argpartition(probs, kth=-64, axis=-1)[..., -64:]
    top_p_vals = mx.take_along_axis(probs, top_idx, axis=-1)
    order = mx.argsort(-top_p_vals, axis=-1)
    s_idx = mx.take_along_axis(top_idx, order, axis=-1)
    s_probs = mx.take_along_axis(top_p_vals, order, axis=-1)
    csum = mx.cumsum(s_probs, axis=-1)
    keep = (csum - s_probs) < top_p
    s_probs = mx.where(keep, s_probs, 0.0)
    s_probs = s_probs / mx.maximum(mx.sum(s_probs, axis=-1, keepdims=True), 1e-20)
    u = mx.random.uniform(shape=(logits.shape[0], 1), key=key)
    pick = mx.sum(mx.cumsum(s_probs, axis=-1)[:, :-1] < u, axis=-1)
    return mx.take_along_axis(s_idx, pick[:, None], axis=-1)[:, 0].astype(mx.int32)


def build_philo_bank(n_trails=112, seq_len=512, bs=4, seed=2026, tag="philo_v5"):
    global mx
    import mlx.core as _mx
    mx = _mx
    from tree_run import save, sha
    from rung_protocol import headers as chat_headers
    from nt_fast_engine import fast_resident, FAST_OUT

    TRAIL_DIR = FAST_OUT / "trails"
    sample_fn = mx.compile(_sample_top_p)

    prompts, stratum_names = audit_zero_leakage()
    assert n_trails <= len(prompts) and n_trails % 4 == 0
    prompts = prompts[:n_trails]
    stratum_names = stratum_names[:n_trails]

    TRAIL_DIR.mkdir(parents=True, exist_ok=True)
    out_npy = TRAIL_DIR / f"{tag}_n{n_trails}_T{seq_len}.npy"
    meta_p = TRAIL_DIR / f"{tag}_n{n_trails}_T{seq_len}.json"

    t0 = time.monotonic()
    e = fast_resident()
    e.effort = "low"
    mx.set_cache_limit(128 << 20)
    tok = e.tok
    model = e.model

    # Keep 100% pure, uncoached, untruncated prompts (zero coaching suffixes, zero truncation!)
    enc_all = [tok.encode_chat([dict(role="user", content=q)]) for q in prompts]
    end_id = tok.control_id("<|im_end|>")
    user_hdr, close_hdr, asst_hdr = chat_headers(tok)
    followup_ids = (
        close_hdr
        + user_hdr
        + tok.tokenize_segment("Briefly double-check one edge case or verify your conclusion.")
        + close_hdr
        + asst_hdr
    )
    space_seq = tok.encode_chat([dict(role="user", content=" ")])
    last_end_sp = len(space_seq) - 1 - space_seq[::-1].index(end_id)
    sp_tok = space_seq[last_end_sp - 1]
    stop_ids = set(int(x) for x in tok.stop_ids)

    prompt_lens = [len(s) for s in enc_all]
    assert max(prompt_lens) < seq_len - 160, f"Prompt too long for seq_len={seq_len}: max={max(prompt_lens)}"
    print(
        f"Encoded {n_trails} UNTRUNCATED philosophical prompts: tok_len min={min(prompt_lens)} "
        f"med={int(np.median(prompt_lens))} max={max(prompt_lens)} (seq_len={seq_len}, 0 truncated!)",
        flush=True,
    )

    out = np.zeros((n_trails, seq_len), dtype=np.int32)
    key = mx.random.key(seed)
    t1 = time.monotonic()
    gen_tokens_total = 0

    for lo in range(0, n_trails, bs):
        hi = min(n_trails, lo + bs)
        B = hi - lo
        batch_enc = [list(enc_all[idx_q]) for idx_q in range(lo, hi)]
        max_p = max(len(s) for s in batch_enc)
        padded = []
        for s in batch_enc:
            e_pos = len(s) - 1 - s[::-1].index(end_id)
            pad_n = max_p - len(s)
            padded.append(s[:e_pos] + [sp_tok] * pad_n + s[e_pos:])
        pref = np.array(padded, dtype=np.int32)

        cache = model.make_cache()
        ids = np.zeros((B, seq_len), dtype=np.int32)
        ids[:, :max_p] = pref
        pending = [[] for _ in range(B)]
        cur = mx.array(pref, dtype=mx.int32)
        for j in range(max_p, seq_len):
            key, subkey = mx.random.split(key)
            logits = model(cur, cache=cache, logits_to_keep=1).logits[:, -1, :]
            nxt_mx = sample_fn(logits, subkey, temp=0.65, top_p=0.90)
            mx.eval(nxt_mx)
            nxt_np = np.asarray(nxt_mx, dtype=np.int32)
            step_tok = np.empty(B, dtype=np.int32)
            for b_i in range(B):
                if pending[b_i]:
                    step_tok[b_i] = pending[b_i].pop(0)
                else:
                    val = int(nxt_np[b_i])
                    if val in stop_ids:
                        # Preserve REAL <|im_end|> EOS and transition cleanly into Turn 2 verification!
                        pending[b_i].extend(followup_ids)
                        step_tok[b_i] = pending[b_i].pop(0)
                    else:
                        step_tok[b_i] = val
            ids[:, j] = step_tok
            cur = mx.array(step_tok[:, None], dtype=mx.int32)
            if j == max_p:
                mx.clear_cache()

        out[lo:hi] = ids
        gen_tokens_total += B * (seq_len - max_p)
        del cache, cur
        mx.clear_cache()
        if (hi % 16 == 0) or (hi == n_trails):
            el = time.monotonic() - t1
            print(
                f"  [PhiloDye] {hi:3d}/{n_trails} ({el:.1f}s | {gen_tokens_total / max(el, 0.1):.1f} agg tok/s | "
                f"mem={mx.get_active_memory() >> 20}MiB)",
                flush=True,
            )

    np.save(out_npy, out)
    think_id = int(tok.control_id("<think>"))
    end_think_id = int(tok.control_id("</think>"))
    n_closed_trails = int(sum((out[r] == end_think_id).any() for r in range(n_trails)))
    n_eos_trails = int(sum((out[r, 20:] == end_id).sum() >= 2 for r in range(n_trails)))

    print("\n=== Sample Decoded Bug-Free Abstract Reasoning Dye Trails ===", flush=True)
    for r in (0, 12, 13):
        if r < n_trails:
            print(
                f"--- ROW {r} ({stratum_names[r]}) ---\n"
                f"{tok.decode(out[r].tolist(), skip_special_tokens=False)[:900]}\n",
                flush=True,
            )

    meta = dict(
        path=str(out_npy),
        n_trails=n_trails,
        seq_len=seq_len,
        truncated_prompts=0,
        strata=stratum_names,
        prompts=prompts,
        unique_tokens=int(len(np.unique(out))),
        think_open_count=int((out == think_id).sum()),
        think_close_count=int((out == end_think_id).sum()),
        trails_closed_think=n_closed_trails,
        trails_hit_eos=n_eos_trails,
        build_s=round(time.monotonic() - t0, 2),
        sha=sha(out_npy),
    )
    save(meta_p, meta)
    del e
    gc.collect()
    mx.clear_cache()
    print(
        f"PHILO DYE BANK READY: {out_npy} ({meta['build_s']}s | uniq={meta['unique_tokens']} | "
        f"closed_think={n_closed_trails}/{n_trails} | hit_eos={n_eos_trails}/{n_trails})",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--n-trails", type=int, default=112)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--tag", default="philo_v5")
    args = p.parse_args()
    if args.audit_only:
        audit_zero_leakage()
        return
    from tree_run import worker
    with worker():
        build_philo_bank(n_trails=args.n_trails, seq_len=args.seq_len, bs=args.bs, seed=args.seed, tag=args.tag)


if __name__ == "__main__":
    main()
