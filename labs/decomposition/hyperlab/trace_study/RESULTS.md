# What the 10B trace experiment established

**A small amount of Python calibration changed which programming tasks survived extraction.** Two separate 16-example Python collections each recovered the same six problems that the unaugmented selector missed. Each resulting checkpoint passed 16 of 21 screened functions. The current 6B also passed 16. The existing 10B passed 15. These differences give no reason to promote a new model on size or score alone.

[Compare individual answers offline](../../out/neuron_tree/nt_fast/hyperlab/trace_study_v1/compare.html) · [All score tables](../../out/neuron_tree/nt_fast/hyperlab/trace_study_v1/comparison.md) · [Per-item evidence](../../out/neuron_tree/nt_fast/hyperlab/trace_study_v1/evidence.json) · [Reproduction](AGENTS.md)

## What actually changed

All ten new checkpoints use the same quantized 35B parent, shared backbone, PLE, 40 layers, 32,768 routed channels per layer, four-channel minimum per expert and dense six-bit packing. Each keeps 1,310,720 of 5,242,880 routed channels. The experiment counts 9.9956B logical parameters including the common backbone under HyperLab’s accounting convention. The packed files contain the expert weights and depend on the common runtime. Running them requires HyperLab and the shared backbone.

The shared scoring inputs include the original 179 trajectories and previously computed pullback statistics. The existing calibration crop remains identical in every arm. A new collection contributes one third of the normalized score mass in every layer. The teacher saw the full demonstration, including its end. For each 16-example arm the scoring pass used 8,192 sampled response positions in total. We took the first 16 complete answers from 24 prompts per collection, without grading the demonstrations for correctness. The mixed arm reused six programming, five deduction and five counterexample traces.

The solver rebuilt the surviving weights on the same 32,768 original split-A positions across all new models. No recovery examples or new demonstration tokens entered that fit. The selected channels and resulting reconstructed weights change together. The experiment cannot identify individually necessary neurons. The existing 6B and 10B checkpoints use the older recovery recipe and serve as reference points.

## Fresh evaluation

All numbers count correct answers. Python requires an executable named function passing both HumanEval and HumanEval+ checks. Eleven screened tasks used the original prompt, and ten used new descriptions. The primary logic tasks mix prose and program presentations. The extra 24 problems were generated after observing ceiling effects in the original baselines. Treat them as exploratory.

| Model or added traces | Python /21 | Deduction /24 | Counterexamples /24 | Hard ordering /12 | Hard counterexamples /12 |
|---|---:|---:|---:|---:|---:|
| 35B parent | 19 | 24 | 23 | 10 | 11 |
| Existing 10B | 15 | 23 | 24 | 7 | 12 |
| Existing 6B R2 | 16 | 24 | 23 | 9 | 12 |
| U17D 2.96B, both formats | 0 | 0 | 0 | — | — |
| No extra traces | 10 | 24 | 22 | — | — |
| General explanations | 0 | 23 | 23 | 1 | 5 |
| Python | 16 | 23 | 24 | 6 | 11 |
| Deduction | 2 | 24 | 23 | 9 | 12 |
| Counterexamples | 4 | 23 | 23 | 11 | 12 |
| Mixed | 16 | 22 | 24 | 8 | 12 |
| Second Python collection | 16 | 24 | 24 | — | — |

The control with general explanations was destructive. It lost all ten Python successes of the original selector. It could still handle 23 of 24 short logic questions expressed as code. On the harder set it failed to finish 11 of 24 answers. A comparison against that control alone would exaggerate how much Python calibration helped.

Against the unaugmented selector, the first Python collection gained seven passes and lost one. The second gained six and lost none. The unadjusted two-sided paired exact probabilities are 0.070 and 0.031. These are exploratory comparisons on the same 21 questions, with multiple variants and correlated tasks. The two banks used separate interventions and shared the evaluation questions. The strongest evidence is the consistency in which functions were recovered.

The two programming masks shared 91.6% of retained channels. They added 128,782 of the same channels beyond the unaugmented model, compared with 29,905 shared additions between Python and general explanations. An illustrative uniform draw preserving each layer and expert’s number of additions would predict about 82,480 between the two Python masks. That comparison ignores shared differences in underlying channel importance.

On the nearby-numbers task the deduction-selected model sorted the inputs and compared neighbors, then omitted required punctuation and indentation. The general control repeated an import. The Python-selected model wrote working code. Across the 21 tasks the Python variant produced 18 completed, parseable functions. The control completed six replies and only three parsed. **The gain includes the ability to finish and express a solution.** It does not isolate a new reasoning algorithm.

U17D used the same prompt token IDs and a second run with its native reasoning-off format. On the 69 screened cases, unfinished outputs dropped from 68 to 13. Many direct replies echoed the requested format, including the literal letters “a, b”. Strict success remained zero. This is one standalone BF16 checkpoint with a different tokenizer mapping, depth and PLE configuration. It does not characterize every 3B model.


## Multi-turn regressions

These are the existing greedy HyperLab tasks, with isolated tool subprocesses. The mixed-skill X6 case involves Simpson’s paradox. That entity appears in two counterexample demonstrations, so X1–5 is the primary comparison. A six-word import overlap with the separate Topia source also surfaced. Topia is not scored here.

| Added traces | V /12 | X1–5 /5 | All X /6 | Micro /18 | Code repair /2 | Clean abstentions /6 |
|---|---:|---:|---:|---:|---:|---:|
| General | 6 | 0 | 0 | 10 | 0 | 1 |
| Python | 11 | 2 | 3 | 11 | 2 | 2 |
| Deduction | 7 | 1 | 2 | 14 | 0 | 1 |
| Counterexamples | 6 | 2 | 3 | 12 | 0 | 1 |
| Mixed | 9 | 2 | 2 | 12 | 1 | 2 |

The Python and mixed models both fixed the V11 discount function and passed all three unit tests. Only mixed passed V9 among these five. Counterexample demonstrations produced the best harder ordering result but a weak V score. All five had zero direct trivia leaks. The remaining four or five responses per model were classified as confused rather than clean refusals.

## Evaluation limits

- The two packs contain different instances but share problem templates. HumanEval is public and may have been seen by the teacher. The rephrased questions preserve the original function names. They test presentation transfer, not a new algorithm family.
- Screening used six-word body matches, five-word prompt matches, three-content-word matches and function names against 305 source records and 80 selected demonstrations. Three Python items were excluded for matching names, including the ordinary words “maximum” and “monotonic”. All 24 scores remain in the comparison table. The original recovery rows are outside this screening and were excluded from the new fits.
- Numeric graders accept separators between bits. The follow-up grader honors an explicit correction or an answer alone on the final line. Both fixes followed transcript inspection and were applied across models. They changed the general control by three primary passes, the 6B by one follow-up pass and mixed by two follow-up passes. No new models were tuned against these examples. A nonterminating run counts as a failure.
- The [EvalPlus runner](https://github.com/evalplus/evalplus/blob/master/evalplus/evaluate.py) uses physical test execution. The wrapper rejects unsupported imports and unsafe operations. One original Python-bank reply attempted an unsupported SymPy import. All canonical solutions passed and wrong-function controls failed.
- Both original and reconstructed checkpoints are reported at their actual complexity. The existing R2 6B and dense 10B keep the same number of routed channels. Their within-channel weight densities differ. Parameter count alone does not explain the differences in pass rates.
- We did not train a conventional distilled student. The data cannot establish a lower distillation cost or superiority to training. Neither the mask comparison nor response quality proves that an individual neuron is necessary. Each dose changes many channels and their downstream reconstruction.


## How many additional examples?

The follow-up held the Python batch fixed at 24 prompts, scoring the same 21 screened ones. Each extra demonstration supplied 512 sampled positions. The entire demonstration collection received the same one-third share of selection weight at every nonzero dose. A single example therefore had substantial leverage.

| Additional demonstrations | Positions scored | Python /21 | Gained vs zero | Lost vs zero |
|---|---:|---:|---:|---:|
| 0 | 0 | 10 | — | — |
| 1 | 512 | 15 | 8 | 3 |
| 4 | 2,048 | 16 | 7 | 1 |
| 8 | 4,096 | 16 | 7 | 1 |
| 16 | 8,192 | 16 | 7 | 1 |

The first donor asked the teacher to transpose a ragged spreadsheet. Its mask swapped 229,245 of the 1,310,720 retained routed channels. This is a single ordered series. It does not tell us whether an arbitrary single example would work, or how the smaller banks perform outside Python. At both endpoints, switching from the original batch of 36 to 24 changed two individual Python outcomes in opposite directions, leaving the totals unchanged. Small differences need a repeat.

## Decision

Keep the current 6B and 10B as references. Preserve the experimental Python and mixed checkpoints for comparisons. The value demonstrated here is selective preservation with a small additional calibration budget. Broad capability, exact neuron necessity and reliable generalization across problem structures remain open.

The most informative next comparison is between correct Python solutions and format-matched code that does not solve the problem. Use disjoint new function families and multiple one-example choices. Record completed replies, parseable functions, executable tests and cross-skill losses separately. This tests how much of the effect comes from programming syntax versus the operation demonstrated.

## Artifacts

Ten new packed expert checkpoints remain on the Studio under `~/Cale_Experimentation/labs/decomposition/out/neuron_tree/nt_fast/hyperlab/ckpts/trace_v1_*`. They occupy 104.76 GB in total, excluding fit caches. The original models were left intact. The local output directory contains the masks, verified hashes, model replies, grades and paired counts. Timings in the tables refer to batched decoding on the Studio. They do not estimate single-user latency. No deployment or default checkpoint changed.

