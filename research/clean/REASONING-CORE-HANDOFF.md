# Reasoning Engine Extraction — Session Handoff (Equivalence-First Reset)

> **Purpose:** Self-contained handoff so a fresh session can immediately continue extracting a pure **Reasoning + Reading + Fact-Lookup Engine** from `Qwen3.5-2B` (and later `Kimi K3.1 Pro 2.8T`) **mathematically**, without blind percentage pruning or misleading home-made quizzes.
> **Companion Living Docs:** [NEURON-TREE-THEORY.md](NEURON-TREE-THEORY.md) | [COMPONENT-BARS.md](COMPONENT-BARS.md) | [ROADMAP.md](ROADMAP.md) | [DEFINITIONS.md](DEFINITIONS.md)

---

## 1. Core Goal & Hard Guiding Law

We want to extract the smallest possible **pure Reasoning & Reading Engine** from a large frozen model purely from its weights, pairing it with external fact lookup so memorized encyclopedia trivia leaves the weights while real intelligence stays intact.

> [!IMPORTANT]
> **The Hard Equivalence Law (No Blind Percentage Pruning!):**
> Never pick arbitrary size targets (`75%` cut, `500M`, `50M`, `20M`) and hope the model survives. Flip the problem around:
> 1. **Lock the Equivalence Bar first:** On **Reasoning & Reading** (code, math, logic, reading any passage in front of it, writing search queries, general grammar), the extracted engine must stay **functionally identical to untouched `Qwen 2B`** (`98%–99%+` word-for-word next-choice match, tiny prediction mismatch, aligned internal signals).
> 2. **Let exact weight math tell us the natural size** of every single rung, cross-word bridge, hallway width, and dictionary table at that equivalence bar.
> 3. **Where it is allowed (and wanted) to differ:** Pure memorized encyclopedia trivia (facts not present in the prompt) — where it should hesitate cleanly, trigger external search, and then read the retrieved passage identically to (or better than) untouched `Qwen 2B`.

---

## 2. What Is Already Proven (Verified Raw Numbers — Honest Scope)

### A. Pure-Weight Leaf vs. Hinge Separation (`rcore_stage1` & `rcore_stage2`, Rungs `14–22`)
- **Pure-weight scoring (zero probing, zero text, `0.0` determinism, exact wire-rescaling & shuffle invariance):** Scoring every switch across all `24` rungs (`147,456` switches) by **cross-word bridge vs. direct exit push**, **broad vs. spiky exit focus**, and **downstream tree fan-out** cleanly separated single-word encyclopedia leaves (`"magnetic"`, `"limited"`) from thinking hinges.
  - *Critical proven twist:* Never penalize rare switch opening rates blindly — rare sharp switches split into spiky encyclopedia leaves AND rare sharp math/code hinges (cutting rare switches crashed Math from `88% → 4%`).
- **Cutting encyclopedia leaves genuinely beat untouched `Qwen 2B` on brand-new reading:**
  - Deleting `50%` (`27,648`) of switches in Rungs `14–22` (zero training, zero repair) lifted brand-new unmemorizable open-book reading from **`71.9%` → `84.4%–87.5%`** (`+12.5` to `+15.6` points above untouched `2B`), because silencing memorized single-word habits stops them from shouting over the fresh document in front of the model.
  - Deleting `87.5%` (`48,384 / 55,296` switches) in Rungs `14–22` held open-book fact reading at **`93.0%`** and brand-new reading at **`81.2%`** (`+9.3` points above untouched `2B`), while sharpening forgotten-fact hesitation (`0.645 → 0.838`) so automatic search recovered **`84.2%–89.5%`**.
  - Deleting the exact same weight energy of predicted **Thinking Hinges** crashed open-book reading to **`14.0%`** at `50%` cut and **`0.0%`** at `75%–87.5%` cut.
  - *Honest caveat:* That `+12.5` to `+15.6` point jump was measured on a small `32`-item custom suite, and unaided multi-step Math (`100% → 4%`) and Code (`35% → 5%–10%`) collapsed at `75%–87.5%` cut under naive isolated 1-rung repair.

### B. Whole-Model Mesh Direction Discovery (`rcore_stage3` Round 1, Real `Qwen3.5-2B` Weights)
- **Exact standalone carved engine verified (`0%-cut` Identity Gate PASSED):** Our standalone physically-shrunk model architecture reproduces untouched `Qwen3.5-2B` at **`100.0%` word-for-word match** across all `24` hybrid rungs (`0` architectural bugs).
- **The 24-rung Condensed-Spine vs. Split-Off-Leaf geometry is real purely from weights:**
  - Measuring centered active directions across our pure-weight 24-rung tree confirmed Shonu's exact geometric prediction: **`26.1` active directions** at entry (Rung `0`) → **narrows to `21.9`** in the middle thinking canyon (Rung `8`) → **fans out to `33.3`** at peak specialist leaf fan-out (Rung `18`) → **focuses back down to `13.7`** at exit (Rung `22`).
  - Globally across all `24` rungs, **`95.9%`** of centered highway energy sits in `1,024` lanes, **`90.2%`** in `512` lanes, **`85.3%`** in `320` lanes, and **`74.8%`** in just `128` lanes.
- **Exact `Qwen3.5-2B` 4-Organ Weight Anatomy (`1,882M` total text weights):**
  1. **Dictionary table (`248,320` words × `2,048` lanes):** `509M` weights (`27%`)
  2. **24 Cross-Word Bridges (`18` rolling-memory + `6` full-attention):** `467M` weights (`25%`)
  3. **All `24` Rungs of Neuron Switches (`147,456` switches):** `906M` weights (`48%`; Stage 1–2 only touched `340M` in Rungs `14–22`)

---

## 3. Four Traps Caught in Round 1 (Do NOT Repeat!)

We stopped Round 1 early because it exposed four exact root causes cleanly:

1. **Blindly stacking arbitrary percentage cuts across all 4 organs at once (`405M` tier hit `0%` gibberish):** Guessing `50%` hallway width + `75%` bridges + `67%` switches + `26%` dictionary all together destroyed equivalence immediately without showing which single organ caused the crash.
2. **Breaking the model's trained word-splitting rules:** Trimming the dictionary and falling back to greedy left-to-right byte splitting shattered everyday English words (`"Reference"`, `"Question"`) into token sequences `Qwen 2B` had never seen in training. **Rule going forward:** Never break trained word-splitting order — compress the dictionary strictly via split-preserving methods (low-rank internal table compression keeping all token IDs intact, or exact merge-faithful trimming that never re-splits kept English/code/math words).
3. **Unaligned branch rows in sequential rung-to-rung repair:** Round 1 took the top `1,024` facets sorted *separately* at each rung, so Row `i` of Rung `r-1` did not match Row `i` of Rung `r` — adding unmatched random drift onto the next rung (`85.9% → 54.7%` on 2-hop reading!). **Fix:** Propagate **one single consistent pure-weight anchor bank** through *both* the untouched `2B` model and the carved core rung-by-rung so Row `i` is always the exact same physical branch at every rung.
4. **Home-made repetitive quiz templates hide real brain damage:** On `1.2B` (`75%` of all `24` switch rungs cut), the model scored `85.9%` on one repetitive 2-hop template while scoring **`0.0%` on actual math, logic, and code** (and broken English). Never steer engineering using custom template quizzes!

---

## 4. Exact Step-by-Step Playbook for the Next Session

### Step 1 — Surgical 4-Organ Equivalence Autopsy (Zero Blind Percentages, ~5 Minutes on GPU)
Grade **each of the 4 organs completely on its own** strictly against **Tier-0 Exact Equivalence to untouched `Qwen 2B`** (exact prediction mismatch + word-for-word top-choice agreement on real unseen `code`, `math`, `prose`, `foreign`, and `weird` passages):
1. **Organ A Solo — Per-Rung Switch Equivalence Map (`Rungs 0 → 23`):**
   - Measure each individual rung `r` on its own (and then jointly with matched-branch repair) to find the **exact natural keep-count `M_keep(r)`** that holds `>= 99%` / `>= 97%` equivalence on Code + Math + Open-Book Reading while letting trivia leaves go.
   - *Directly answers:* How much of early Rungs `0–3` and middle Rungs `4–13` is truly required vs. late Rungs `14–22`?
2. **Organ B Solo — Individual Cross-Word Bridge Head & Rung Equivalence Map (`467M`):**
   - Measure the exact equivalence cost of dropping each individual Attention/DeltaNet head (and each whole rung) on Code, Math, and Open-Book Reading vs. Closed-Book Trivia.
   - *Directly reveals:* Which specific heads are irreplaceable copy/logic bridges vs. zero-cost redundant or trivia heads.
3. **Organ C Solo — Hallway Width Equivalence Curve (`2,048 → 1,536 → 1,024 → 768 → 512 → 256`):**
   - Compress hallway width *alone* (with intact word-splitting, bridges, and switches) both raw and with exact matched-branch rung-to-rung repair to find the true lossless hallway dimension.
4. **Organ D Solo — Split-Preserving Dictionary Compression (`509M`):**
   - Test **zero-split-breakage compression**: (a) pure-weight low-rank factorization of the full dictionary table (`248,320 × k × 2,048`) so **zero word-splitting rules change**, and (b) exact merge-faithful trimming that keeps `100%` of English/Code/Math merges intact.

### Step 2 — Derive the True Matched-Branch Multi-Rung Equivalence Solver
- Propagate one consistent pure-weight branch bank (derived purely from the frozen dictionary rows + static attention weight resonance — zero external text!) rung-by-rung through *both* untouched `Qwen 2B` and the carved core.
- At every rung `r = 0 → 23`, co-adapt surviving outgoing wires + surviving incoming message doors (and bridge output projections!) on the **exact matched branches** to actively cancel upstream drift and preserve `>= 98%–99%` functional equivalence on reasoning and reading.
- Also address the known pure-weight map gap from [NEURON-TREE-THEORY.md](NEURON-TREE-THEORY.md) (`0.381` Rung-22 pair correlation from v1's single-rung QK window -> enrich pure-weight multi-rung branch routing using deeper full-attention weights `Rungs 7, 11, 15, 19`).

### Step 3 — Combine Only Proven Equivalence-Preserving Cuts (No Guessed Numbers!)
- Set explicit equivalence budgets (`99%` equivalent twin, `97%` equivalent core, `95%` tight core) and allocate parameter cuts **strictly where the mathematical equivalence cost is lowest** across all 4 organs together.

---

## 5. Benchmark & Testing Discipline (Two-Tier Standard)

- **Tier 0 — Exact Mathematical Equivalence Ruler (Used Throughout Engineering — ZERO Toy Quizzes!):**
  Always grade directly against untouched `Qwen3.5-2B` on real, diverse, unseen sequences (code, math, prose, foreign structure, high-tension stress):
  1. Exact prediction mismatch (`0.00` = identical twin; if it spikes, stop immediately and diagnose the math).
  2. Word-for-word top-choice match (`%` exact token agreement with untouched `Qwen 2B`).
  3. Live internal highway & surviving-switch alignment (never trust averages alone).
- **Tier 1 — One Clean Real-World Public Benchmark Run at the End (Only After Tier 0 Passes!):**
  Replace custom hand-written templates with real public reasoning & reading suites covering every faculty:
  1. **Multi-Step Math:** `GSM8K` (real free-form multi-step word problems).
  2. **Real Coding:** `HumanEval` / `MBPP` (unit-test execution) + `CRUXEval` (real code tracing).
  3. **Open-Book Reading, Distractors & Honest Refusal:** `SQuAD v2` (includes unanswerable questions) + `HotpotQA` (real Wikipedia 2-hop) + `DROP` (reading + arithmetic).
  4. **Deductive & Algorithmic Logic:** `ARC-Challenge` + `BBH` (boolean expressions, tracking shuffled objects, formal fallacies).
  5. **Fact Eviction + External Lookup Recovery:** `TriviaQA` closed-book (should drop sharply as encyclopedia leaves vanish) vs. open-book with real retrieval (should match or beat untouched `Qwen 2B`).

---

## 6. Under the Hood (Code, Branch & Cluster Details)

- **Active Git Branch:** `feat/rcore-oblivion-extractor` (branched cleanly off `feat/reasoning-core-track` commit `a64b255`; separate worktree `/Users/shonusengupta/Cale_Reasoning_Core` owns `feat/reasoning-core-track` so stay on `feat/rcore-oblivion-extractor` or create a fresh branch off it).
- **Existing Code in `research/clean/neurons/m1_llm/`:**
  - [rcore_stage1_24rung_explorer.py](neurons/m1_llm/rcore_stage1_24rung_explorer.py) & [rcore_stage2_extractor_and_router.py](neurons/m1_llm/rcore_stage2_extractor_and_router.py) — Verified Stage 1–2 pure-weight Hinge-vs.-Leaf anatomy & Rungs `14–22` sweep (outputs in `research/clean/neurons/out/m1_llm/rcore_stage{1_24rung_anatomy,2_lookup_core}.json`).
  - [rcore_whole_model_carver.py](neurons/m1_llm/rcore_whole_model_carver.py) — Standalone physically-shrunk `CarvedReasoningCore` (passed `0%-cut` `100.0%` top-1 identity check vs. HF `Qwen3.5-2B`!) + centered-canyon Mesh Spine geometry (`compute_mesh_spine_geometry`, `score_bridge_heads_and_rungs_pure_weight`). **Known TODOs inside this file:**
    1. Speed up `CarvedDeltaNet.forward` `5×–10×` by calling `transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule` instead of the Python `for t in range(T)` loop.
    2. Replace `per_rung_facets_cache`'s unaligned `Delta_H` with a single matched pure-weight anchor bank propagated through both Teacher and Carved rungs `0..23`.
    3. Replace greedy `SubwordFallbackVocab` with split-preserving dictionary compression (low-rank `E = U_V @ V_E` or exact BPE-merge-faithful trimming).
  - [rcore_benchmark_and_search.py](neurons/m1_llm/rcore_benchmark_and_search.py) & [rcore_stage3_oblivion_sweep.py](neurons/m1_llm/rcore_stage3_oblivion_sweep.py) — Round-1 harness; keep `evaluate_five_suite_bpb` (which fixed Stage 2's `eval_bundle.pt` key bug: real key is `eb["test_suites"]` with suites `prose / code / math / foreign_struct / weird_stress`) and retire the home-made quiz templates once Tier 0 + Tier 1 public benchmarks are wired in.
- **Pre-Staged Cluster Files on UVA `/bigtemp/fkm5yp/m1_llm/` (Zero Upload Needed):**
  - Pure-weight 24-rung tree shards (`~68 MB` each, `h_facets_fp16`, `pi_facets_f32`, `sibling_corr_triu_fp16`, `parent_open/veto`): `/bigtemp/fkm5yp/m1_llm/pw_whole_network_tree_qwen35_2b/rung_00.pt .. rung_23.pt`
  - Precomputed Stage-1 24-rung pure-weight scores (`6.9 MB`): `/bigtemp/fkm5yp/m1_llm/rcore_openbook_out/rcore_24rung_pw_scores.pt`
  - Held-out 5-suite evaluation bundle (`4.9 MB`): `/bigtemp/fkm5yp/m1_llm/eval_bundle.pt` (keys: `test_suites` → `prose`, `code`, `math`, `foreign_struct`, `weird_stress`; plus `diverse_train`).
- **UVA Slurm Quick Tip Discovered This Session:** Free `RTX 4000 Ada 20GB` nodes (`lynx05`, `affogato13`) often have `13–17.5 GB` allocatable CPU RAM left — requesting **`memory_gb=12`** (instead of `18+`) with Better-Than-Mac constraint `h100_94gb|a100_80gb|a100_40gb|a40|rtx_5080|rtx_4000_ada` lands on a `bf16` GPU in `< 20 seconds` instead of stalling in `PENDING (Priority)`!
