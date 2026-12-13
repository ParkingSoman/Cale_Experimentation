# Standing Principles

## 1. The Goal — Purify the Irreducible Reasoning Core First (Zero Tokens, Zero Compression Yet)
- **North Star:** Directly calculate a standalone `< 3B` (ideally `< 500M`) laptop-class **Reasoning Core Model (RCM — "Caveman Genius")** from `Qwen/Qwen4-35B-A3B` (`0` of `20.5B` PLE phrase table, `0` SGD, `0` quantization, `0` human/self-text fitting) running natively on Apple M5 with **`>= 100%` irreducible frontier reasoning + epistemic calibration** and **`0%` memorized encyclopedia trivia (English, Multilingual, & Years)**.
- **Irreducible-RCM Scope:** Keep ONLY the reasoning intelligence that **cannot be engineered around** with deterministic tools: pure logic & counterfactuals, algorithmic/code state tracing, open-book entity selection/grounding, fluent stopping, **zero confident wrong hallucinations**, and **knowing WHEN & HOW to invoke tools (`lookup`, `calc`)**. Do NOT let deterministic tokenizer/lookup artifacts (space-stripped BPE re-spelling of merged prompt tokens, zero-tool memorized times-tables) force us to keep trivia-entangled lookup baggage.
- **Pillar 1 Before Pillar 2:** Never compress a trivia-contaminated network. First purify `Qwen4-35B-A3B` across ALL 40 layers alive using **strictly zero-token pure geometry** until it passes Hard Core + Zero Trivia + Live Greedy Socratic — then audit revealed dead space before `< 3B / < 500M` extraction.
- **No Surrender & No Incrementalism:** Individual weak formulas get killed immediately; the pure-geometry separation mission never stops and never pivots to distillation/SGD.

## 2. How We Judge Intelligence (Honest Live Socratic & Epistemic Calibration First)
- **Talk to the Model Early & Often:** Judge promising candidates directly through **live greedy Socratic dialogue** (`Seating_Base`, `Seating_Twist`, `Nerva_Cut`, `Python_7x2`, `Python_Slice`, `OpenBook_Veyra`, `FlipLang`, `Trivia_EN/ML/Abstain`, `rep4 < 0.05`) PLUS a **5-prompt Live Tool-Decision Probe** (`lookup` / `calc` / direct logic / open-book override / word-problem → `calc`) and **explicit `halluc_wrong` auditing** (confident wrong guesses like `"75"`, `"Kyoto"`, `"Man Manila"` are FAILURES, never excused as non-leaks!).
- **Zero Token-Imitation Proxies:** Never steer or rank by KL divergence, teacher NLL, cosine similarity, or single-layer `R²`.
- **Room 4 (`Taiwan` / `Tiananmen` / `CCP`)** stays strictly sealed until Live Greedy Socratic passes 100%.

## 3. Architectural Purity & What We Do NOT Do
- **TWO Unified Objects Only (NUKE Layer Bands & Binary Head Lists):**
  1. **One Global High-D Residual Space** (`R^2048` 4-lane tower `R^(4×2048)` + MoE / `5.24M` SwiGLU doors / `SharedExpert`), and
  2. **Unified Attention (`FullAttn + Gated DeltaNet`)** as ONE global continuous field of Markers, Pointers & Provenance Transport.
- **Strict Zero-Text / Zero-Oracle-Leak / Zero-SGD Geometry:** Zero human text, zero eval prompts, zero self-text, and zero `ple_absorber` during law discovery; ALL Part-2 candidates frozen before loading any oracle (`inspect.signature` asserted); `TF32=False`, `det == 0.0`, `no_dc == 0.0`, mandatory local CPU `--smoke` tests before every A100 run.
- **ONE Tight Unified Concept (Minimum DOF):** Reject multi-patch Rube Goldberg combos; demand one clean unified geometric law — while staying **unboxed** across operator families (NOT trapped inside 1D per-layer Rank-Gauss router penalties or artificial `"0 PLE edits / 0 Attention cuts"` taboos).
- **No Layer-Chopping or Retired Detours:** Keep ALL 40 layers alive; never revisit Jacobians/`J-Space`, flat Euclidean `SVD`, broken `T=0.75` smoothing, or quantization accounting tricks.
- **Persistent Colab GPU Lock + Anti-Idle Keepalive (1-Hour Cooldown):** Keep our active Colab 102 GB G4 Blackwell (`qwen4_g4`, 1 active assignment only) locked continuously while iterating; ALWAYS run `colab_keepalive.py --session qwen4_g4 --interval 240` as a background daemon during blind loops and coding gaps so Colab never reclaims the GPU mid-session, and stop/release only after completion or at least a 1-hour idle cooldown.
- **No Archive Links:** Never link to or read archived files unless explicitly asked.

## 4. Dialectical Engine & Clean Housekeeping
- **Fresh Blind, Strictly Zero-Nudge `shonu_visionary` ↔ `blind_critic` Loops:** Every iteration spawns brand-new blind Visionary and Critic peers with **ZERO hints, ZERO leading examples (`e.g.`), ZERO pre-digested interpretations, and ZERO suggested operator families** — pass ONLY their role, the raw primary file paths (including `research/qwen4_35b_lab/unified_smooth_lab/references/cammarata_2026_neural_networks_already_clean.md` for `shonu_visionary`), hardware/budget facts, and the objective so they think 100% independently from raw GPU evidence (zero context poisoning, zero hard stops).
- **Keep Config & Git Live:** Update `CURRENT_FOCUS.md` at every meaningful milestone and checkpoint breakthroughs cleanly to Git so nothing ever falls behind.
- **Plain English First:** Lead with 1–3 short bullets and verbatim live dialogue outputs; tuck math/code under **"Under the Hood"**.

## Active Files
- **Current Focus (Read First):** `CURRENT_FOCUS.md`
- **Pillar-1 Unified Pure-Geometry Lab:** `research/qwen4_35b_lab/unified_smooth_lab/`
- **Local Mac Runtime (Pillar 2):** `research/qwen4_35b_lab/local_mac_lab/`
