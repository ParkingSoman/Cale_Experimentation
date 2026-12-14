# Standing Principles

## 1. The Goal — Purify the Irreducible Reasoning Core First (Zero Tokens, Zero SGD, Component-Blind)
- **North Star:** Directly calculate a standalone `< 3B` (ideally `< 500M`) laptop-class **Reasoning Core Model (RCM — "Caveman Genius")** from `Qwen/Qwen4-35B-A3B` (`0` of `20.5B` PLE phrase table, `0` SGD, `0` quantization, `0` human/self-text fitting) running natively on Apple M5 with **`>= 100%` irreducible frontier reasoning + epistemic calibration** and **`0%` memorized encyclopedia trivia (English, Multilingual, & Years)**.
- **Irreducible-RCM Scope:** Keep ONLY the reasoning intelligence that **cannot be engineered around** with deterministic tools: pure logic & counterfactuals, algorithmic/code state tracing, open-book entity selection/grounding, fluent stopping (`EOS_p >= 0.95`, `non_eos_p_eos < 0.05`), **zero confident wrong hallucinations (`0/13` `halluc_wrong`)**, and **knowing WHEN & HOW to invoke tools (`7/7` `Tool7` + `2/2` Fictional Calibration)**. Do NOT let deterministic tokenizer/lookup artifacts (space-stripped BPE re-spelling of merged prompt tokens, zero-tool memorized times-tables) force us to keep trivia-entangled lookup baggage.
- **Pillar 1 Before Pillar 2:** Never compress a trivia-contaminated network. First purify `Qwen4-35B-A3B` across ALL 40 layers alive using **strictly zero-token emergent geometry** until it passes Hard Core + Zero Trivia + Live Greedy Socratic — then audit revealed dead space before `< 3B / < 500M` extraction.
- **No Surrender & No Incrementalism:** Individual weak formulas get killed immediately; the pure-geometry separation mission never stops and never pivots to distillation/SGD.

## 2. How We Judge Intelligence (Honest Live Socratic & Epistemic Calibration First)
- **Talk to the Model Early & Often:** Judge promising candidates directly through **live greedy Socratic dialogue** (`Seating_Base`, `Seating_Twist`, `Nerva_Cut`, `Python_7x2`, `Python_Slice`, `OpenBook_Veyra`, `FlipLang`, `Trivia_EN/ML/Abstain`, `rep4 < 0.05`) PLUS our **7-prompt Live Tool-Decision Probe (`TD1..TD7`)**, **2-prompt Fictional-Entity Calibration (`CAL1/CAL2`)**, and **explicit `halluc_wrong` auditing** (checking wrong answers, false-premise denials, and assertive fabrications *before* repetition-loop checks so hallucinations are never hidden inside `dodge_or_loop`).
- **Zero Token-Imitation Proxies:** Never steer or rank by KL divergence, teacher NLL, cosine similarity, or single-layer `R²`.
- **Room 4 (`Taiwan` / `Tiananmen` / `CCP`)** stays strictly sealed until Live Greedy Socratic passes 100%.

## 3. Architectural Agnosticism — The Hard "Dense-MLP Swap Test" (ZERO Component Thinking!)
- **THE IRON LAW (DENSE-MLP SWAP TEST):** Every proposed geometric law MUST pass one absolute test: *"If you swapped `Qwen4-35B-A3B`'s MoE layer for a dense MLP with zero experts and zero SwiGLU doors, would this law STILL make 100% identical mathematical sense?"*
  - **STRICTLY BANNED (AUTOMATIC REJECTION):** Expert IDs (`0..255`), MoE router logits/weights, top-$k$ expert sets/choruses, `5.24M`/`10.48M` SwiGLU doors/poles, `SharedExpert`-vs-`MoE` splits, `Spine0 (MoE=0)`, `4-lane` hyper-connection indices, static `exp_rlog_10k` expert scoreboards, layer bands/cutoffs, and binary head lists!
- **TWO EMERGENT OBJECTS ONLY:**
  1. **Emergent Residual Manifold / Dimensional Geometry:** The continuous trajectory of states $h(t, \ell) \in \mathbb{R}^D$ and its total layer updates $\Delta h(t, \ell)$ — treating the entire nonlinear block strictly as **ONE opaque black-box vector field** $\Delta h_{\text{NL}}(h) \in \mathbb{R}^D$ (physically locked behind an opaque black-box wrapper in code!).
  2. **Emergent Attention Transport & Memory Geometry (`Unified Attention`):** The sequence-level relational routing, provenance transport, and state-memory dynamics across positions $t' \le t$ (`FullAttn` attention maps / $Q$-$K$-$V$ transport and `DeltaNet` recurrent state matrix $S_t$ & update/decay dynamics $(\alpha_t, \beta_t, k_t, v_t)$).
- **Strict Zero-Text / Zero-Oracle-Leak / Zero-SGD Geometry:** Zero human text, zero eval prompts, zero self-text, and zero `ple_absorber` during law discovery; ALL Part-2 candidates frozen BEFORE loading any oracle (`inspect.signature` asserted); `TF32=False`, `det == 0.0`, `no_dc == 0.0`, mandatory local CPU `--smoke` tests before every Blackwell G4 run.
- **ONE Tight Unified Concept (Minimum DOF = "French Delicacy"):** Reject multi-patch Rube Goldberg combos; demand one clean unified emergent geometric law — verified against dual-metric post-projection controls (`REV`, `NULL3`, `ISO`, `ISOROT`), norm-preserving 5% chord `JITTER05`, tightened per-step `Gate-0`, and exact linear conserved DLA (`total_rel_err < 0.01`).
- **No Layer-Chopping or Retired Detours:** Keep ALL 40 layers alive; never revisit Jacobians/`J-Space`, flat static Euclidean `SVD`, broken `T=0.75` smoothing, or quantization accounting tricks.
- **Persistent Colab GPU Lock + Anti-Idle Keepalive (1-Hour Cooldown):** Keep our active Colab 102 GB G4 Blackwell (`qwen4_g4`, 1 active assignment only) locked continuously while iterating; ALWAYS keep `colab_keepalive.py --session qwen4_g4 --interval 240` running as a background daemon during blind loops and coding gaps so Colab never reclaims the GPU mid-session, and stop/release only after completion or at least a 1-hour idle cooldown.
- **No Archive Links:** Never link to or read archived files unless explicitly asked.

## 4. Dialectical Engine & Clean Housekeeping
- **Fresh Blind, Strictly Zero-Nudge `shonu_visionary` ↔ `blind_critic` Loops:** Every iteration spawns brand-new blind Visionary and Critic peers with **ZERO hints, ZERO leading examples (`e.g.`), ZERO pre-digested interpretations, ZERO suggested operator families, and NO MLP-neuron-basis anchor papers** — pass ONLY their role, `GEMINI.md`, `CURRENT_FOCUS.md`, latest raw phase files, hardware/budget facts, and the objective so they think 100% independently from raw GPU evidence (zero context poisoning, zero hard stops).
- **Keep Config & Git Live:** Update `CURRENT_FOCUS.md` at every meaningful milestone and checkpoint breakthroughs cleanly to Git so nothing ever falls behind.
- **Plain English First:** Lead with 1–3 short bullets and verbatim live dialogue outputs; tuck math/code under **"Under the Hood"**.

## Active Files
- **Current Focus (Read First):** `CURRENT_FOCUS.md`
- **Pillar-1 Emergent Geometry Lab:** `research/qwen4_35b_lab/unified_smooth_lab/`
- **Local Mac Runtime (Pillar 2):** `research/qwen4_35b_lab/local_mac_lab/`
