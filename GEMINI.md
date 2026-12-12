# Standing Principles

## 1. The Goal — Purify the Reasoning Core First (Zero Tokens, Zero Compression Yet)
- **North Star:** Directly calculate a standalone `< 3B` laptop-class **Reasoning Core Model (RCM)** (`0` of `256` MoE experts, `0` of `20.5B` phrase table, `0` SGD, `0` quantization) running natively on this Apple M5 with **`>= 100%` frontier intelligence** and **`0%` memorized encyclopedia trivia**.
- **Pillar 1 Before Pillar 2:** Never try to compress a trivia-contaminated network. First purify the full 40-layer Qwen4-35B model using **strictly zero-token pure weight geometry** until it holds **`100%` of Raw 35B's live greedy reasoning** with **`~0%` closed-book trivia (English & Multilingual)** across all 40 layers alive — then audit the revealed dead space before compressing.
- **No Incrementalism (`95%` Is a FAIL):** Only **`>= 100%` real reasoning + `0%` trivia** passes. Never accept a broken smoothing oracle or a forced-choice mirage.

## 2. How We Judge Intelligence (Honest Live Socratic First)
- **Talk to the Model First:** Judge every candidate primarily through **live greedy Socratic dialogue** (logic + live rule twists, counterfactual worlds, stateful Python tracing, open-book entity-override twins, and closed-book English + Multilingual trivia silence, `rep4 < 0.05`) alongside a **collision-free sequence-scored ruler** where Raw 35B is evaluated honestly (no `**` Markdown penalty, no "beating the teacher" mirage).
- **Zero Token-Imitation Proxies:** Never steer or rank by KL divergence, teacher NLL, cosine similarity, or single-layer `R²`.

## 3. What We Do NOT Do
- **Strict Zero-Token Geometry (`0` SGD, `0` Text):** Compute every separation directly from the network's own weights and pure weight-space vector geometry (`0` human-text fitting, `0` eval-prompt fitting, `no_dc == 0.0`, `TF32=False`, `det == 0.0`).
- **No Layer-Chopping Shortcuts:** Keep ALL `40` layers alive — never zero `L25–39` as a fake trivia shortcut.
- **No Premature Compression or Retired Detours:** Pause `< 3B` compression until Pillar 1 is solved. Do not revisit Jacobians / `J-Space` lenses, dynamic firewalls, flat Euclidean `SVD`, broken `T=0.75 + 4.5× RMS` smoothing, or quantization accounting tricks.
- **Persistent Colab GPU Lock (1-Hour Cooldown):** Keep our active Colab GPU session locked continuously while iterating; never release between runs until at least a 1-hour idle cooldown.
- **No Archive Links:** Never link to or read archived files unless explicitly asked.

## 4. Keep It Simple & Clean
- **Pure Vector Directions First:** Think directly in vector directions, two-act circuits (`Act 1` early lexical unpacking vs `Act 2` late MoE fact-writers & late DeltaNet `copy_id <= 0` memory-bank heads), SwiGLU `(g, u, d)` door geometry, and tangential steering (`y ⊥ x`).
- **One Active Board (`CURRENT_FOCUS.md`):** Hold only our live Pillar-1 direction—replace superseded ideas cleanly in place and run `/declutter` at the end of every session.
- **Plain English First:** Lead with 1–3 short bullets and verbatim live dialogue outputs; tuck math/code under **"Under the Hood"**.

## Active Files
- **Current Focus (Read First):** `CURRENT_FOCUS.md`
- **Pillar-1 Pure-Geometry Vector Lab:** `research/qwen4_35b_lab/vector_purify_lab/`
- **Local Mac Lab:** `research/qwen4_35b_lab/local_mac_lab/`
