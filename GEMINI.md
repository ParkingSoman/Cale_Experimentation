# Standing Principles

## 1. The Goal — Build a `< 3B` Reasoning Core Model (RCM)
- **North Star:** Directly calculate a standalone `< 3B` laptop-class **Reasoning Core Model (RCM)** (`0` of `256` MoE experts, `0` of `20.5B` phrase table, `0` SGD, `0` quantization) running natively on this Apple M5 that achieves **`>= 100%` frontier intelligence** with **`0%` memorized encyclopedia trivia**, operating naturally with live conversation, context, and external search/tools.
- **RCM, Not a Shrunken LLM:** Removing 99% of a model's memorized encyclopedia produces a genuinely new kind of intelligence whose voice, phrasing, and token distribution will naturally differ from the source LLM. Never force the RCM to imitate the source LLM's token probabilities or residual trivia shadow ("don't make a fish climb a tree").
- **No Incrementalism (`95%` Is a FAIL):** Only **`>= 100%` real intelligence + `0%` trivia at `< 3B`** passes. Never settle for architectural shortcuts or ceilings below 100%.

## 2. How We Judge Intelligence (Socratic Verification First)
- **Talk to the RCM First:** Judge every new RCM primarily through **live interactive Socratic Interviews**—multi-turn logic with pushback and live rule twists, counter-intuitive open-book worlds, a live local `[search]` tool loop, ambiguous sense-making, and closed-book trivia silence—summarized in plain-English **Clinical Field Notes**. Move to formal sealed benchmarks once real frontier intelligence is unmistakably present in live dialogue.
- **Zero Token-Imitation Proxies:** Never steer or rank an RCM by KL divergence, top-token probability match, teacher NLL, cosine similarity, or single-layer `R²`.

## 3. What We Do NOT Do
- **No Gradient Training (`0` SGD):** Calculate every RCM directly from the network's own geometry (`0` human-text or eval-prompt fitting).
- **No 256-Expert Masking:** Every RCM we run and test keeps **`0` of `256` expert rooms** (the offline Quarry is strictly a read-only source, never loaded by the RCM runtime).
- **No Layer-Chopping Shortcuts:** Never hard-strip entire layer ranges as a trivia box shortcut. Reasoning and trivia interleave across all `40` layers; separate them via unified continuous geometry across every layer.
- **No Retired Detours:** Do not revisit Jacobians / `J-Space` lenses, dynamic firewalls, flat Euclidean dimension-chopping (`SVD`), or quantization accounting tricks.
- **Persistent Colab GPU Lock (1-Hour Cooldown):** Keep our active Colab GPU session locked continuously while iterating on pure-geometry experiments and `< 3B` core extraction — never release or stop the GPU between runs until there has been at least a 1-hour idle cooldown. Final standalone `< 3B` RCMs always run and get verified natively on this Apple M5.
- **No Archive Links:** Never link to or read archived files unless explicitly asked.

## 4. How We Think & Keep Context Clean
- **Pure Geometry First:** Think directly in smooth surfaces, curved/non-Euclidean manifolds, hyperbolic curvature, Cartan moving frames, and balanced Barron/Maurey representations across all 40 layers. Never inject static DC biases onto removed folds (`no_dc == 0.0`).
- **One Active Board (`CURRENT_FOCUS.md`):** Hold only our active RCM direction—replace superseded ideas cleanly in place with zero leftover phrasing. Run `/declutter` at the end of a session.
- **Plain English First:** Lead with 1–3 short bullets and real dialogue outputs; tuck code/math details under **"Under the Hood"**. Verify exact deterministic outputs (`0.0` drift, `TF32=False`), then commit clean paths and push.

## Active Files
- **Current Focus (Read First):** `CURRENT_FOCUS.md`
- **Zero-Text Pure Geometry Lab:** `research/qwen4_35b_lab/zero_text_stream/`
- **Local Mac Lab:** `research/qwen4_35b_lab/local_mac_lab/`
