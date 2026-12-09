# Standing Principles

## 1. The Goal — Build a `< 3B` Reasoning Core Model (RCM)
- **North Star:** Directly calculate a standalone `< 3B` laptop-class **Reasoning Core Model (RCM)** (`0` of `256` MoE experts, `0` of `20.5B` phrase table, `0` SGD) running natively on this Apple M5 that achieves **`>= 100%` frontier intelligence** with **`0%` memorized encyclopedia trivia**, operating naturally with live conversation, context, and external search/tools.
- **RCM, Not a Shrunken LLM:** Removing 99% of a model's memorized encyclopedia produces a genuinely new kind of intelligence whose voice, phrasing, and token distribution will naturally differ from the source LLM. Never force the RCM to imitate the source LLM's token probabilities or residual trivia shadow ("don't make a fish climb a tree").
- **No Incrementalism (`95%` Is a FAIL):** Only **`>= 100%` real intelligence + `0%` trivia at `< 3B`** passes. Never settle for architectural shortcuts or ceilings below 100%.

## 2. How We Judge Intelligence (Socratic Verification First)
- **Talk to the RCM First:** Judge every new RCM primarily through **live interactive Socratic Interviews** on this Apple M5—multi-turn logic with pushback and live rule twists, counter-intuitive open-book worlds, a live local `[search]` tool loop, ambiguous sense-making, and closed-book trivia silence—summarized in plain-English **Clinical Field Notes**. Move to formal sealed benchmarks once real frontier intelligence is unmistakably present in live dialogue.
- **Zero Token-Imitation Proxies:** Never steer or rank an RCM by KL divergence, top-token probability match, teacher NLL, cosine similarity, or single-layer `R²`.

## 3. What We Do NOT Do
- **No Gradient Training (`0` SGD):** Calculate every RCM directly from the network's own geometry.
- **No 256-Expert Masking:** Every RCM we run and test keeps **`0` of `256` expert rooms** (the offline local Quarry is strictly a read-only source for the microscope and calculator, never loaded by the RCM runtime).
- **No Layer-Chopping Shortcuts:** Never hard-strip entire layer ranges as a trivia box shortcut. Reasoning and trivia interleave across all `40` layers; separate them via unified per-neuron and continuous geometry across every layer.
- **One-Time Cloud Fetch Only:** A Colab GPU may be used **once** strictly to pack and fetch a source model's read-only local Quarry onto this Mac. All Semantic Squeeze discovery, RCM calculation, iteration, and live Socratic interviews run **100% locally on this Apple M5**.
- **No Archive Links:** Never link to or read archived files unless explicitly asked.

## 4. How We Think & Keep Context Clean
- **Network's Lens & Semantic Squeeze:** Think in unified continuous geometry across all layers (Attention Bookmarks as an active control surface, self-consistent RCM trajectories, intrinsic weight physics). Because no single probe cleanly separates reasoning from trivia, cross-check multiple imperfect probes (**the Semantic Squeeze**) against intrinsic weight geometry to extrapolate one true separation law. Never inject static DC biases onto removed folds (`no_dc`). Never fit weights or tune rules on evaluation or interview prompts.
- **One Active Board (`CURRENT_FOCUS.md`):** Hold only our active RCM direction—replace superseded ideas cleanly in place with zero leftover phrasing. Run `/declutter` at the end of a session.
- **Plain English First:** Lead with 1–3 short bullets and real dialogue outputs; tuck code/math details under **"Under the Hood"**. Verify exact deterministic outputs (`0.0` drift, `TF32=False`), then commit clean paths and push.

## Active Files
- **Current Focus (Read First):** `CURRENT_FOCUS.md`
- **Local Mac Lab:** `research/qwen4_35b_lab/local_mac_lab/`
