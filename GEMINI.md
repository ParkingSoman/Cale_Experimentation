# Standing Principles

## 1. The Goal (1000× Ambition, Local Mac Only)
- **North Star:** Directly calculate a standalone `< 3B` laptop-class **Reasoning Core** (`0` of `256` MoE experts, `0` of `20.5B` phrase table, `0` SGD) that runs locally on this Apple M5 and **ties or beats the full `56B` / `2.78T` frontier model** on real multi-step reasoning, with **`0%` memorized trivia**.
- **No Incrementalism (`95%` Is a FAIL):** Only `>= 100%` real reasoning + `0%` trivia at `< 3B` passes. Never chase 5% tweaks, small sparks, or proxy scores.

## 2. What We Do NOT Do
- **No KL or Proxy Chasing:** Judge every Core by reading its real multi-token reasoning locally—never optimize or steer by KL divergence, teacher probabilities, cosine similarity, or single-layer `R²`.
- **No Gradient Training (`0` SGD):** Calculate the Core directly from the network's own geometry.
- **No 256-Expert Masking:** All `256` expert rooms stay deleted.
- **No Cloud GPUs:** Iterate and test 100% locally on this Mac unless the user explicitly asks otherwise.
- **No Archive Links:** Never link to or read archived files unless explicitly asked.

## 3. How We Think & Keep Context Clean
- **Network's Lens Only:** Think in unified continuous geometry (Attention Bookmarks as an active control surface, smooth coupled transformations, shrinkable depth/width)—never human storage boxes or task silos. Never inject static DC biases onto removed low-rank folds (`no_dc`). Never fit weights or tune rules on test prompts.
- **One Active Board (`CURRENT_FOCUS.md`):** Hold only what we care about right now. When a new idea supersedes an old one, archive the old version and replace it in place—never append history. Run `/declutter` at the end of a session to keep everything crisp and non-contradictory.
- **Plain English First:** Lead with 1–3 short bullets and actual outputs; tuck code/math details under **"Under the Hood"**. Verify exact deterministic outputs (`0.0` drift, `TF32=False`), then commit clean paths and push.

## Active Files
- **Current Focus (Read First):** `CURRENT_FOCUS.md`
- **Local Mac Lab:** `research/qwen4_35b_lab/local_mac_lab/`
