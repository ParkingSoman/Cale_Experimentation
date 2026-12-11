# Current Focus

> Hold **only** what we care about right now. Replace superseded ideas cleanly in place; run `/declutter` at the end of each session.

## What We Are Building Right Now: A `< 3B` J-Space Reasoning Core Model (RCM)
- A standalone `< 3B` **Reasoning Core Model (RCM)** (`0` of `256` MoE experts in runtime, `0` of `20.5B` phrase table, `0` SGD, ALL `40` layers alive) running natively on this Apple M5 with **`>= 100%` frontier intelligence** and **`0%` memorized encyclopedia trivia** — designed to think cleanly with live conversation, context, and `[search]` tools.
- Guided by **Anthropic's 40-Layer Jacobian Lens (`J-Space`)** + **Dynamic J-Space Editing** (silencing ungrounded memorized encyclopedia clouds while dynamically unlocking only prompt + `[search]` tokens) and judged first by **live Socratic Interviews** (`rcm_interview.py`).

## Verified Breakthroughs (Phases 1–4, `0` SGD, `det = 0.0`, Persistent Colab A100 + Apple M5)
1. **Exact 40-Layer 4-Stream Jacobian Lens & World-2 Shattered in J-Space (`jspace_lens_builder.py`):**
   - Computed Qwen4-35B's exact 4-stream residual-highway Jacobian `J_hc [40, 2048, 8192]` + MoE-write Jacobian `J_mlp [40, 2048, 2048]` (`det = 0.000e+00`, `258,048` clean BOS-prefixed valid token positions, `mean sw_hc = 0.751`, `0.84–0.998` across `L24–L39`).
   - **World-2 Re-Audit Breakthrough:** In raw ambient space, the 256 MoE experts looked like `1,880`-D orthogonal spheres (`overlap = 0.029`). Mapped through `J_mlp @ W_down`, **`L00–L16` collapse to `150–491`-D with `14.6×–21.2×` higher cross-expert overlap (`0.45–0.72`)**, while `L20–L39` fans out (`347 -> 1,667`) right where memorized encyclopedia fact-writers spike `200×`.
2. **Live Dynamic J-Space Firewall Beats Untouched Full 35B (`jspace_firewall.py`):**
   - With **zero weights modified**, silencing active ungrounded proper nouns in `L22–L39` (`JBan_Top32_Passive_Pure`, Global Top-32 rank gate + dynamic `V_context` whitelist) **beat Full 35B by `+16.7 pts` overall reasoning (`66.7%` vs `50.0%`), doubling both Formal Deduction (`33% -> 67%`) and Code Tracing (`33% -> 67%`)**.
   - Live behavior proved true J-Space causal control: `Raw_35B` cheated from memory on Australia (`Canberra, 1908`), whereas `JBan` physically erased `"Canberra"` from its global workspace (causing it to invent `"Yarbleton"`), caught its own Earth prior mid-sentence on Planet Nerva, and revealed that bilingual Qwen4 routes around English-only bans via Chinese J-space unless cross-script guarded in `L26–L39`.
3. **J-Space Clean Circuit Improves `< 2.95B` Compressibility & Breaks the `< 3B` `0%` Wall (`jspace_circuit_xray.py`, `jspace_rcm_foundry.py`):**
   - Silencing encyclopedia clouds increased held-out `< 2.95B` J-Space compressibility by up to **`+0.085`** in `L24–L39` (`L28: 0.442 -> 0.527`, `L32: 0.430 -> 0.496`), while active experts stayed compact (`K_eff = 31–52` of `256`).
   - Escaping the `32×` MoE fragmentation tax (`256 -> 1` dense room: `W_0 + 2,860 MirrorSiLU(1.28)` via sequential self-consistent `0`-SGD rollout on clean chat trajectories) produced **`CoreA2_Chat_Dense2860` (`rcm_jspace_2p9B.safetensors`, `2.9405B` bf16-equiv, `0` of `256` experts, `det = 0.0e+00`)**:
     - **First `< 3B` core to break the `0%` top-1 barrier:** **`67%` Formal Deduction top-1 (2× Full 35B!)**, **`0%` Closed-Book Trivia (`p = 0.01`, margin `-1.30`)**, `L00–L39` J-Space cosine `0.68–0.97`, and clean single-turn answers on Planet Nerva (*"It goes to the ceiling — because it pulls everything UPWARD"*) and closed-book Australia (*"The capital city of Australia is not known. I need to search."*).
     - **Beat `4`-Room (`17%` Ded) and `8`-Room (`33%` Ded) splits cleanly** inside the exact same `< 2.95B` budget.
   - **Honest Live Apple M5 Socratic Interview Verdict (`interview_rcm_jspace_2p9B.md`) — FAIL (Not Yet Frontier):**
     - On multi-turn Socratic pushback, Alien World Room 2, `[search]` boiling-point math, and Python debugging, `CoreA2` still falls into **prompt-echoing / repetition loops** (because `58%` of its `2,860` switches were wasted uniformly on dormant cones, mid-layers `L12–L34` only got `2,860` switches on `21k` tokens, and `CF`/`Code` were `17%` top-1).
4. **Prior Verified Foundations (Still Active):**
   - Layer-1 `20.5B` PLE replaced by `0.013B` `stream_3gram` absorber (`ple_stream_3gram_bf16.safetensors`, `0.957–0.998` cos on 3/4 streams).
   - Pure separation law `L4 + NaturalMirror(1.28)` (`0%` trivia top-1 / `p = 0.02`, `2×` deduction).
   - Falsified dead ends (do not revisit): Taylor/Tucker linearization, `256`-room static slicing below `25%`, input subspace truncation (`Sub_L4_r512`), naive energy PCA, aggressive scalar RMS amplification, and uncalibrated raw `TinyStories` calibration (`0` chat turns).

## Next Active Step — Phase 4 v3 (`CoreA3`: Adaptive-Depth Active-Cone `< 2.95B` RCM)
`jspace_rcm_foundry.py` is already upgraded and ready to run on Colab A100 as soon as the shared GPU is confirmed clear:
1. **Active-Cone Switch Allocation (`jc_exp_mass^0.6`):** Stop wasting `58%` of switch slots on dormant/encyclopedia cones — concentrate switches into the `~35–55` active reasoning cones per layer.
2. **Adaptive-Depth Switch Budget (`1,200..4,200`/layer, exact same `2.94B` total):** Reallocate switches from easy linear layers (`L00–L04`, `L39`) into hard mid-layers (`L10–L34`, up to `~4,000` active switches/token).
3. **`3×` Richer Plain-English Multi-Turn Chat Calibration (`480` dialogues / `~65k` tokens, `0` exam overlap):** Diverse counterfactuals, Python tracing, multi-turn rule twists, and fictional `[search]` tool turns (zero `**` markdown collapse).

## Active Commands
- **Run Phase 4 v3 on Locked Colab GPU (`qwen4_lab`):**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/colab_qwen4.py --session qwen4_lab --mode jspace_phase4
  ```
- **Run Live 4-Room Socratic Interview Natively on Apple M5:**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/rcm_interview.py --core_file research/qwen4_35b_lab/local_mac_lab/kit_v2/rcm_jspace_2p9B.safetensors --int4_vocab
  ```
