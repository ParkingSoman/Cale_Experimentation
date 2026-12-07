# Current Focus & Standing Rules

> Keep this file short and tied strictly to our active lens. Parked or disproved ideas live in [archived_ideas.md](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/archived_ideas.md).

## North Star
1. **The Dying-Light Goal:** Extract a local **Reasoning Core** running blazingly fast on a regular laptop inside our **Cale** runtime that **matches or beats frontier giants** — mapped purely from frozen weights (`0` probing prompts, `0` synthetic text, `0` benchmarks during build; `< 30s` on `Qwen3.5-2B`, `< 5 min` on `2.8T Kimi K3.1 Pro`).
2. **Exact Two-Bar Definition:** Achieved ONLY when **both** hold simultaneously:
   - **Bar 1 (`100%+` Intelligence With Systems):** Given passages, docs, code, or tools, matches or beats `100%` of the untouched giant's reasoning.
   - **Bar 2 (Zero Encyclopedia Bloat):** Memorized trivia and bloat are gone, physically shrinking the model.

## Active Lens: Separate & Lock the Two Free Variables
We never tangle these two questions again — **lock #1 before judging #2**:

- **Free Variable #1 (Active Focus — Input-Space & Context Representation):**
  - **Binding anti-overfitting rule:** Never hunt for the Reasoning Core on hand-picked prompts. Start from **100% of exact untouched Layer-0 real word points** (`248,320` on `Qwen3.5-2B` — **zero center-dot averaging**, **zero worst-case convex balloons**).
  - **Deterministic Attention-Lock Expansion:** Attention is deterministic on an input. Never expand blindly into impossible air or uniform random word-salad; expand strictly through **frozen attention search-lock & key-tag matches** (real reachable partner states and local contortions driven by the model's own weights).
  - **Mandatory Read-Only Reality Check:** Every input-space candidate must pass a read-only 24-layer audit checking **both** (a) **No-Balloon Tightness** (random darts & cross-hole midpoints miss; norm ratio stays `~1x`, never `10,000x`), and (b) **Coherent vs. Gibberish Proximity** (does lock-matched expansion pull closer to real coherent conversation/code/math states than isolated words or blind gibberish mixing?).
- **Free Variable #2 (Next — Reasoning vs. Memorized-Bloat Geometry Law):**
  - Start from **`0% -> Core`** (never edge-snipping from `100%`), walk layer-by-layer watching **shape contortion** (broad general folds vs. sharp isolated memorized spikes), keep surviving weights **100% bit-exact original** with zero-text resting-balance calibration, and grade **only once completely blind** on the strictly separated Sealed Final Exam.

## Core Hygiene
- **Zero-Sampling Pure-Weight Cage:** Discovery reads ONLY frozen weights and config (no text, prompts, tokenizers, sequence sampling, or random seeds; `0.0` run-to-run diff, `TF32=False`, exact rotation/permutation symmetry). If an audit shows a gap, pause and fix the geometry — never patch with prompt probing.
- **Explain Simply (Hard Jargon Gate & 3-Check Claim Gate):** Plain English first (1–3 short bullets + key numbers). No raw math jargon, Greek letters, equations, or internal tensor names above **"Under the Hood (Code Details)"**. Before any strong claim word, verify exact scope, raw JSON/code directly, and name what's still untested.
- **Mac-Floor UVA GPU Routing:** Never submit/widen onto cards worse than Apple M5 (`24 GB`, `bf16`) — ban `a16`, `rtx_4000` (8 GB), `rtx_2080ti`, `a4000`, `tesla_p100`, `gtx_1080ti`. Use `h100_94gb|a100_80gb|a100_40gb|a40` (widening at most to `rtx_6000|rtx_5080|rtx_4000_ada|a4500`, `widen_after_s=0`, `memory_gb=16..18`).
- **Git Hygiene:** Branch, commit exact clean paths, and push to `origin` after every completed step.

## Home Map
- **Active Research (`Qwen3.5-2B`):** `research/reasoning_geometry/path_first/`
- **Archived/Parked Ideas:** `research/reasoning_geometry/archived_ideas.md`
- **Parked Frontier Track (`2.8T Kimi K3.1 Pro`):** `research/kimi_k31_lab/` (parked until `Qwen3.5-2B` methodology is locked; never cancel running cluster jobs unless asked)
- **Clean-Networks Anchor & Python Env:** `research/clean/curves/map_agents/essay.md`, `research/clean/curves/.venv/bin/python`
- **Cale Runtime & Brand:** `cale/`, `docs/PRINCIPLES.md`, `cale/brand/README.md`
- **Skills (Load On Demand):** `uva-gpu-cluster`, `cale-product`, `adversarial-review`, `visual-explainer`
