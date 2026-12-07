# Standing Rules & North Star

## Core Mission & Non-Negotiable Principles (Read First — Every Session)
1. **The Dying-Light Goal:** Build a local AI running inside a regular laptop that runs **blazingly fast** and **equals or beats today's frontier giants sitting in mega-GPU clusters** — running inside our own **Cale inference engine**. Not quantization, not "almost", not cherry-picked scores that fall apart in real use. Mapped purely from frozen weights with **zero probing, zero synthetic text, zero benchmarks during creation, and zero extra GPUs** (targeting `< 30s` on `Qwen3.5-2B` and `< 5 min` on `2.8T Kimi K3.1 Pro`).
2. **Exact Two-Bar Definition of Reasoning Core:** We have achieved the Reasoning Core if — and ONLY if — **both** bars hold simultaneously:
   - **Bar 1 (`100%+` General Intelligence Parity With Systems):** Given the right context/tools in front of it (passages, docs, code, fresh problems), the extracted core **matches or beats `100%` of the untouched giant's reasoning and general intelligence**.
   - **Bar 2 (Zero Random Encyclopedia Bloat):** Memorized random encyclopedia facts and bloat are **gone**, physically shrinking the giant down to laptop size and blazing speed.
3. **Efficiency = Reasoning (`0% → Core` Helicopter-Blades on Tree Rungs, Never Hedge-Trimming):**
   - **Start from `0%` (completely empty)** — NEVER start from `100%` and snip dead-end leaves around the outer edges (connected private sub-forests survive dead-end snipping!).
   - Work in **purely network-native geometry** along **Tree Rungs** (not human layer numbers, and zero human text-category labels baked into discovery!). Keep ONLY the minimal, unbroken, self-closed global strain + its signposts; leave everything else at `0%` (annihilated unread!).
4. **The 100%-Complete Surface Sculpture Law (Zero Valid Input Left Behind):**
   - Represent the **entire** valid input space as a **thin, tight Multi-Patch Full-Room Surface Sculpture** covering **100% of all room dimensions** (`0` escaped valid inputs — never truncated low-rank shortcuts, and never one bloated hollow water-cup box!).
   - Attention context stays closed inside the Sculpture's Value Surface (no polynomial context search needed).
5. **Strict Build-vs.-Sealed-Exam Firewall (No Approximation Trap, No Proxy Hiding):**
   - **Never benchmark while growing the Core** (finding the Tree Map and growing the `0% → Core` Reasoning Core is ONE pure-weight step with zero text, zero prompts, and zero benchmark peeking).
   - **Built-in pure-weight checks during build:** (a) `0` escaped valid inputs, (b) `0.0` determinism & exact symmetry, and (c) **Intrinsic Strain Closure & Knife-Edge** (unbroken end-to-end laser-beam continuity — NEVER asking our fine strain to approximate `98%` of the giant's bloated forest volume!).
   - **Sealed Final Exam:** ONLY *after* locking the `0% → Core` Core completely blind do we run our strictly read-only **Live Two-Bar Truth Check** (`Bar 1` + `Bar 2`) once to judge whether the geometric principle worked (zero feedback or threshold tuning back into discovery!).

---

## Keep Explanations Simple
- **Audience & tone:** Shonu thinks in physical intuition, everyday logic, and product goals, NOT formal math or linear algebra. Write as if explaining to a sharp builder with zero math background. Lead with the core takeaway in 1–3 short bullets and only the key numbers needed to back it up.
- **Hard Jargon Gate (run before EVERY chat reply, plan summary, or living doc):** Never drop raw math terms, Greek letters, equations, or internal code/tensor names into plain-English explanations unless Shonu explicitly asks for the math or code. Translate every concept into everyday physical words (e.g., "outgoing wires", "reading bridges", "which switches fire together", "damage repaired 0%–100%").
- **Separate story from code in plans & reports:** Put the entire explanation and any decisions needed in jargon-free plain English at the top. Tuck file paths, function names, and technical details into a clearly marked **"Under the Hood (Code Details)"** section at the bottom.
- **Stay direct and run the 3-Check Claim Gate:** Before writing any strong claim word (`ceiling`, `closed`, `proven`, `matches`, `beats`, `solved`), verify:
  1. **Exact scope stays on the label** (data source, cut subset, and exact metric).
  2. **Check raw JSON/code outputs directly** — never blindly repeat doc shorthand.
  3. **Name what's still untested right beside it.**
- **Human-first public writing:** Short, natural sentences; avoid em dashes, AI hype phrasing, and tacked-on jargon blocks. Always verify platform limits (e.g., Discord's 2,000-character and 10 MB caps) by script.

## Home Map
- **Active Primary Research Track — `0% → Core` Full-Room Surface Sculpture (`Qwen3.5-2B`):** `research/reasoning_geometry/path_first/` (thin 64-patch Full-Room Surface Sculpture, `0` escaped valid inputs, Tree Rungs, Helicopter-Blades, Intrinsic Strain Closure, strictly separated Sealed Final Exam).
- **Parked Frontier Track — `Kimi K3.1 Pro (2.8T)` (`< 5 min` Target):** `research/kimi_k31_lab/` (`SPRINT-1-ANATOMY-REPORT.md`, cached `106 GB` Spine + `1.18 GB` all-92-layer routers + `24` saved 2-second replay layers on `/bigtemp` — parked until the `Qwen3.5-2B` Surface Sculpture methodology is locked; never cancel already-running cluster jobs unless asked).
- **Reconciled Reference Tracks (`Qwen3.5-2B`):**
  - `research/reasoning_geometry/weight_calculus/` (finished swarm — full-room Copy Mirror `0.884` & Root Reach `0.775` reconciled into `path_first/`; Gaussian oval-soup retired).
  - `research/reasoning_geometry/` (`GEOMETRY-MANIFESTO.md`, `whole_tree/`, `mesh_map/`, `reasoning_core/` — read-only Phase-0 grading ruler and historical baselines).
- **Archived Legacy History Only:** `research/clean/` (Milestone-1 legacy — never apply Milestone-1 coarsening or merging to Reasoning Core extraction); `archive/legacy-claude/` (read-only); `CrakBox/` (separate private repo, ignore unless asked).
- **Shared Python env:** `research/clean/curves/.venv/bin/python`.
- **Clean-networks theory anchor:** `research/clean/curves/map_agents/essay.md`.
- **Cale runtime & brand:** `cale/`, `docs/PRINCIPLES.md`, `cale/brand/README.md`.

## Core Research & Engineering Hygiene
- **Treat neural networks as clean first:** Follow `essay.md` — never blame "superposition" or "cramped models" when a blurry lens fails. Inspect real circuits directly, keep positive and negative poles intact, and work realistically with recursive generalization.
- **Zero-Sampling Pure-Weight Cage (Ironclad Rule):**
  - **Discovery & core-building inputs:** ONLY frozen model weights and architecture config. Strictly **ban** external text, human prompts, model-generated sentences ("Natural Trails"), token-sequence forward passes, tokenizers, and random seeds anywhere inside map/core discovery.
  - **Hypothesis-First Pause Rule:** Whenever the sealed exam shows a gap, **pause**, diagnose the exact geometric blindness (what physical wiring signal our formula missed), and propose the next pure-weight hypothesis — **never** fall back to token sampling or prompt probing to patch a gap.
- **Bit-Exact Kept Weights & Zero-Text Resting Balance:** Keep every surviving Reasoning weight **100% bit-for-bit original in its untouched format** (no coarsening, merging, or weight smashing), preserve resting signal balance via **zero-text steady-state (DC) bias calibration**, and let the network's own geometry set the core size with no artificial cap.
- **Zero leakage, `0.0` determinism & direct signal audits:** Keep discovery and final test suites strictly disjoint, run with zero random seeds (`0.0` run-to-run diff, `TF32=False` on GPU), include `0%`-cut identity checks and matched controls, and compare live internal signals and word-for-word outputs alongside headline percentages.
- **Speedups first:** Run fast local smoke checks before GPU sweeps, cache once, and avoid chasing marginal knob tweaks when the underlying geometry is wrong.
- **Mac-Floor & Smart GPU Queue Wait (Apple M5 24 GB vs. UVA):** Never submit or widen UVA jobs onto cards worse than Apple M5 (`24 GB`, native `bf16` MPS). Strictly ban `a16`, `rtx_4000` (8 GB), `rtx_2080ti`, `a4000`, `tesla_p100`, and `gtx_1080ti`. Queue UVA jobs strictly on Better-Than-Mac cards (`h100_94gb|a100_80gb|a100_40gb|a40`, widening at most to `rtx_6000|rtx_5080|rtx_4000_ada|a4500`, `widen_after_s=0`) with `memory_gb=12..18` for quick backfill.

## Workspace Skills (Load On Demand)
- `uva-gpu-cluster`: Staging, launching, and pulling jobs on the UVA CS Slurm GPU cluster (`uva-tools` MCP).
- `cale-product`: Cale runtime UX, product architecture, licensing, and Carrot mascot brand guidelines.
- `adversarial-review`: Running fresh, isolated subagent audits on milestone reports and experiment claims.
- `visual-explainer`: Weekly hackathon check-in videos, HTML animations, and Discord updates.
- `neuron-tree-theory` *(Archived Milestone-1 Legacy Only)*: Historical Milestone-1 reference only.

## Git Hygiene
- **Branch, commit, and push after every completed step:** Work on a dedicated branch and commit + push exact clean paths to `origin` after every completed step (never large binaries, checkpoints, secrets, or untouched files from other sessions).
