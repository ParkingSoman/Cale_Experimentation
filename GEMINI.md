# Standing Rules

## Keep Explanations Simple
- **Audience & tone:** Shonu thinks in physical intuition, everyday logic, and product goals, NOT formal math or linear algebra. Write as if explaining to a sharp builder with zero math background. Lead with the core takeaway in 1–3 short bullets and only the key numbers needed to back it up (e.g., "0% to 100% damage repaired").
- **Hard Jargon Gate (run before EVERY chat reply, plan summary, or theory doc):** Never drop raw math terms, Greek letters, equations, or internal code/tensor names into explanations unless Shonu explicitly asks for the math or code. Translate every concept into everyday words:
  - Instead of `Cov`, `M2`, `G_z`, `offdiag_pearson` -> say **"the map of which neurons fire together"** / **"how well our map matches real photos"**.
  - Instead of `Gaussian`, `Hermite`, `kurtosis`, `eff_rank` -> say **"smooth bell-curve shortcut"** / **"spiky vs. smooth firing"** / **"how many distinct patterns it captures"**.
  - Instead of `Jacobian`, `nullspace`, `cosine`, `ridge`, `L2`, `KL` -> say **"what matters to the final answer"** / **"extra slack in the weights"** / **"how similar two repairs are"** / **"damage repaired (0%–100%)"**.
  - Instead of raw code/layer names (`conv2[:, K]`, `bn2`, `downsample`, `R40_ctr`) -> say **"outgoing wires"**, **"built-in volume dial"**, **"shortcut wire"**, **"center pixel"**.
- **Separate story from code in plans & reports:** In `/plan` artifacts and walkthroughs, put the entire explanation and any decisions needed in jargon-free plain English at the top. Tuck file paths, function names, and technical details into a clearly marked **"Under the Hood (Code Details)"** section at the bottom.
- **Stay optimistic, direct, and run the 3-Check Claim Gate:** Keep clear momentum (skip timid filler like "maybe/perhaps"), but **before** writing any strong claim word (`ceiling`, `closed`, `proven`, `matches`, `beats`, `solved`), verify:
  1. **Exact scope stays on the label:** Never drop data source (`weights-only` vs. `real-data`), cut subset (`small cuts` vs. `all cuts`), or metric (`layer L2` vs. `final KL`) just to make a headline punchier.
  2. **Check raw outputs, don't blindly inherit doc shorthand:** Verify against the actual JSON/code before repeating `"ceiling"` or `"closed"` as fact.
  3. **Name what's still untested right beside it:** State plainly what remains untested instead of implying it is settled.
- **Human-first public writing (Discord, posts, explainers):** Write short, natural sentences. Avoid em dashes, AI hype phrasing, and tacked-on "(For ML folks)" jargon blocks. Always verify hard platform limits (e.g., Discord's 2,000-character and 10 MB caps) by script before delivering.

## Product North Star & Home Map
- **North Star:** Take the single strongest open-source frontier giant — target: **Kimi K3.1 Pro (2.8T MoE)** — and use our neuron-tree calculations to scale the **entire model proportionally down to an optimal 30B total generalist** (natural sparse active scaling for fast local speed, aiming to beat **Qwen 27B** at coding). Then run that one 30B model + tiny helper map in our own **Cale inference engine** so any smaller laptop, desktop, or edge device below 30B **instantly adapts on the fly** via explicit **Configuration Files** (which neurons/experts to keep vs. delete, zero separate gigabyte downloads, zero per-size retraining), with non-agentic capability-based degradation as an explicit **Frontier Bonus Track**.
- **Where active work lives:**
  - Master end-goal roadmap: `research/clean/ROADMAP.md` (canonical multi-milestone ladder & MoE/frontier notes).
  - Living theory & vocabulary: `research/clean/NEURON-TREE-THEORY.md` (single source of truth).
  - Active research code & outputs: `research/clean/neurons/` (Python env: `research/clean/curves/.venv/bin/python`).
  - Milestone reports & evidence: `research/clean/MILESTONE-*-REPORT.md` and `research/clean/MILESTONE-*-EVIDENCE.md`.
  - Cale runtime & brand: `cale/`, `docs/PRINCIPLES.md`, `cale/brand/README.md`.
  - Historical archive (read-only context, never active rules): `archive/legacy-claude/` and pre-s9 folders in `research/clean/`.
  - Separate private repo (ignore unless asked): `CrakBox/`.

## Timeless Research & Engineering Principles
- **Think from first principles & adopt battle-tested cross-domain pipelines:** Diagnose *why* something happens from neuron-tree and control-flow gating physics (`research/clean/curves/map_agents/essay.md`) before patching symptoms. Trace parents and children directly across the full read/write graph, keep primitives non-overlapping, copy proven mature pipelines (e.g., VLSI FRAIG/ATPG, formal verification, control theory) before inventing heuristics, hold a strict `1.00` zero-tolerance bar on intrinsic circuit laws, and prioritize scalable one-time offline algorithms that export a tiny static blueprint.
- **Single unified Cale Configuration File & calculator split:** All user/developer choices live in **one** Cale Configuration File (which neurons to keep vs. coarsen + per-child frequency/priority adjustments defaulting to a neutral `1.0` — never frame separate "config file tiers"). Keep the Stage-1 **Calculator** as a pure math engine with zero dataset assumptions, and treat Stage-2 training as searching for a dataset-tilted configuration.
- **Continuous gradients, zero-seed determinism & 100% input spectrum:** Never split continuous physical laws into arbitrary binary boxes ("good vs. blah inputs", "twins vs. rivals") or bias toward "comprehensible-only" inputs. Compute exact continuous relationship numbers directly with **zero random seeds (`0.0` run-to-run diff)** and **`0.00%` refinement creep when doubled** (using local-cone architectures that scale to multi-trillion-parameter models), and grade across the full input spectrum including high-tension stress suites.
- **Anti-circularity, metric audits & foreign test suites:** Never bake theory hypotheses as constraints on training yardsticks. Compare against actual saved, converged, non-memorizing checkpoints on identical editable weights and test splits, always include never-trained-on foreign test suites alongside the primary split, and audit proxy metrics before trusting headlines.
- **Weights-only & network-agnostic first:** Prefer calculations using only the network's own weights that generalize across vision models and LLMs. Never treat real-photo maps as an unbiased "gold standard" (use them strictly as biased sanity diagnostics). Measure kept-neuron drift and job faithfulness empirically.
- **Reject broad-average compromises & global dampening dials:** Treat broad averages or global step-damping hacks as symptoms of missing physical coupling — solve the coupling directly, and test genuinely distinct approaches side-by-side within a tight scope.
- **Speedups first & question inherited guardrails:** Check for easy wins (caching, one GPU model copy, fast solves, two-speed rapid screening before full-vocab verification) before long sweeps, and audit legacy scripts to separate real physical limits from stale friction.
- **Mac-Floor & Smart GPU Queue Wait (measured Apple M5 24 GB vs. UVA):** Never submit or widen UVA jobs onto cluster GPUs slower or smaller than our local Apple M5 (`24 GB` unified memory, native `bf16` MPS — empirically `2.3×` faster than UVA's 8 GB `rtx_4000` with `3×` the memory and zero queue). Strictly exclude `a16`, `rtx_4000` (8 GB), `rtx_2080ti` (11 GB), `a4000`, `tesla_p100`, and `gtx_1080ti`. When `gpu_free` shows zero Better-Than-Mac GPUs free right now, run rapid Layer-22 / fitting experiments **immediately on the local Apple M5**, and queue heavy full-model or exact milestone jobs strictly on **Better-Than-Mac UVA cards** (`h100_94gb|a100_80gb|a100_40gb|a40`, widening at most to `rtx_6000|rtx_5080|rtx_4000_ada|a4500`, `widen_after_s=0`) with a patient **~25-minute background wait window** while continuing local M5 iteration.
- **Living theory & strict milestone gates:** Keep `research/clean/NEURON-TREE-THEORY.md` up to date with Core Tenets, Current Gap & Done Bar, Proven findings, Open Ideas, and Dead Ends. Keep cut scope and editable-weight scope distinct, and hold formal milestone sign-off until a standalone evidence-linked report passes external adversarial review.

## Workspace Skills (Load On Demand)
- `neuron-tree-theory`: Research session workflow, deep experiment hygiene, neuron-reading checklist, and milestone gate protocol.
- `uva-gpu-cluster`: Staging, launching, and pulling jobs on the UVA CS Slurm GPU cluster (`uva-tools` MCP).
- `cale-product`: Cale runtime UX, product architecture, licensing, and Carrot mascot brand guidelines.
- `adversarial-review`: Running fresh, isolated subagent audits on milestone reports and experiment claims.
- `visual-explainer`: Weekly hackathon check-in videos, HTML animations, and Discord updates.

## Git Hygiene
- **Branch, commit, and push after every completed step:** Spin up a dedicated branch for each new experiment track and commit + push to `origin` after every completed step, milestone, experiment suite, or doc update so progress never depends on files living only on the Mac. Always stage exact clean paths (code, living docs, reports, lightweight JSON evidence — never large binaries, checkpoints, secrets, or another active session's untouched files).
