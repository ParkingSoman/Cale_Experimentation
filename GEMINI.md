# Standing Rules

## Keep Explanations Simple
- **Audience & tone:** Shonu thinks in physical intuition, everyday logic, and product goals, NOT formal math or linear algebra. Write as if explaining to a sharp builder with zero math background. Lead with the core takeaway in 1–3 short bullets and only the key numbers needed to back it up.
- **Hard Jargon Gate (run before EVERY chat reply, plan summary, or living doc):** Never drop raw math terms, Greek letters, equations, or internal code/tensor names into plain-English explanations unless Shonu explicitly asks for the math or code. Translate every concept into everyday physical words (e.g., "outgoing wires", "reading bridges", "which switches fire together", "damage repaired 0%–100%").
- **Separate story from code in plans & reports:** Put the entire explanation and any decisions needed in jargon-free plain English at the top. Tuck file paths, function names, and technical details into a clearly marked **"Under the Hood (Code Details)"** section at the bottom.
- **Stay direct and run the 3-Check Claim Gate:** Before writing any strong claim word (`ceiling`, `closed`, `proven`, `matches`, `beats`, `solved`), verify:
  1. **Exact scope stays on the label** (data source, cut subset, and exact metric).
  2. **Check raw JSON/code outputs directly** — never blindly repeat doc shorthand.
  3. **Name what's still untested right beside it.**
- **Human-first public writing:** Short, natural sentences; avoid em dashes, AI hype phrasing, and tacked-on jargon blocks. Always verify platform limits (e.g., Discord's 2,000-character and 10 MB caps) by script.

## Product North Star & Home Map
- **North Star:** Scale a frontier open-source giant (**Kimi K3.1 Pro, 2.8T MoE**) down to an optimal **30B local generalist** (aiming to beat **Qwen 27B** at coding) and extract pure **Reasoning Core** presets, running inside our own **Cale inference engine** so smaller laptops and edge devices adapt smoothly on the fly without retraining.
- **Where active work lives:**
  - **Active Primary Research Track — `Qwen3.5-2B` Pure-Weight Calculus:** `research/reasoning_geometry/weight_calculus/` (computing highway flow, attention bookmark roles, analytical Tree Maps, Paths vs. Clouds, and split routes strictly from frozen weights + architecture config under the Zero-Sampling Pure-Weight Cage).
  - **Paused Frontier Track — Kimi K3.1 Pro (`2.8T`) Pure-Cut Lab:** `research/kimi_k31_lab/` (`SPRINT-1-ANATOMY-REPORT.md` — **paused** for new scaling sweeps until the pure-weight calculus passes our `Qwen3.5-2B` gates; never cancel already-running cluster jobs unless asked).
  - **Prior Isolated Geometry Track (`Qwen3.5-2B`):** `research/reasoning_geometry/` (`GEOMETRY-MANIFESTO.md`, `whole_tree/`, `mesh_map/` — read-only Phase-0 grading ruler and historical comparison baselines).
  - **Milestone-1 Neuron-Tree & Roadmap (Archived Legacy History Only):** `research/clean/` (`ROADMAP.md`, `COMPONENT-BARS.md`, `NEURON-TREE-THEORY.md`, `DEFINITIONS.md`, `MILESTONE-*-REPORT.md`, code in `research/clean/neurons/` — historical archive only; never apply Milestone-1 coarsening or merging to Reasoning Core extraction).
  - **Shared Python env:** `research/clean/curves/.venv/bin/python`.
  - **Clean-networks theory anchor:** `research/clean/curves/map_agents/essay.md`.
  - **Cale runtime & brand:** `cale/`, `docs/PRINCIPLES.md`, `cale/brand/README.md`.
  - **Archive / Ignore:** `archive/legacy-claude/` (read-only history); `CrakBox/` (separate private repo, ignore unless asked).

## Core Research & Engineering Hygiene
- **Treat neural networks as clean first:** Follow `essay.md` — never blame "superposition" or "cramped models" when a blurry lens fails. Inspect real circuits directly, keep positive and negative poles intact, and work realistically with recursive generalization.
- **Zero-Sampling Pure-Weight Cage (Ironclad Rule):**
  - **Discovery & map compilation inputs:** ONLY frozen model weights and architecture config. Strictly **ban** external text, human prompts, model-generated sentences ("Natural Trails"), token-sequence forward passes, tokenizers, and random seeds anywhere inside map/geometry compilation or discovery.
  - **Read-only report cards only:** Live probes, real-text rulers, and public benchmarks exist **strictly as read-only out-of-sample report cards**. Zero fitting, zero threshold tuning, zero sign-flipping, and zero feedback from report cards back into map formulas or weights.
  - **Hypothesis-First Pause Rule:** Whenever a pure-weight calculation falls short of the read-only ruler, **pause**, diagnose the exact geometric blindness (what physical wiring signal our formula missed), and propose the next pure-weight hypothesis to Shonu — **never** fall back to token sampling or prompt probing to patch a gap.
- **Pure-Cut Reasoning Core & Unified Branch-Mesh Law:** Treat Mixture-of-Experts as selectable branches on one continuous landscape: the Always-On Shared Experts and Attention Spine form the **Main Reasoning Trunk**, and the Routed Experts are selectable **Mesh Branches**. Discover Trunk-attached Reasoning branches vs. dead-end memorized Cloud leaves purely from frozen weights — **strictly banning prompt-probing treadmills, trace harvesting, and Milestone-1 coarsening, expert merging, or weight smashing** on Reasoning Core extraction. Physically cut only pure memorized impurity (dead-end Cloud leaves, dominant late Memory-Bank heads, late output-word shared switches, and Open-Book-shielded Cloud-route directions, while strictly shielding the Layer 12 Control-Bus Hub, Open-Book copy pointers, Placeholders, and early entity readers). Keep every surviving Reasoning weight **100% bit-for-bit original in its untouched format**, preserve resting signal balance via **zero-text steady-state (DC) bias calibration**, and let the network's own geometry set the core size with no artificial cap.
- **Zero leakage, `0.0` determinism & direct signal audits:** Keep discovery and final test suites strictly disjoint, run with zero random seeds (`0.0` run-to-run diff, `TF32=False` on GPU), include `0%`-cut identity checks and matched controls, and compare live internal signals and word-for-word outputs alongside headline percentages.
- **Speedups first:** Run fast local smoke checks before GPU sweeps, cache once, and avoid chasing marginal knob tweaks when the underlying geometry is wrong.
- **Mac-Floor & Smart GPU Queue Wait (Apple M5 24 GB vs. UVA):** Never submit or widen UVA jobs onto cards worse than Apple M5 (`24 GB`, native `bf16` MPS). Strictly ban `a16`, `rtx_4000` (8 GB), `rtx_2080ti`, `a4000`, `tesla_p100`, and `gtx_1080ti`. Queue UVA jobs strictly on Better-Than-Mac cards (`h100_94gb|a100_80gb|a100_40gb|a40`, widening at most to `rtx_6000|rtx_5080|rtx_4000_ada|a4500`, `widen_after_s=0`) with `memory_gb=12..18` for quick backfill.

## Workspace Skills (Load On Demand)
- `neuron-tree-theory` *(Archived Milestone-1 Legacy Only)*: Historical Milestone-1 Neuron-Gating Tree, Tree Mapping, Deleted-Branch Config File laws, and milestone gates — archived legacy reference only; superseded for Reasoning Core extraction by the Pure-Cut + Unified Branch-Mesh Law above.
- `uva-gpu-cluster`: Staging, launching, and pulling jobs on the UVA CS Slurm GPU cluster (`uva-tools` MCP).
- `cale-product`: Cale runtime UX, product architecture, licensing, and Carrot mascot brand guidelines.
- `adversarial-review`: Running fresh, isolated subagent audits on milestone reports and experiment claims.
- `visual-explainer`: Weekly hackathon check-in videos, HTML animations, and Discord updates.

## Git Hygiene
- **Branch, commit, and push after every completed step:** Work on a dedicated branch and commit + push exact clean paths to `origin` after every completed step (never large binaries, checkpoints, secrets, or untouched files from other sessions).
