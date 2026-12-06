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
- **North Star:** Scale a frontier open-source giant (**Kimi K3.1 Pro, 2.8T MoE**) down to an optimal **30B local generalist** (aiming to beat **Qwen 27B** at coding) and extract pure **Reasoning Core** presets (`100%` intelligence when paired with a search engine / external knowledge tool), running inside our own **Cale inference engine** so smaller laptops and edge devices adapt smoothly on the fly without retraining.
- **Where active work lives:**
  - **Kimi K3.1 Pro (`2.8T`) Network-Lens Tree Core Lab (Active Frontier Track):** `research/kimi_tree_core/` (clean-slate Whole-Network Tree, Logical Tree Rungs, Bookmark Geometry, and Pull-Only-Survivors carving on untouched `2.78T` `Kimi-K3.1-Pro`; reuses untouched engine/fetcher plumbing from `research/kimi_k31_lab/`).
  - **Unified Reasoning Geometry (Certified `Qwen3.5-2B` Theory Anchor):** `research/reasoning_geometry/` (`GEOMETRY-MANIFESTO.md`, `whole_tree/UNIFIED-TREE-THEORY.md`, `whole_tree/SCALING-PLAYBOOK.md`, `mesh_map/UNIFIED-MESH-THEORY.md`, `mesh_map/MESH-SCALING-PLAYBOOK.md`).
  - **Milestone-1 Neuron-Tree & Roadmap (Archived Legacy History Only):** `research/clean/` (`ROADMAP.md`, `COMPONENT-BARS.md`, `NEURON-TREE-THEORY.md`, `DEFINITIONS.md`, `MILESTONE-*-REPORT.md`, code in `research/clean/neurons/` — historical archive only; never apply Milestone-1 coarsening or merging to Reasoning Core extraction).
  - **Shared Python env:** `research/clean/curves/.venv/bin/python`.
  - **Clean-networks theory anchor:** `research/clean/curves/map_agents/essay.md`.
  - **Cale runtime & brand:** `cale/`, `docs/PRINCIPLES.md`, `cale/brand/README.md`.
  - **Archive / Ignore:** `archive/legacy-claude/` (read-only history); `CrakBox/` (separate private repo, ignore unless asked).

## Core Research & Engineering Hygiene
- **Treat neural networks as clean first:** Follow `essay.md` — never blame "superposition", "cramped models", or "dual-purpose early layers" when a blurry lens fails. Inspect real circuits directly, keep positive and negative poles intact, and remember MoE experts are an anti-superposition architecture.
- **Network's Own Lens First (No Human Architecture Boxes, Zero Probing Drift):** Never equate human-made architecture buckets ("Always-On Spine", hardcoded human layer bands `L1-61` vs `L62-91`) with Reasoning vs. Encyclopedia. Measure every piece writing onto the continuous highway — heads, shared switches, routed experts, and switches inside surviving experts — uniformly through the network's own geometry: **Intrinsic Logical Tree Rungs** (causal hop depth from raw words), **Downstream Reuse / Fan-Out**, **Attention Bookmarks (Placeholders / Open-Book Pointers / Control-Bus)**, and **Path Rail Parallelism vs. Word-Pinned Cloud Basins**, discovered from **frozen weights + Zero-Text Natural Trails** (strictly banning prompt-probing treadmills, label-fitted cut selection, and Milestone-1 coarsening/merging). Use strictly unseen Search-Paired benchmarks purely as a read-only thermometer, keep every surviving Reasoning weight **100% bit-exact original** with zero-text resting-signal balance, and pull ONLY surviving experts via surgical byte-range fetching instead of downloading `1.4 TB` of dead experts.
- **Zero leakage, `0.0` determinism & direct signal audits:** Keep discovery and final test suites strictly disjoint, run with zero random seeds (`0.0` run-to-run diff, `TF32=False` on GPU), include `0%`-cut identity checks and matched controls, and compare live internal signals and word-for-word outputs alongside headline percentages.
- **Speedups first:** Run fast local smoke checks before GPU sweeps, cache once, and avoid chasing marginal knob tweaks when the underlying geometry is wrong.
- **Mac-Floor & Smart GPU Queue Wait (Apple M5 24 GB vs. UVA):** Never submit or widen UVA jobs onto cards worse than Apple M5 (`24 GB`, native `bf16` MPS). Strictly ban `a16`, `rtx_4000` (8 GB), `rtx_2080ti`, `a4000`, `tesla_p100`, and `gtx_1080ti`. Queue UVA jobs strictly on Better-Than-Mac cards (`h100_94gb|a100_80gb|a100_40gb|a40`, widening at most to `rtx_6000|rtx_5080|rtx_4000_ada|a4500`, `widen_after_s=0`) with `memory_gb=12..18` for quick backfill.

## Workspace Skills (Load On Demand)
- `neuron-tree-theory` *(Archived Milestone-1 Legacy Only)*: Historical Milestone-1 reference only; superseded for Reasoning Core extraction by the Network's Own Lens + Unified Tree/Mesh laws above.
- `uva-gpu-cluster`: Staging, launching, and pulling jobs on the UVA CS Slurm GPU cluster (`uva-tools` MCP).
- `cale-product`: Cale runtime UX, product architecture, licensing, and Carrot mascot brand guidelines.
- `adversarial-review`: Running fresh, isolated subagent audits on milestone reports and experiment claims.
- `visual-explainer`: Weekly hackathon check-in videos, HTML animations, and Discord updates.

## Git Hygiene
- **Branch, commit, and push after every completed step:** Work on a dedicated branch and commit + push exact clean paths to `origin` after every completed step (never large binaries, checkpoints, secrets, or untouched files from other sessions).
