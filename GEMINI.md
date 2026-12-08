# Standing Rules & Network-Native Constitution

> Keep this file short, non-contradictory, and strictly tied to the network's own lens. Archived/parked ideas live in [archived_ideas.md](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/archived_ideas.md).

## 1. The Goal (`>= 100.0%` Breakthrough or FAIL — Never Quantization, Never Incrementalism)
- **North Star:** Extract a standalone local **Reasoning Core** (`< 1%` / **few-billion-parameter laptop-class** inside our **Cale** runtime) that **ties or beats the `2.78T` frontier giant (`>= 100.0%` real intelligence when paired with passages, docs, code, or tools)** — aiming for **#1 (or tied #1) open-weight intelligence in the world on a laptop**, with **zero memorized encyclopedia bloat**.
- **Breakthrough Ambition Law (`100×` Ambition — Propagated Across Every Session):** Extracting a few-billion-parameter Core that ties or beats a `56B` or `2.78T` MoE is an *insane* goal that **cannot be reached by safe, incremental tinkering**. NEVER celebrate small sparks (*"a 2–3× discrepancy"*, *"a 12.5% head cut"*, *"keeping 50% of experts"*) as progress or stop at timid ablations that still leave half the model intact. Every experiment must attack the **order-of-magnitude structural breakthrough** directly (e.g., collapsing `256`/`896` load-balanced Parents into a tiny universal operational core, testing extreme boundary laws that separate `2B` from `56B`, and pushing every genuine geometric spark until it either produces a **step-change breakthrough** or gets cleanly falsified so we pivot to a bolder mechanism).
- **Anti-Quantization Law (`95%` Is a FAIL):** We are NOT building lossy compression, quantization, or distillation. Never celebrate proxy metrics (single-layer vector cosine, routing-mass share, AUROC) or a "small 5% drop" as success. Only **`>= 100.0%` end-to-end intelligence + `0%` encyclopedia bloat at tiny Core scale** passes.

## 2. The Network's Lens Only (Hard Ban on Human Boxes)
- **Speak & Think Strictly in Geometry:** Frame every hypothesis, discovery script, and report strictly in the network's own geometric objects on **one unified computational manifold**:
  - **Tree Rungs** (continuous logical depth emerging from causal wiring, never discrete storage shelves),
  - **Attention Bookmarks (Tiny High-Leverage Control Surface):** The `~1%` cross-position steering system that links words/variables across context and gates downstream behavior — treat its tiny size as a superpower, never a limitation, and never anchor it on punctuation alone.
  - **Explicit Parent → Child Trees (Zero Superposition Assumption):** Every routing gate (MoE or dense) is a **Parent** feeding **Children** (splitting dual sign doors `+ × +` vs. `− × −` per `essay.md`) into downstream **Grandchildren**. Never assume arbitrary superposition.
  - **Reasoning Paths vs. Interconnected Encyclopedia Clouds:** World knowledge is densely interconnected and re-converges with reasoning (NOT isolated dead-end cul-de-sacs). Separate **Bookmark-steered, constantly reused moderate operations** from **static-entity, rare extreme-tail memorization lookups**.
  - **One Coupled, Shrinkable Object (NO Sacred Fixed Spine):** Never treat shared folds, attention projections, or residual width as an untouchable floor. When memorized branches are removed, every supporting transport direction across the whole network shrinks with them.
- **Zero Human Boxes in Discovery:** NEVER frame thinking, code, or explanations around human storage shelves (*layers, MoE slots, routers, always-on spine, guessed head job titles*) or human task silos (*code, math, chat, rings*). All discovery scripts import **only** `UnifiedNetworkCanvas` (`canvas_api.py`). Translation to/from physical storage tensors lives strictly inside isolated `boundary/` adapters (enforced mechanically by `.agents/hooks.json` + `tools/geometry_lens_guard.py`).

## 3. Fast-Iteration Lab Before Frontier Scale
- **Prove End-to-End on `Qwen/Qwen4-35B-A3B` First:** `Qwen4-35B-A3B` (`40` layers, `3` Gated DeltaNet + `1` Qwen Sparse Attention, `256` MoE Parents × `512` Children, `4`-stream HyperConnections, plus explicit `20.5B` PLE N-gram table) is the exact hybrid architectural sibling of `2.78T` Kimi K3.1 Pro. Prove the blind `>= 100.0%` law end-to-end here first, then transfer it unmodified to `2.78T` Kimi. Always query live `modal billing summary --json` (`adjustments.credits`, `$10.99` remaining as of Stage 9) before/after every Modal run and log exact spend deltas to `research/qwen4_35b_lab/out/modal_spend_log.jsonl`.
- **No Constant DC Injection on Low-Rank Carriers:** Verified on Kimi `L91–L92` (`eff_rank = 1.06`): never inject static mean biases onto removed folds where sign cancellation causes norm blowups (`no_dc` restored `0.994` match).

## 4. Strict Blind Build-vs-Exam Firewall (Zero Grade-As-You-Go Tuning)
- **Discover Purely From Intrinsic Geometry:** Build and lock a candidate Core **100% blind** using only intrinsic shape, Tree Rungs, Folds, Paths, Clouds, and Bookmarks over undifferentiated trajectories — ZERO labels, ZERO benchmarks, ZERO accuracy scores during discovery.
- **Never Grade-and-Tune:** Do NOT iterate on benchmark errors or run benchmark-guided tuning loops. Lock the geometric Core blind first, then run the strictly separated sealed exam **once** to test whether the geometric principle holds. If it fails, return solely to understanding the **geometry itself**.

## 5. Communication, Determinism & Engineering Hygiene
- **Plain English First (Hard Jargon Gate & 3-Check Claim Gate):** Lead with 1–3 short plain-English bullets + key numbers. No raw math jargon, Greek letters, equations, or internal tensor names above **"Under the Hood (Code Details)"**. Before any strong claim, verify raw outputs directly and name what remains untested.
- **Determinism & Mac-Floor UVA Routing:** Exact `0.0` run-to-run determinism, `TF32=False`, zero random seeds. Never submit/widen UVA jobs onto cards worse than Apple M5 (`24 GB`, `bf16`) — use `h100_94gb|a100_80gb|a100_40gb|a40` (widening at most to `rtx_6000|rtx_5080|rtx_4000_ada|a4500`, `widen_after_s=0`, `memory_gb=16..18`).
- **Git Hygiene:** Branch, commit exact clean paths, and push to `origin` after every completed step.

## Home Map
- **Living Ideas & Findings Ledger (READ FIRST — Never Drop Ideas):** `research/qwen4_35b_lab/IDEAS_AND_FINDINGS.md`
- **Active Fast-Iteration MoE Lab (`Qwen4-35B-A3B`):** `research/qwen4_35b_lab/geometry_canvas/` (`canvas_api.py` for discovery; `boundary/` for isolated storage translation; `sealed_exam/` for blind eval)
- **Frontier Kimi Canvas (`2.78T`):** `research/kimi_k31_lab/geometry_canvas/` (`canvas_api.py`, `boundary/`, `sealed_exam/`)
- **Mechanical Lens Guard:** `tools/geometry_lens_guard.py` & `.agents/hooks.json`
- **Archived/Parked Ideas:** `research/reasoning_geometry/archived_ideas.md`
- **Clean-Networks Anchor & Python Env:** `research/clean/curves/map_agents/essay.md`, `research/clean/curves/.venv/bin/python`
- **Cale Runtime & Brand:** `cale/`, `docs/PRINCIPLES.md`, `cale/brand/README.md`
- **Skills (Load On Demand):** `uva-gpu-cluster`, `cale-product`, `adversarial-review`, `visual-explainer`
