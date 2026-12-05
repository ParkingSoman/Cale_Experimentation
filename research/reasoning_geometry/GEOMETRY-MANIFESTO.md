# Unified Reasoning Geometry Manifesto (`Qwen3.5-2B`)

> **Clean-Slate Rule:** This folder (`research/reasoning_geometry/`) is an **isolated workspace**. Do NOT import legacy Milestone-1 `m1_llm` scripts, do NOT reuse the unfinished 5-word Milestone-1 map, and do NOT split the model into "4 separate organs."

---

## 1. One Unified Geometric Object: The Landscape (Mesh)

A trained language model (`Qwen3.5-2B`) is **one continuous geometric landscape** through which thoughts move from start to finish. Every piece of the model shapes that single landscape.

We study it through **just three geometric structures**:

1. **Paths (Strong ↔ Flexible Reasoning Paths):**
   - **Strong Reasoning Paths:** Rigid, repeatable trajectories (logic, arithmetic, code execution, strict syntax) that stay **unchanged** when you swap out specific names, entities, or numbers.
   - **Flexible Reasoning Paths:** Adaptable trajectories (reading a fresh passage, connecting ideas, drawing analogies, tracking shifting context) that bend smoothly across varied phrasing and novel entities.
2. **Clouds (Encyclopedia Knowledge Pockets):**
   - Localized basins pinned to specific real-world names, dates, places, and memorized trivia. Swap the entity name to a made-up name in the same sentence structure and the cloud goes dark.
3. **Attention Placeholders (Markers in the Landscape):**
   - Landmarks the model drops onto key positions (commas, newlines, pronouns, operators, variable names, ends of numbers) so an active path can park an intermediate thought and jump back to it later.

---

## 2. Clean-Network Mindset & Working Around Recursive Generalization

Grounded in *Neural Networks Are Already Clean* (`research/clean/curves/map_agents/essay.md`):

- **Never blame "superposition" for a blurry tool:** If a filter mixes reasoning and trivia together, blame the filter first and look closer at the actual landscape.
- **Think in actions (verbs), both sides intact:** Every switch pushes flow along *both* its positive side and its negative side (plus the double-negative multiplying regime). Never throw away negative poles.
- **Work *around* recursive generalization realistically:** Real clean units often have a main core plus smaller related offshoots arriving along separate routes. Never require every kept piece to be 100% single-purpose; instead separate **core flow vs. side-pocket strength** and **distinct incoming/outgoing routes** on the mesh.

---

## 3. Honest Two-Bar Standard (Strictly Unseen Tests)

- **Bar 1 (Keep Thinking & Reading Intact):** Preserve strong reasoning (mental math, scratchpad math, logic, code tracing, `GSM8K`, `MBPP`, `CRUXEval-O`, `ARC-Challenge`) and flexible open-book reading (`HotpotQA`, `SQuAD v2`, novel passages) at untouched `Qwen3.5-2B` quality.
- **Bar 2 (Erase Memorized Trivia Clouds):** Collapse closed-book encyclopedia recall (free recall, 10-way choice toward `10%` coin flip, `TriviaQA`) without breaking open-book reading of the exact same facts.
- **Discipline:** Discovery probes stay strictly disjoint from final verification suites; pure-weight maps use zero external text, `0.0` determinism, and exact symmetry invariance.

---

## 4. Verified Landscape Discoveries (`Qwen3.5-2B`, `feat/unified-landscape-geometry`)

1. **Both Poles + Double-Negative Flow Matter (`phase1_landscape_xray.json`):** Classic positive firing carries only `25%–28%` of causal flow; negative poles carry an equal `25%–28%`, and the double-negative multiplying regime carries `47%–49%` of reasoning/open-book flow.
2. **Entity Recognition Is Early; Pure Cloud Lookup Is Late (`5.4×` Split):** Recognizing entity names sits early (`57.4%` in `Rungs 0–7`), as do Strong/Flexible Reasoning Paths (`57%–65%` in `Rungs 0–7`, only `8.5%` in `Rungs 16–23`), while pure memorized Cloud lookup piles up late (`46.0%` in `Rungs 16–23`).
3. **Recursive Generalization Solved by Route Detachment (`phase1b_route_geometry_xray.json`):** Only `1.7%` of switches are pure Clouds (`3.4%` of trivia mass), while `11.9%` are Core+Offshoot overlaps carrying `41.7%` of trivia mass (`12×` more). Detaching just `16–64` Path-orthogonal Cloud directions (zero neurons deleted) held `100%` parity on identical-format unseen Math/Logic/Code (`+11.1` pts at `k=16`), hit `100.0%` Open-Book Reading (`k=64`), and crushed unseen trivia free recall `82% → 8%` (random orthogonal control: `74%–76%`; inside-path control: `0.0%`).
4. **100% Pure-Weight Landscape Law (`phase2_pure_weight_landscape.json`, `phase2b_verify_reasoning_core.json`):** Across `10/10` late rungs (`14–23`), Paths align with nonlinear decision-gate doors (`1.26–1.47`) while Clouds surge along linear value doors (`1.05–1.10`) with a **`27.5×` automatic phase transition** in frozen weights starting at `Rung 15`. Folding the **Dual-Protected (Decision-Gate + Individual Placeholder-Head) Value-Route Detachment** statically into `Qwen3.5-2B` (zero external text, `1e-15` symmetry invariance, `1.55e-06` static fold accuracy):
   - **`k=128` (`UpOnly`, Auto-Depth):** `60.0%` same-format reasoning (vs `48.9%` untouched: Math `60%`, Logic `100%`, Code `20%`), `90.0%` Open-Book, `85.4% / 86.9%` Code/Math word match (`42×–61×` lower mismatch than inverted control), **`14` takeovers** out of `147,456` switches (`1,113×` fewer than inverted control's `15,576`!).
   - **`k=512` (`UpOnly`, Auto-Depth):** `56.7%` same-format reasoning (beats untouched `48.9%`), `50.0%` Scratchpad Math, cuts unseen trivia free recall **`82% → 14%`** (`-68` pts) and 10-way choice **`100% → 70%`**.
5. **Honest Open Gaps Next:** (a) Push 10-way trivia choice from `70%` down toward `10%` coin flip without losing Open-Book (`61.5%` at `k=512`), (b) turn detached route dimensions into physical weight-matrix compression (actually shrinking model size below `1.88B`), and (c) verify on full public benchmarks (`GSM8K`, `MBPP`, `CRUXEval-O`, `HotpotQA`, `SQuAD v2`, `TriviaQA`).
