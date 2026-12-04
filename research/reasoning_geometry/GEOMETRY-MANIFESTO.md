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
