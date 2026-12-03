# Locked Plain-English Vocabulary (`DEFINITIONS.md`)

> **Purpose:** Single shared vocabulary across all research sessions, living docs, and Cale engineering. Every term stays in plain physical English — no raw math jargon or hidden code shorthand.

---

## Core Concepts

- **Tree Mapping** *(replaces "wiring")*: Building a **100% draconian, microchip-standard map** of the neuron tree inside a frozen network — covering **upstream parents, same-rung twins and rivals, downstream children, which switches are open vs. gated shut, and direct skip/output connections**. A pure-weight Tree Map is certified via our **Zero-Circularity Two-Track Bar** (exact symmetry invariance, `100%` recovery on known-truth miniature circuits, `0.000` frozen-machine gate closure, and matching plain standard training on real diverse traffic — never repeatability or global cosine alone).
- **Zero-Circularity Two-Track Verification:** Splitting verification into two independent halves that never presuppose each other: **Track A** certifies Read/Write + Deleted-Neuron Config strictly on **real live network traffic** (never an imperfect proxy map); **Track B** certifies any Pure-Weight Tree Map with **zero custom Read/Write code** (pure math proofs + plain standard training comparison); **Track C** runs an **Interface Round-Trip Check** (`0.0%` handoff-format loss) and snaps both certified halves together.
- **Symmetry Invariance (Circuit Law vs. Training Fossil):** A true mathematical law of a frozen network must return the **exact same Tree Map (`0.000` change)** under any weight rescaling, neuron permutation, or highway rotation that leaves the network's answers bit-for-bit identical — cleanly separating intrinsic circuit laws from optimizer-equilibrium footprints.
- **Known-Truth Toy Circuit Proof & Frozen-Machine Gate Closure:** Two zero-data mathematical checks for pure-weight Tree Maps: (1) literal `100.00%` recovery on small, exactly solvable circuits mirroring real network pathologies; and (2) `0.000` discrepancy when plugging predicted branch shapes directly back into the real frozen switches across every single neuron.
- **Interface Round-Trip Check:** Compressing real live traffic into the exact compact format a pure-weight Tree Map outputs and checking that the Read/Write Calculator produces the exact same repair (`0.0%` handoff loss).
- **Tree Rungs** *(replaces "layers" for structural hierarchy)*: The nested levels of the neuron tree from broad early parents down to fine specialist leaves (e.g., parents → children → grandchildren).
- **One-Sided Gate (Verb Distinction):** Each neuron draws one active distinction — firing on one side and shutting off on the other. Describe neurons by the *distinction* they draw, not a flat noun list.
- **Twins vs. Rivals (Continuous Gradient):**
  - **Twins** fire together on the same patterns and can cover for each other by **addition**.
  - **Rivals** split under the same parent (firing on opposite sides of a distinction); when one is deleted, the **parent broadcasts** for the whole branch and surviving rivals **subtract** when they fire.
  - Real pairs sit on a **smooth continuous gradient** between hard twin, independent, and hard rival (never arbitrary binary boxes).
- **Credit-Splitting:** Whenever multiple surviving neurons cover one deleted neuron, their shares must split credit (summing to 1), never double-count.
- **Skip Listeners (Global Computation Graph):** Later rungs and the final output head read directly from earlier rungs across the shared highway — never trace only adjacent blocks, and never break a parent's original message while downstream listeners still read it.
- **One-Time Upfront Blueprint vs. Per-Cut Calculator:**
  - **One-Time Upfront Blueprint:** Built **once** for the frozen big model via certified draconian Tree Mapping (zero external data, zero random seeds, zero knowledge of future cuts).
  - **Per-Cut Calculator:** Pure-math repair that reads the saved upfront blueprint plus a **Configuration File** to produce any smaller version on the fly without re-probing.
- **Configuration File (Single Unified User/Developer Interface):** One explicit file specifying (a) which neurons/experts to keep vs. delete, and (b) per-deleted-child priority weights (defaulting to a neutral `1.0` with zero dataset bias, or custom values to dial capabilities up or down).
- **2-Part Theory of Distillation:**
  - **Part 1 — Structure (Zero Data):** Pure-math repair from the certified Tree Map + Configuration File.
  - **Part 2 — Fitting (Data-Tilted):** Adjusting toward a specific dataset (primarily shifting per-child frequency/priority weights — a spectrum from useful frequency tuning to overfitting).

---

## Milestone Scope Framing

- **Milestone 1 (Single Tree Rung):** Achieve **100% draconian Tree Mapping** (parents, siblings, children, live gating, skip outputs) and clean cut repair on a **single Tree Rung** (`Qwen3.5-2B` Rung 22 + companion ResNet-18 Stage 4), verified across diverse and unseen stress suites with zero data leakage.
- **Milestone 2 (Many Tree Rungs):** Scale that **exact same 100% draconian Tree Mapping** across **many Tree Rungs** (whole-network multi-rung recursion, shared early trunks, and multi-rung error propagation) on small Qwen (~2B–3B) and vision models before adding downstream optimizations.
- **Milestone 3 (Frontier Giant → Laptop Generalist):** Apply multi-rung Tree Mapping + two-level Mixture-of-Experts switchboard scaling proportionally to **Kimi K3.1 Pro (`2.8T → 30B`)**, targeting **Qwen 27B** on coding while remaining a true generalist.
- **Milestone 4 (Cale Elastic Inference Engine):** Ship one 30B generalist + compact upfront Tree Map so any smaller hardware adapts on the fly via Configuration Files.
