# Locked Plain-English Vocabulary (`DEFINITIONS.md`)

> **Purpose:** Single shared vocabulary across all research sessions, living docs, and Cale engineering. Every term stays in plain physical English — no raw math jargon or hidden code shorthand.

---

## Core Concepts

- **Tree Mapping** *(replaces "wiring")*: Deriving a **100% accurate, zero-probing map** of the neuron tree **purely from the frozen weights of the network** — covering **upstream Parents → Children (opening vs. vetoing switches), same-rung Twins and Rivals, multi-route splits, cross-position attention bridges, and open vs. shut downstream child switches** across every Tree Rung. No external text, no synthetic token rollouts, no random/QMC noise clouds, no arbitrary constants, and no fake toy circuits.
- **Real-Model Non-Circular Verification:** Grading any Pure-Weight Tree Map directly on the **real trained network** (`Qwen3.5-2B`, never hand-built random-weight toy circuits): (1) **Exact Symmetry Invariance** (`0.000` change under function-preserving wire rescaling, neuron permutation, or highway rotation), (2) **100% Network Completeness & `0.0` Determinism** (every neuron across all 24 rungs awake, `run 1 == run 2`), (3) **Real-Model Causal Knock-Out Checks** (silencing predicted Parents/Vetoes inside the frozen model on held-out read-only test text must shift Child firing as predicted vs. random knock-outs), and (4) **Direct Repair & Saved-Checkpoint Parity** across unseen suites.
- **Symmetry Invariance (Circuit Law vs. Training Fossil):** A true mathematical law of a frozen network must return the **exact same Tree Map (`0.000` change)** under any weight rescaling, neuron permutation, or highway rotation that leaves the network's answers bit-for-bit identical — cleanly separating intrinsic circuit laws from optimizer-equilibrium footprints.
- **Real-Model Causal Knock-Out Check:** Testing falsifiable predictions of our Pure-Weight Tree directly on the frozen trained model at grading time: silencing predicted upstream Parents must drop their predicted Child's real firing far more than silencing matched random upstream neurons, while silencing predicted Vetoes shifts the Child in the opposite direction.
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
- **Configuration File (Optional "Controlled Overfitting" Dial):** One explicit file specifying (a) which neurons/experts to keep vs. delete, and (b) optional per-deleted-branch priority weights (defaulting to `1.0` = 100% pure Universal Structure from the weight tree; tilting away from `1.0` captures strictly the non-universal overfitting/specialization a developer or target dataset wants — never a trained per-cut trail selector).
- **2-Part Theory of Distillation:**
  - **Part 1 — Universal Structure (Zero Probing, Pure Weights):** Objective Neuron-Gating Tree derived purely from the frozen weights (`1.0` neutral everywhere).
  - **Part 2 — Controlled Overfitting (Configuration File):** Optional per-deleted-branch priority shifts capturing the non-universal frequency bias of a specific dataset or developer preference.

---

## Milestone Scope Framing

- **Milestone 1 (Single Tree Rung):** Achieve **100% draconian Tree Mapping** (parents, siblings, children, live gating, skip outputs) and clean cut repair on a **single Tree Rung** (`Qwen3.5-2B` Rung 22 + companion ResNet-18 Stage 4), verified across diverse and unseen stress suites with zero data leakage.
- **Milestone 2 (Many Tree Rungs):** Scale that **exact same 100% draconian Tree Mapping** across **many Tree Rungs** (whole-network multi-rung recursion, shared early trunks, and multi-rung error propagation) on small Qwen (~2B–3B) and vision models before adding downstream optimizations.
- **Milestone 3 (Frontier Giant → Laptop Generalist):** Apply multi-rung Tree Mapping + two-level Mixture-of-Experts switchboard scaling proportionally to **Kimi K3.1 Pro (`2.8T → 30B`)**, targeting **Qwen 27B** on coding while remaining a true generalist.
- **Milestone 4 (Cale Elastic Inference Engine):** Ship one 30B generalist + compact upfront Tree Map so any smaller hardware adapts on the fly via Configuration Files.
