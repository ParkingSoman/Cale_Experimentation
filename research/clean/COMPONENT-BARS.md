# Component Goals & Strict Non-Negotiable Bars (`COMPONENT-BARS.md`)

> **Purpose:** The single source of truth for **what "Done" means for every component of our system**. Every research session must check its work against these exact bars — **never** quietly lower a bar to "95% is good enough" or confuse real progress with finishing a component.
> **Companion Docs:** [DEFINITIONS.md](DEFINITIONS.md) | [NEURON-TREE-THEORY.md](NEURON-TREE-THEORY.md) | [ROADMAP.md](ROADMAP.md)

---

## Core Mindset Rule (For Every Session)
- **Progress ≠ Done:** Celebrate real clues and speedups cleanly, **without** relaxing the finish line.
- **No Moving Goalposts:** If a component is at `95%` and the bar is `100%`, report it plainly as **NOT DONE — `5%` gap left** and diagnose the exact cause.
- **Fast Probes Before Long Runs:** Test ideas first in **1–3 minute fast cycles** (e.g., `10–50` steps of training, quick falsification checks) before launching hour-long GPU sweeps.

---

## 1. Tree Mapping (The Objective Circuit Map)
- **Goal:** Build a **100% objective, dataset-independent map** of the frozen network's true circuit — zero external datasets, zero probe-design bias, zero random seeds, zero noise-filter crutches. **The tree is the tree**, regardless of what domain you later run on it.
- **What It Must Capture (Both Mirrors of the Tree):**
  1. **Looking UP:** Which upstream parents open each neuron, and exact continuous same-rung twin/rival relationships.
  2. **Looking DOWN:** Which downstream children actually have their doors **OPEN vs. SHUT** when a neuron fires (one unified law for normal next-rung children AND the final rung of dictionary word-neurons).
- **Strict Pass/Fail Bar:**
  - Two independent deterministic sweeps agree at **`0.999+`** across every pair, with **`0` strong sign flips**, and **every single neuron woken up**.
  - **No sleeping circuits:** Does not silently leave whole pipelines asleep (like long-context math/code) just because a test sequence was too short or blurry.
  - **Zero overfitting to any test domain:** Mapping depends strictly on the frozen network's own weights and reachable states — never tuned to match one benchmark.
- **What Does NOT Count:** A blurred average over short snippets that secretly bakes the probe's own mixture into the map, or declaring the map "certified" while deep circuits never woke up.

---

## 2. Neutral Base Calculator (Zero-Data Repair)
- **Goal:** Take **ONLY** the objective Tree Map + a cut list (which neurons to keep vs. delete) and compute the **exact optimal neutral shrunk rung** — zero external data, zero free-weight memorization, exporting normal static weights.
- **Strict Pass/Fail Bar:**
  - **Unique & locked down:** Two independent halves of the Tree Map produce the **same outgoing wires AND the same incoming doors** (no wobbling incoming doors; `0.00%` creep when doubling map size).
  - **No universal structure left behind:** Training on one narrow domain (e.g., English Prose only) must **not** lift unseen domains (`0.0` unseen climb) — proving our neutral calculation already captured 100% of universal structure.
  - **Clean, direct Tree-Map math:** Uses open-downstream-child slack directly (tracking only open children, never brute-forcing hundreds of thousands of shut word-neurons) and never overfits millions of wires to a tiny token subset.
- **What Does NOT Count:** Stopping a solver halfway, excusing wobbly incoming doors because "most of the gain is in outgoing wires", or relying on statistical noise-filter crutches.

---

## 3. Configuration File (Developer & Dataset Control)
- **Goal:** Give the developer (or a target dataset) **pure, instant, optimal control** over the coarsened capabilities — **ONLY** tilting the **deleted neurons**, never re-weighting surviving neurons and never training free weights.
- **Strict Pass/Fail Bar:**
  - **Deleted neurons ONLY:** Holds strictly (a) which neurons to keep vs. delete, and (b) the **relative frequency / priority of those deleted neurons**.
  - **ONE file per dataset across ALL cuts:** A single dataset frequency table works across light, medium, and heavy cuts (`2%`, `37.5%`, `75%` deleted) — for any cut, the Calculator reads ONLY the entries for whichever neurons were deleted.
  - **True tie-breaking at exact `1.0×` truth:** Raising a deleted neuron's priority helps it win trade-offs against other deleted neurons **without** distorting its output amplitude (never shouting `1.5×` too loud!). Setting weight `0.0` turns its repair completely off; setting all weights to `1.0` reproduces the exact neutral build bit-for-bit.
  - **Direct & fast:** Changing a Configuration File applies directly — no slow training loop.
- **What Does NOT Count:** Sneaking free wire edits into the Configuration File, tilting surviving neurons, tuning a separate hack per cut, or distorting amplitudes.

---

## 4. Milestone-1 Single-Rung "Done" Bar (100% Match to Training)
- **Goal:** On **one single Tree Rung**, prove that **Objective Tree Map + Calculator + Strict Deleted-Neuron Configuration File** is a **literal 100% match** to what single-rung training achieves on a dataset across light, medium, and heavy cuts — eliminating single-rung error completely so errors cannot compound recursively across rungs in Milestone 2.
- **Strict Pass/Fail Bar:**
  - **100% match across cuts from ONE Configuration File:** Given one training dataset (e.g., English Prose, or Mixed 4-Domain), ONE deleted-neuron Configuration File reproduces training's performance across `2%` through `75%` deleted on identical cut-rung wires *(allowing only genuine transient training noise where training steps off-course and snaps back)*.
  - **Direct output & wire parity:** Verified **directly against the trained checkpoint** (word-for-word output agreement and wire-change alignment, not just matching average scores!).
  - **Full clean verification:** Passed on all 5 cuts × all 5 disjoint test suites with `0.0` identity error, `0.0` deleted-neuron leakage, `0.0` determinism, automated verifier passing, and **fresh independent adversarial review** cleared.
- **What Does NOT Count:** Calling Milestone 1 closed at `92%` or `95%`, skipping the direct `Calc+Config vs. Trained` comparison, or moving to Milestone 2 while an unexplained single-rung gap remains.

---

## 5. Multi-Rung & Product Handoff Contract (Milestones 2–4)
- **Milestone 2 (Many Rungs):** Apply the **exact same** objective Tree Map (including open-downstream-child slack on middle rungs!) across many rungs with zero recursive blow-up.
- **Milestone 3–4 (Kimi K3.1 Pro 2.8T → 30B + Cale Engine):** Export 100% standard static weights (compatible with standard engines *and* our own Cale elastic runtime, which dynamically reshapes one 30B model + tiny Tree Map + Configuration File on the fly for any smaller device).
