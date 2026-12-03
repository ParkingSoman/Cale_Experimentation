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
- **Goal:** Build a **100% objective, dataset-independent map** of the frozen network's true circuit directly from the weights — zero external datasets, zero probe-design bias, zero random seeds, zero noise-filter crutches. **The tree is the tree**, regardless of what domain you later run on it.
- **What It Must Capture (Both Mirrors of the Tree):**
  1. **Looking UP:** Which upstream parents open each neuron, the true multi-branch curved road surface on the shared highway, and exact continuous same-rung twin/rival relationships.
  2. **Looking DOWN:** Which downstream children actually have their doors **OPEN vs. SHUT** when a neuron fires (one unified law for normal next-rung children AND the final rung of dictionary word-neurons), plus how strongly each direction moves the final answer.
- **Zero-Circularity Two-Track Certification Bar (Pure-Weight Tree Mapping):**
  - *Why neither "Half-A vs. Half-B" nor "1.00 alignment to real text" is enough:* Repeatability (`0.999+` split-half) only proves low noise, not truth (a 24-word rollout map hits `0.99984` while staying `9.4` points below real traffic on `75%` deleted), and real datasets do not even agree at `1.00` with each other while global averages hide huge local branch errors (`0.982` pair agreement can still fail cut repair!).
  - **Track B1 — Direct Pure-Math Proofs (Zero Data, Zero Training, Zero Custom Read/Write):**
    1. **Exact Symmetry Invariance (`0.000` change):** Applying function-preserving transforms (multiplying a neuron's incoming Message wires by `c` and dividing its outgoing wires by `c`, shuffling neuron order, rotating the highway) leaves the network's answers bit-for-bit identical — any true circuit law MUST return the exact same scale-invariant Tree Map (`0.000` diff), cleanly separating true circuit math from optimizer-equilibrium fossils.
    2. **Known-Truth Miniature Circuits (`100.00%` exact recovery):** On small, exactly solvable circuits mirroring real pathologies (giant permanent offset lane, 16-branch nonlinear tree, skip+relay cancellation, attention+MLP), the pure-weight formula must recover the analytical ground-truth Tree Map and optimal repair to `< 0.1%` error (`>= 99.9%` recovery).
    3. **Frozen-Machine Gate Closure (`0.000` residual, every neuron awake):** Plugging the map's predicted branch shapes directly into the real frozen switches of the target and next rung must reproduce its own predictions across **every single neuron** (worst neuron audited!), with `0.00%` change when doubling internal math precision.
  - **Track B2 — Neutral Plain-Training Audit (Zero Custom Read/Write Assumptions):**
    - Feed the Pure-Weight Tree Map into **plain standard unconstrained training** (NOT our custom Read/Write calculator!) and compare directly against plain standard training on real diverse traffic across all 5 disjoint suites (`Prose`, `Code`, `Math`, `Foreign`, `Weird Stress`), word-for-word outputs, weight edits, and live signals.
  - *(Legacy Probing Repeatability Hygiene — Only When Sampling/Rollouts Are Used as Diagnostic Baselines:* Two independent deterministic sweeps agree at `0.999+` with `0` strong sign flips and every neuron woken up — necessary repeatability hygiene, NEVER sufficient proof of truth by itself.)*
- **What Does NOT Count:** Claiming a map is "100% certified" solely from Half-A vs. Half-B repeatability or global cosine against one real-text average, hiding worst-neuron failures behind averages, or passing an optimizer-footprint shortcut as a symmetry-invariant circuit law.

---

## 2. Neutral Base Calculator (Read/Write Laws — Certified Strictly on Real Traffic First!)
- **Goal:** Take **ONLY** an objective Tree Map + a cut list (which neurons to keep vs. delete) and compute the **exact optimal neutral shrunk rung** — zero external data, zero free-weight memorization, exporting normal static weights.
- **Zero-Circularity Pass/Fail Bar (Track A1 — Certified Strictly on REAL Live Traffic, Never a Fake Map!):**
  - **Universal Real-Traffic Exactness:** Given the **exact same REAL live network traffic** (`Real Diverse`, `Real Prose`, `Real Code`, `Real Math` — zero approximated Tree Maps, zero Config File!), our Read/Write Calculator must **match or beat fully converged single-rung training** (verified across `400 → 1,600` steps until plateau) across **all 5 cuts** (`2.1%` to `75%`) on exact 248,320-word recovery, word-for-word output match, direct weight alignment, and cleaner live signals (`<=` training's neuron takeovers).
  - **Deterministic Zero-Noise Compatibility:** Uses a clean deterministic conditioning rule that works identically on both real traffic streams AND zero-noise deterministic pure-weight maps (no Half-A vs. Half-B dependency!).
  - **Interface Round-Trip Check (`0.0%` Handoff Loss — Track C):** Compressing real traffic into the exact compact handoff format produced by a pure-weight Tree Map must yield the exact same Read/Write repair (`0.0%` loss), proving zero information is silently dropped between the Tree Map and the Calculator.
  - **Clean, direct Tree-Map math:** Uses open-downstream-child slack directly (never brute-forcing hundreds of thousands of shut word-neurons) and never relies on statistical noise-filter crutches.
- **What Does NOT Count:** Tuning Read/Write hacks on an imperfect proxy map, stopping a solver halfway, excusing wobbly incoming doors because "most of the gain is in outgoing wires", or relying on noise-filter crutches.

---

## 3. Configuration File (Developer & Dataset Control — Certified on Real 4-Domain Blend First!)
- **Goal:** Give the developer (or a target dataset) **pure, instant, optimal control** over the coarsened capabilities — **ONLY** tilting the **deleted neurons**, never re-weighting surviving neurons and never training free weights.
- **Zero-Circularity Pass/Fail Bar (Track A2 — Certified on Known-Containing Real 4-Domain Blend):**
  - **Deleted neurons ONLY:** Holds strictly (a) which neurons to keep vs. delete, and (b) the **relative frequency / priority of those deleted neurons**.
  - **ONE file per dataset across ALL cuts:** Using our locked Track-A1 Read/Write Calculator on the real 4-domain blend (which already contains Prose, Code, Math, and Foreign equally — zero pure-weight map error!), **ONE** deleted-neuron priority table per target domain (`Prose`, `Code`, `Math`) must reproduce `100%` of converged single-domain training across light, medium, and heavy cuts (`2%`, `37.5%`, `75%` deleted) — naturally capturing legitimate shared-branch spillovers (e.g., Math tilting helping overlapping Code!) while matching non-overlapping trade-offs.
  - **True tie-breaking at exact `1.0×` truth:** Raising a deleted neuron's priority helps it win trade-offs against other deleted neurons **without** distorting its output amplitude (never shouting `1.5×` too loud!). Setting weight `0.0` turns its repair completely off; setting all weights to `1.0` reproduces the exact neutral build bit-for-bit.
  - **Direct & fast:** Changing a Configuration File applies directly — no slow training loop.
- **What Does NOT Count:** Sneaking free wire edits into the Configuration File, tilting surviving neurons, tuning a separate hack per cut, or distorting amplitudes.

---

## 4. Milestone-1 Single-Rung "Done" Bar (Track C: 100% End-to-End Lock)
- **Goal:** After **Track A** (Read/Write + Config on real traffic) and **Track B** (Pure-Weight Tree Map via pure math + plain training) each pass independently, snap them together on **one single Tree Rung** to prove that **Pure-Weight Tree Map + Calculator + Strict Deleted-Neuron Configuration File** is a **literal 100% match** to converged single-rung training across light, medium, and heavy cuts — eliminating single-rung error completely so errors cannot compound recursively across rungs in Milestone 2.
- **Strict Pass/Fail Bar:**
  - **100% match across cuts & domains from ONE Configuration File per dataset:** Given one training dataset (Prose, Code, Math, or Mixed 4-Domain), ONE frozen Pure-Weight Tree Map + ONE deleted-neuron Configuration File reproduces converged single-rung training across `2%` through `75%` deleted on identical cut-rung wires *(allowing only genuine transient training noise where training steps off-course and snaps back)*.
  - **Direct output, weight & signal parity:** Verified **directly against the trained checkpoint** (word-for-word output agreement, wire-change alignment, live signals & takeovers — never average scores alone!).
  - **Full clean verification:** Passed on all 5 cuts × all 5 disjoint test suites with `0.0` identity error, `0.0` deleted-neuron leakage, `0.0` determinism, automated verifier passing, and **fresh independent adversarial review** cleared.
- **What Does NOT Count:** Calling Milestone 1 closed at `92%` or `95%`, skipping the direct `Calc+Config vs. Trained` comparison, grading all 3 components together without Track A / Track B isolation, or moving to Milestone 2 while an unexplained single-rung gap remains.

---

## 5. Multi-Rung & Product Handoff Contract (Milestones 2–4)
- **Milestone 2 (Many Rungs):** Apply the **exact same** objective Tree Map (including open-downstream-child slack on middle rungs!) across many rungs with zero recursive blow-up.
- **Milestone 3–4 (Kimi K3.1 Pro 2.8T → 30B + Cale Engine):** Export 100% standard static weights (compatible with standard engines *and* our own Cale elastic runtime, which dynamically reshapes one 30B model + tiny Tree Map + Configuration File on the fly for any smaller device).
