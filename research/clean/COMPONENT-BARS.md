# Component Goals & Strict Non-Negotiable Bars (`COMPONENT-BARS.md`)

> **Purpose:** The single source of truth for **what "Done" means for every component of our system**. Every research session must check its work against these exact bars — **never** quietly lower a bar to "95% is good enough" or confuse real progress with finishing a component.
> **Companion Docs:** [DEFINITIONS.md](DEFINITIONS.md) | [NEURON-TREE-THEORY.md](NEURON-TREE-THEORY.md) | [ROADMAP.md](ROADMAP.md)

---

## Core Mindset Rule (For Every Session)
- **Progress ≠ Done:** Celebrate real clues and speedups cleanly, **without** relaxing the finish line.
- **No Moving Goalposts:** If a component is at `95%` and the bar is `100%`, report it plainly as **NOT DONE — `5%` gap left** and diagnose the exact cause.
- **Fast Probes Before Long Runs:** Test ideas first in **1–3 minute fast cycles** (e.g., `10–50` steps of training, quick falsification checks) before launching hour-long GPU sweeps.

---

## 1. Tree Mapping (The 100% Pure-Weight, Zero-Probing Neuron-Gating Tree)
- **Goal:** Build a **100% objective, zero-probing, dataset-independent map** of the frozen network's true Neuron-Gating Tree **derived PURELY from the weights of the network** — zero external datasets, zero synthetic text rollouts, zero random/QMC noise clouds, zero arbitrary constants (no `K=32` canyons, no `top-k` cutoffs), and zero noise-filter crutches. **The tree is the tree**, across every single Tree Rung (`0..23` on `Qwen3.5-2B`, all `147,456` neurons).
- **What It Must Capture (One Unified Gating-Tree / Origami-Mesh Object):**
  1. **Looking UP (Parents → Children & Vetoes):** Which upstream neuron switches (both direct highway parents and cross-position attention/DeltaNet bridged parents) **open** each child switch vs. **veto (hold shut)** it, keeping mutually-exclusive incoming routes distinct instead of collapsing them into a single smooth average cloud.
  2. **Same Rung (Continuous Twins vs. Rivals):** Which same-rung switches are opened together by shared upstream parents (**Twins**) vs. fed by a shared grandparent and split onto opposite sides by opposing parents (**Rivals**).
  3. **Looking DOWN (Open Downstream Child Switches — Zero Word-Picker Crutch):** Which next-rung child switches actually **open vs. stay shut** on each branch (one universal law across all rungs; at the final rung, the vocabulary matrix is simply the last layer of one-way exit switches, never an iterative token-fitting loop).
- **Real-Model Non-Circular Certification Bar (Zero Synthetic Toy Circuits!):**
  - **1. 100% Whole-Network Coverage & `0.0` Determinism:** All `147,456 / 147,456` neurons across all `24 / 24` rungs awake (`0` dead switches, explicitly auditing previously missed Foreign/JSON neurons) with bit-for-bit `0.0` run-to-run difference.
  - **2. Exact Real-Weight Symmetry Invariance (`0.000` change):** Applying function-preserving transforms directly to real `Qwen3.5-2B` weights (rescaling a neuron's incoming vs. outgoing wires, shuffling neuron order, rotating the highway) must return the exact same scale-invariant Tree Map (`0.000` diff), cleanly separating true circuit laws from optimizer fossils.
  - **3. 24-Rung Structural & Origami-Landscape Check:** Must naturally recover real `Qwen3.5-2B`'s 4-act structure across Rungs `0..23` (permanent spine alignment, middle-rung canyon squeeze, `8%–15%` sharp switch opening on Rungs `14..22`, sharp Rung-23 exit focus) while flattening as expected on random-mud and shuffled-rung controls.
  - **4. Real-Model Causal Knock-Out Audit ("Predictions That Can Lose"):** Using held-out real text across all 5 suites strictly as a **read-only thermometer at grading time** (never touched during tree building!), silencing predicted Top Parents inside the frozen model across early, middle, and late rungs (`Rungs 2, 8, 15, 22`) must strongly drop Child firing far more than matched random upstream knock-outs, while predicted Veto knock-outs push in the opposite direction and Twins vs. Rivals match real co-firing/split behavior.
- **What Does NOT Count:** Synthetic token rollouts ("zero-text rollouts", `32-Canyon Atlas`), random/QMC noise-cloud sampling, hand-crafted random-weight "toy circuits" (`Toy1..Toy4`), collapsing switches into one smooth covariance cloud, hiding worst-neuron failures behind averages, or passing an optimizer-footprint shortcut as a symmetry-invariant circuit law.

---

## 2. Neutral Base Calculator (Universal Structure — Zero Word-Picker Fitting Loops!)
- **Goal:** Take **ONLY** our Pure-Weight Neuron-Gating Tree + a keep/delete list (with neutral `1.0` priorities everywhere) and compute the **exact optimal Universal shrunk rung(s)** — zero external data, zero token probing, zero iterative word-picker (`ot_cache` / `L-BFGS`) fitting loops, exporting normal static weights.
- **Pass/Fail Bar:**
  - **Direct tree-based Read+Write:** Co-adapts surviving incoming switches and outgoing wires directly over the weight-derived tree facets using each branch's open downstream child switches (one universal law for every rung from Rung 0 to Rung 23 — zero `top-32` word cutoffs, zero arbitrary constants, `0.0` determinism).
  - **Direct weight, live-signal & output parity:** Audited directly against real converged training checkpoints on identical editable wires across all 5 cuts × 5 disjoint suites (`<=` training's neuron takeovers).
- **What Does NOT Count:** Caching `262,144` probed tokens' top-32 final words and running `L-BFGS` against vocabulary probabilities, relying on noise-filter crutches, or hiding live-signal blow-ups behind headline averages.

---

## 3. Configuration File (Optional "Controlled Overfitting" Dial — Deleted Branches Only!)
- **Goal:** Capture strictly the **non-universal part ("controlled overfitting")** that Universal Structure does *not* assume — letting a developer lean slightly toward a skill they care about (or proving that `Universal Weight Tree + Dataset's Non-Universal Bias = 100% of Training on That Dataset`), **ONLY** via optional priority scalars on **deleted** branches.
- **Pass/Fail Bar:**
  - **Deleted branches ONLY, zero trained selector:** Holds strictly (a) which neurons to keep vs. delete, and (b) one priority number per deleted branch (`1.0` = exact Universal Structure bit-for-bit; `0.0` = drop repair for that branch cleanly; `> 1.0` = prioritize that branch's pure-weight tree facets).
  - **ONE table per target across ALL cuts:** Never fit a per-cut classifier/selector or use arbitrary top-`N` slice cutoffs.
- **What Does NOT Count:** Training a per-cut trail selector over probed passages, arbitrary slice cutoffs (`top 2,048`), sneaking free wire edits into the Configuration File, or tilting surviving neurons.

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
