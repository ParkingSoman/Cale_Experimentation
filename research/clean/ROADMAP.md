# Master End-Goal Roadmap: From Single-Layer Proof to Kimi K3.1 Pro (2.8T → 30B) & Elastic Cale

> **Purpose:** The single canonical plain-English roadmap for our end-to-end moonshot — from finishing Milestone 1 all the way to putting a calculated **30B generalist version of Kimi K3.1 Pro (2.8 trillion parameters)** directly onto a normal laptop and adapting it cleanly to any smaller device with our own **Cale inference engine**.
> **Companion Living Docs:** [NEURON-TREE-THEORY.md](NEURON-TREE-THEORY.md) | [MILESTONE-1-REPORT.md](MILESTONE-1-REPORT.md) | [DEFINITIONS.md](DEFINITIONS.md)

---

## 1. Our Guiding Light (Plain English)

1. **Take the Single Strongest Open-Source Frontier Model — Regardless of Size — and Put It on a Laptop:** Take **Kimi K3.1 Pro** (`2.8 trillion` total parameters, sparse Mixture of Experts) and scale the **entire model proportionally** down to **30 billion total parameters** (with active parameters per token scaling down naturally alongside it, keeping sparse speed alive!). Aim to build the **best ~30B coding model ever** (head-to-head against **Qwen 27B**, the current gold standard at that size) while proving it remains a strong true generalist across non-coding tasks.
2. **One 30B Generalist + Our Own Cale Inference Engine = Every Smaller Device Covered:** Pair that 30B generalist with a small upfront helper map and our own **Cale inference engine** so any device below 30B (16 GB laptop, 8 GB laptop, phone/edge) adapts cleanly on the fly using explicit **Configuration Files** (which neurons and experts to keep vs. delete, plus per-branch priority weights) — zero separate gigabyte model downloads, zero per-size retraining.
3. **Frontier Bonus Track (Explicitly Un-Derisked):** Capability-based degradation (turning specific skills up or down cleanly) by finding a scalable way to interpret and tag branches from our deterministic wiring graph — *without* running brute-force AI agents on millions of individual neurons.

---

## 2. The 4-Milestone Ladder (+ Frontier Bonus Track)

```mermaid
flowchart TD
    M1["Milestone 1: Single-Layer Proof (ResNet-18)<br/>STATUS: Ready for External Adversarial Review"]
    M2["Milestone 2: Multi-Layer + Small Qwen Testing Ground<br/>(Multi-Layer Vision + Qwen ~2-3B + Fast MoE Mechanics Sanity Check)"]
    M3["Milestone 3: Kimi K3.1 Pro (2.8T -> 30B Generalist)<br/>(Wiring/Streaming Speed Sprint + Proportional 2.8T -> 30B vs Qwen 27B)"]
    M4["Milestone 4: Cale Elastic Inference Engine<br/>(One 30B Generalist + Config Files -> Any Smaller Hardware Instantly)"]
    FB["Frontier Bonus Track (Parallel / Un-Derisked)<br/>Scalable Capability Tagging Without Per-Neuron Agents"]

    M1 --> M2 --> M3 --> M4
    M3 -. "Plugs into Config Files" .-> FB
```

### Milestone 1 — Single-Layer Zero-Data Proof (`Qwen3.5-2B` Layer 22 + Vision M1A ResNet-18)
- **Status:** **Ready for external adversarial review** (both primary pure-weight hybrid LLM proof `Qwen3.5-2B` Layer 22 and companion Vision M1A ResNet-18 Stage 4 complete; not formally signed off until external adversarial audit triage completes on [MILESTONE-1-REPORT.md](MILESTONE-1-REPORT.md)).
- **Done Bar:** Pass external adversarial review with zero unfixed bugs, data leakage, or mislabeled wire scopes.

### Milestone 2 — Multi-Rung Recursion, Ultra-Efficient 100% Tree Mapping & Small Qwen Compression
- **Testing Ground:** Multi-rung `Qwen3.5-2B` (already validated on Rung 22 in Milestone 1, using the same 3:1 hybrid Gated DeltaNet + Full Attention family as Kimi K3.1 Pro) **+** multi-layer ResNet-18 / CLIP ViT **+** a quick 1-day MoE switchboard unit test to verify router/expert math before touching 2.8T.
- **Locked Standard Going Forward (100% Microchip Pool-Washing Bar):** Every mapped rung must meet our proven Milestone-1 microchip bar — **`100%` of neurons awake and `>= 0.990` agreement across independent halves, `0` sign flips (even faint ones), `0` pairs off by `>= 0.05`, `0.999+` global sibling and next-rung child-gating agreement, and `0.0` determinism**.
- **Open Physics & Efficiency Solved Here:**
  1. **All-Rungs-At-Once Ultra-Low-Compute Pool-Washing:** Turn our proven single-rung pool-washing method into a **simultaneous multi-rung engine** — one single broad sweep wakes and records *every* rung at once (instead of repeating the full model per rung), then focused pool washes target only the rare uncertified tail across all rungs together, slashing compute by an order of magnitude before scaling to trillions of parameters.
  2. **Symmetric Multi-Hop Downstream Cones & Multi-Rung Compounding:** Extend 1-hop listening symmetrically to `O(1)` local downstream cones for middle rungs, handle attention heads + highway width + hybrid DeltaNet/Full Attention, protect early shared trunks, and propagate shrunk outputs rung-by-rung with zero blow-up.
- **Done Bar:** Multi-rung calculated shrinkage on small Qwen (e.g., `2B → 0.8B` or `3B → 1.5B`) verified head-to-head against native same-size Qwen checkpoints and unconstrained fine-tuning across coding, general reasoning, and foreign-domain stress tests.

### Milestone 3 — Directly to Kimi K3.1 Pro (2.8T Total → 30B Total, Proportional Active)
- **First Step — Pre-Launch Multi-Trillion Low-Compute Tree Mapping & Streaming Sprint:**
  - Hit the **exact same 100% Microchip Pool-Washing Bar** on a **multi-trillion-parameter model using barely any GPUs** by combining: (1) **one-pass all-rungs simultaneous recording**, (2) **two-level sparse MoE pool-washing** (map the **896 experts** first, then pool-wash neurons *inside* matching/merged expert groups — cutting compute by `10,000×–100,000×`!), (3) **smarter targeted trigger search** to empty rare tails in far fewer tokens, (4) **native 4-bit/8-bit math**, and (5) **1-to-2-rung sequential disk streaming**.
  - Validate the entire streaming + MoE coarsening harness on **1 single extracted layer of Kimi K3.1 Pro** first before pulling and sweeping all 93 layers.
- **Full-Model Proportional Coarsening:**
  - Scale the **entire 2.8T model** proportionally down to **30B total parameters** (coarsening routed experts, surviving expert neurons, shared trunk, attention heads/width, and redundant depth together, with active parameters scaling down naturally rather than forcing a slow dense 30B wall).
  - **Two Honest Yardsticks (Always Reported Separately):**
    1. **Pure Stage-1 Calculated 30B (Zero Training):** Pure structural score straight out of our calculator.
    2. **Calculated 30B + Light Stage-2 Fitting (Product Bar):** Measure whether a lightweight, cheap fitting pass on the already-shrunk 30B checkpoint pushes it cleanly past **Qwen 27B** (`Qwen3.8-27B`) on coding while keeping strong generalist + foreign non-coding reliability.
- **Done Bar:** A runnable **30B total** laptop-ready checkpoint derived from Kimi K3.1 Pro, benchmarked apples-to-apples against **Qwen 27B** on coding (SWE-bench / LiveCodeBench / multi-file repo tasks) AND generalist + non-coding foreign suites.

### Milestone 4 — Cale Elastic Inference Engine (30B → Any Hardware Below It + Reasoning Core Mode)
- **Goal:** Build our own local inference engine (`Cale`) tailored to run the 30B generalist smoothly on a laptop AND adapt it downward cleanly on the fly for any smaller hardware below 30B (16 GB laptops, 8 GB laptops, phones/edge).
- **How It Works:**
  - Ships **one 30B generalist weight set** plus a **compact upfront helper map**.
  - Reads an explicit **Configuration File** specifying which neurons/experts to keep vs. delete (plus per-branch priority weights) — auto-selected for the device's memory/speed budget or customized by developers.
  - **Two Flagship Presets From the Exact Same Pure-Weight Tree:**
    1. **`generalist` Config (`30B` target):** Broad offline world knowledge + frontier coding.
    2. **`reasoning_core` Config (Parallel Track — Verified Pilot on `Qwen3.5-2B`, Targeting `~1B–3B` Core on Kimi `2.8T`):** Strips encyclopedic Filing-Cabinet Leaves (narrow single-word exit switches and trivia experts) while keeping the Steel-Frame thinking skeleton + cross-word reading bridges at `100%`, pairing invisibly with automatic local/web lookup whenever stripped-leaf uncertainty spikes (delivering big-model practical intelligence on small laptops without hallucinating forgotten trivia).
  - Zero extra multi-gigabyte model files and zero per-size retraining.

### Frontier Bonus Track — Scalable Capability Interpretation & Skill-Based Degradation
> [!WARNING]
> **Explicitly Un-Derisked Frontier Research (Not on the Critical Path to Milestones 1–4):**
> Turning a deterministic wiring graph into reliable, human-meaningful skill dials *without* brute-forcing an AI agent onto millions of individual neurons is an unsolved frontier problem. We keep it clearly separated as a bonus track so it never blocks shipping the 30B Kimi model or the Cale engine.

- **Three Non-Brute-Force Research Directions:**
  1. **Top-Down Tree & Expert Inheritance:** Only label the **coarse top trunk branches and MoE expert clusters** (hundreds to a few thousand units instead of millions of leaves), and let child neurons inherit capability tags automatically downward through our deterministic wiring tree.
  2. **Fast Contrastive Skill Fingerprinting (Zero Agents):** Skip writing English essays about every neuron; instead run a small, diverse suite of short contrasting skill probes (coding languages vs. creative writing vs. foreign languages vs. obscure trivia) once through the frozen router and coarse branches to map each branch's skill contribution in seconds.
  3. **Self-Decoding Wiring Clusters via the Model's Own Vocabulary:** Group tightly coupled twin neurons using our exact tangent-resistance graph into a few thousand modules, then steer each module once to read which output words jump — letting the model's own vocabulary label its own modules automatically.

---

## 3. Core Theory Notes: Mixture of Experts as a Branch-Switchboard Overlay

Mixture of Experts does not fight our Neuron-Tree Theory — it exposes the hidden tree structure natively:

- **The Router Is a Built-In Macro Super-Parent Switchboard:** In a dense layer, upstream branch gates are implicit. In a Mixture-of-Experts layer, the **Router** sits directly on top of the neurons as an explicit **branch switchboard** — activating `16` of `896` expert sub-trees per token and multiplying every neuron inside each selected expert by its gate score.
- **Shared Experts = The Always-On Universal Trunk:** Kimi K3.1 Pro's **2 Shared Experts** fire on every token — they are the native always-on trunk sitting right next to the 896 specialist branches.
- **Shared Hallway = Ready-Made Wiring Corridor:** Kimi K3.1 Pro funnels all 896 experts through a narrower shared hallway (`3,584` lanes instead of `7,168`), giving every expert one clean common corridor where twin/rival wiring applies directly.
- **Two Nested Levels of One Smooth Tree Law:**
  1. **Macro-Tree (Expert Coarsening):** Map the 896 experts along our exact continuous twin-vs.-rival resistance axis — folding **twin experts** into coarser surviving experts or into the shared trunk, broadcasting shared messages for **rival experts** through the trunk while surviving specialists subtract/refine, and dialing rare specialist leaves smoothly via priority weights.
  2. **Micro-Tree (Neuron Coarsening):** Inside every surviving expert, shared expert, and attention block, apply our exact Milestone 1–2 neuron-tree wiring + co-adapted reading/writing calculator.
- **Attention Residuals Map Directly to Core Tenet #2:** Kimi K3.1 Pro's cross-depth **Attention Residuals** (explicitly choosing which earlier layers to listen to) are literally an explicit architectural version of our **Global Computation Graph / Skip Listeners** law.

---

## 4. Honest Risk Register (Untested Frontiers Named Plainly)

| Risk / Untested Area | Why It Matters | Concrete De-Risking Plan |
|---|---|---|
| **Non-Routed Skeleton Size (~23B–31B at Full Width)** | Deleting only routed experts leaves almost no room inside 30B | Scale the **entire model** proportionally (experts + surviving neuron width + attention heads/width + redundant depth together) |
| **Big Jump From ~2–3B Testing Ground → 2.8T MoE** | Router or LatentMoE edge cases could surface at 2.8T scale | Run a 1-day MoE switchboard unit test on a small MoE AND validate on **1 single extracted Kimi layer** before sweeping all 93 layers |
| **Extreme `93×` Total Compression (`2.8T → 30B`)** | Exact 1:93 active scaling (`~1.1B` active) could under-allocate active compute on hard multi-step coding | Let sensitivity math pick the optimal sparse active-vs.-total balance inside 30B, and grade pure Stage-1 separately from light Stage-2 fitting |
| **2.8T Weight Storage & Memory (`~1.5 TB` at 4-bit)** | Cannot load all 93 layers into GPU memory on modest hardware | Stream **1–2 layers at a time** (~15–30 GB in VRAM) off fast NVMe/cluster storage, passing probe states forward layer-by-layer |
| **Transformer Zero-Data Probing & 93-Layer Error Compounding** | Small per-layer errors can stack across 93 layers | Solve zero-data Transformer probing in Milestone 2; propagate each layer's *actual shrunk output* forward + use 1-hop downstream listening |
| **Non-Agentic Capability Interpretation** | Frontier unsolved problem | Quarantined cleanly in the **Frontier Bonus Track** so Milestones 1–4 ship regardless |

---

## 5. Under the Hood (Verified Reference Architecture Specs)

- **Target Giant — Kimi K3.1 Pro (Moonshot AI, open-weight):**
  - **Total / Active Parameters:** `~2.8T` total / `~104B` active per token (`~3.7%` active ratio).
  - **Depth & Highway Width:** `93` layers (including 1 dense layer), `7,168` attention hidden dimension, `96` attention heads, native `1,048,576`-token (1M) context window.
  - **Stable LatentMoE:** `896` routed experts (`16` active per token) + `2` shared experts; `3,584` latent MoE bottleneck dimension; `3,072` per-expert hidden dimension.
  - **Hybrid Attention & Cross-Depth Routing:** `69` Kimi Delta Attention (`KDA`, linear attention with short convolutions and delta updates) + `24` Gated DeepSeek Sparse Attention (`Gated DSA`) layers, plus Attention Residuals (`AttnRes`) across layers.
  - **Native Quantization:** Trained & distributed in native `MXFP4` weights / `MXFP8` activations (`~1.4–1.6 TB` checkpoint footprint on disk).
- **Primary Coding Yardstick (~30B Size Class):** **Qwen 27B** (`Qwen3.8-27B` / `Qwen3.5-27B` dense open-weight models — current local coding gold standard, ~18–24 GB at 4–8 bit quantization).
- **Milestone-2 Small Testing Ground Candidates:** `Qwen3.5-2B` (3:1 hybrid Gated DeltaNet + Full Gated Attention, closest architectural miniature to Kimi K3.1 Pro's hybrid stack) and/or `Qwen2.5-3B` (standard dense Transformer reference), plus a tiny open-weight MoE (or 1 extracted Kimi layer) for fast MoE switchboard unit tests.
- **Note on Historical Hackathon Tracking:** `docs/HACKATHON-ROADMAP-2026-11.md` remains intact as the historical Dec 20 hackathon log (Milestone 1 + early Milestone 2); this file (`research/clean/ROADMAP.md`) is the canonical master roadmap going forward.
