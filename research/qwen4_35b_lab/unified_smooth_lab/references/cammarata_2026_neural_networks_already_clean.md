# Primary Literature Reference — Nick Cammarata & Goodfire (October 2026)

1. **Essay:** Nick Cammarata, *"Neural Networks Are Already Clean"* (Goodfire, Oct 15, 2026).
2. **Companion Technical Paper:** Curt Tigges, Matthew Kowal, Thomas McGrath, Owen Lewis, & Nick Cammarata, *"Neurons as an Interpretable Basis"* (Goodfire, Oct 2026) — empirically evaluated on **`Qwen3.6-35B-A3B`** (~5M MoE SwiGLU neurons) and **`Qwen3-32B`**.

---

## Core Empirical Findings & Framework

### 1. Native Neurons Are Already Clean (Challenging Superposition Dogma)
- Challenges the consensus that individual MLP hidden units are hopelessly entangled by arbitrary "superposition" and require external dictionary models (such as Sparse Autoencoders) to untangle before scientific study.
- Re-examines canonical early examples of apparent polysemanticity (e.g., the InceptionV1 "cat-and-car" neuron) and attributes the apparent chaos to early architectural quirks (e.g., missing LayerNorm/residual structure), buggy visualization tools, and noun-biased labeling. For example, the cat/car unit is a clean geometric **V-shape detector** (positive pole) vs **O-shape / roundness** (negative pole).
- Across modern frontier architectures (`Qwen3-32B`, `Qwen3.6-35B-A3B`), roughly **~90% of neuron poles** have a single primary, coherent computational job (or a single dominant mode accounting for the vast majority of causal significance).

### 2. SwiGLU Multiplicative Conjunctions & Signed Poles (`+` vs `−`)
- Modern **SwiGLU** units (`SiLU(W_gate x) * (W_up x)`) act as multiplicative **AND-like** logical conjunctions whose signed output writes along opposing directions into the residual stream.
- The primary atomic unit of analysis is the **signed neuron pole** (positive activation pole vs negative activation pole), NOT unsigned scalar magnitude alone: opposing poles of a single SwiGLU neuron frequently perform distinct, clean directional distinctions (acting more like "verbs" or feature-distinction operators than isolated noun detectors).

### 3. Recursive Generalization
- When a single neuron activates across seemingly distinct surface patterns, Goodfire finds this typically arises from **recursive generalization** — coherent conceptual branching over training (e.g., a sub-token `"iy"` branching locally to `"diy"` and then to `"do it yourself"`), rather than arbitrary superposition packing unrelated concepts together.

### 4. Extreme Native Functional Sparsity (`Qwen3.6-35B-A3B` MoE)
- On **`Qwen3.6-35B-A3B`** (~5M MoE SwiGLU neurons), native MoE neuron activations are already strongly functionally sparse:
  - Ablating (zeroing out) the weakest **92.2%** of MoE neuron activations on every forward pass (via expert top-k / layer top-k / percentile sparsification) causes only minimal degradation (`1.2–2.2` points on standard log-likelihood benchmarks).
  - Most causal computation concentrates in a tight subset of strong firings, while central percentile / weak-activation bands carry little causal weight.

### 5. Native Activation Flow & Attribution (`RelP` / Flow-Normalized Circuit Graphs)
- Rather than projecting into external surrogate bases, Goodfire studies the direct **flow of activations** through the model's native components (residual stream, attention, and native MLP neuron poles) using flow-normalized circuit graphs and gradient/flow attribution (**RelP**) plus automated hypothesis-testing research agents.
- Agents inspecting native signed neuron poles achieved ~95% accuracy predicting whether a neuron fires on a passage and accurately simulated high-activation token behavior and targeted causal interventions.
