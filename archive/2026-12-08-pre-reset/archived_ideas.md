# Archived & Parked Ideas (`research/reasoning_geometry/`)

This file holds ideas we tested or parked so [GEMINI.md](file:///Users/shonusengupta/Cale_Experimentation/GEMINI.md) stays short and focused solely on our active lens. Nothing here is deleted — every parked idea records *why* it was parked and where its code/numbers live if we ever want to revisit it.

---

## 1. Cross-Layer Logical Tree Rungs (Parked)
- **What it was:** Ordering switches and attention heads along a calculated cross-layer "Tree Rung" depth instead of plain layer order (`0..23`).
- **Why parked:** In [sealed_exam_v3_p64_s0.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/out/sealed_exam_v3_p64_s0.json#L777-L780), calculated Tree Rungs (`0.7403`) performed essentially identically to plain layer order (`0.7462`), because the underlying input-space representation was still too blurry.
- **When to revisit:** Only after we lock a crisp, un-averaged, non-ballooned input-space lens (Free Variable #1) and see clean layer-by-layer shape contortion; if real cross-layer branches jump out naturally from the data, we can bring Tree Rungs back organically.
- **Reference code:** [tree_rung_walker.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/tree_rung_walker.py), [sculpture_engine.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/sculpture_engine.py).

## 2. Worst-Case Convex Outer Skins / Ellipsoid-Ribbons / Zonotopes (Disproved in 2,048D)
- **What it was:** Wrapping all `248,320` Layer-0 word vectors inside solid convex tiles (ellipsoids, boxes, ribbons, or zonotopes) and propagating exact worst-case bounds from Layer 0 through Layer 23 to mathematically guarantee `0` escaped infinite-context states.
- **Why archived:** Empirically disproved by the 24-layer Containment & 3-Tier Random Dart Audit in [single_skin_audit_p64_r32.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/out/single_skin_audit_p64_r32.json):
  - Even at **Layer 0** (before Attention ran), `64` convex tiles around a curved hollow shell (`0.68` mean norm) already stretched `0.81` thick sideways and `13.13` long to catch outliers — swallowing the hollow center (`0.0%` whole-room dart miss, `0.3%` oval-soup dart miss, `0.0%` cross-hole midpoint miss).
  - At **Layer 1**, worst-case switch math pretended one input could align with all `6,144` switches simultaneously — ballooning thickness to **`28,562`** vs. **`2.22`** real hidden state norm (**`12,874x`** inflation, peaking at **`90,416x`** at Layer 12, `0.0%` dart miss rate everywhere).
- **Reference code:** [single_skin.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/single_skin.py), [verify_single_skin.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/verify_single_skin.py), [crystal_shape.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/crystal_shape.py).

## 3. Averaged Center-Dot Surface Patches (`64`-Patch Averaging) (Disproved)
- **What it was:** Partitioning the `248,320` real words into `64` patches and averaging ~`3,880` words per patch into one "center dot" before pushing through the network.
- **Why archived:** Averaging ~`3,880` vectors on a curved shell shrank mean length from `0.612` down to `0.305` (destroying `75%` of real signal energy into the hollow center) and diluted sharp memorized spikes by `3,880x`, collapsing switch separation in [sealed_exam_v3_p64_s0.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/out/sealed_exam_v3_p64_s0.json#L646-L647) to a pure coin flip (`0.4988`).
- **Reference code:** [surface_sculpture.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/surface_sculpture.py).

## 4. Hand-Labeled Attention Head Role Recipes (Retired)
- **What it was:** Hand-combining weight features into guessed human head categories (*"mirror copy head"*, *"isolated exit head"*, *"long reach head"*, *"bookmark head"*).
- **Why archived:** Guessed recipes penalized crucial long-range full-attention heads in [sealed_exam_v3_p64_s0.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/out/sealed_exam_v3_p64_s0.json) — cutting `4` heads dropped Counterfactual Override `100% -> 75%` (worse than a random matched control at `95%`) while Trivia barely budged (`85% -> 80%`).
- **Reference code:** [bookmark_geometry.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/weight_calculus/bookmark_geometry.py), [sculpture_engine.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/sculpture_engine.py).

## 5. Gaussian Oval-Soup Highway Flow & Milestone-1 Coarsening (Retired Legacy)
- **Gaussian Oval-Soup:** Single global mean + covariance propagation (`research/reasoning_geometry/weight_calculus/highway_flow.py`) fills all inter-island holes with fake empty air.
- **Milestone-1 Coarsening / Neuron Merging (`research/clean/`):** Legacy coarsening/merging track — never apply to Reasoning Core extraction (surviving Reasoning weights stay `100%` bit-exact original).

## 6. Zero-Probe Infinite-Input-Space Theorizing (Resolved / Archived After Kimi Master Probe Atlas)
- **What it was:** Building exact zero-prompt input-space surrogates (`2,048` deterministic attention-lock chains in `path_first/`) to avoid running probes while solving Free Variable #1.
- **What it proved before archiving:** Confirmed on `Qwen3.5-2B` that deep multi-step reasoning reuses the same core switches as shallow reasoning (`0.818` Spearman overlap, only `1.15%` deep-only) and heads (`0.928` overlap), and that `attention_lock_sheet.py` produces coherent chains (`0.677` vs `0.478` gibberish).
- **Why archived:** Now that we own the permanent local `1,800`-prompt, `93`-layer `Kimi K3.1 Pro (2.78T)` Master Probe Atlas (`0.954 – 1.000` split-half reliability, strict `Half A / Half B / Sealed Holdout` separation), Free Variable #1 is resolved for discovering the one unified geometric principle of reasoning in `< 5 seconds` locally without overfitting.
- **Reference code:** [attention_lock_sheet.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/attention_lock_sheet.py), [reasoning_core_geometry.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/reasoning_core_geometry.py), [xray_chains_and_deep_reasoning.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/path_first/xray_chains_and_deep_reasoning.py).
