# Current Focus

> Hold **only** what we care about right now. Replace superseded ideas cleanly in place; run `/declutter` at the end of each session.

## What We Are Building Right Now: A `< 3B` Pure-Geometry Reasoning Core Model (RCM)
- A standalone `< 3B` **Reasoning Core Model (RCM)** (`0` of `256` MoE experts in runtime, `0` of `20.5B` PLE phrase table, `0` SGD, `0` quantization, `0` human-text fitting, ALL `40` layers alive) running natively on this Apple M5 with **`>= 100%` frontier intelligence** and **`0%` memorized encyclopedia trivia**.
- **Core Geometric Thesis ("Iron Out Trivia Crumples + Find the True Curved Surface"):**
  - Memorizing millions of unrelated facts forces sharp high-curvature pinpricks (~30B of overhead). Smoothing those pinpricks kills trivia while keeping conditional reasoning intact.
  - Flat Euclidean projections fail not because reasoning is huge, but because curved, branching (hyperbolic), or coordinate-warped surfaces look artificially high-dimensional in flat Cartesian axes.

## Verified Foundations (`0` SGD, `0` PLE Table, `det == 0.0`, All 40 Layers Alive)
1. **40-Layer Smooth Oracle Beats Untouched 35B (`H0b_Smooth_T075_Mir128_RMS`):**
   - Smoothing routing (`T = 0.75`) + `NaturalMirror(1.28)` across all 40 layers (with 0-token RMS scaling) scores **`83.3%` Top-1** vs Raw 35B's `55.6%` (`Ded = 83.3%`, `CF = 66.7%`, `Code = 100.0%`), passes **4/4 live greedy Socratic reasoning prompts cleanly** (`rep4 = 0.00–0.11`, zero loops), and cuts trivia `87.5% -> 37.5%` (melting `"Ulaanbaatar"` -> `"Ulaanba"`).
2. **Conditionals Are Smooth Low-Degree Polynomials (`P1_Poly2_NoSiLU`):**
   - Deleting SiLU completely and replacing it with a smooth degree-2 polynomial retains `83.3%` across Deduction, Counterfactual, and Code State while collapsing trivia to `12.5%`.
3. **Massive Balanced Redundancy Inside the Smooth Network:**
   - Even deleting a **random 50% of neurons** inside `H0b_Smooth` (`32.2B -> 16.1B` MoE) still holds **`66.7%` Top-1 (`83.3%` Deduction)** and drops trivia to **`12.5%`**, beating every individual-neuron heuristic (which broke cross-neuron cancellation).
4. **Prior Infrastructure Still Active:**
   - Layer-1 `20.5B` PLE table replaced by `0.013B` `stream_3gram` absorber (`ple_stream_3gram_bf16.safetensors`).
   - **Retired / Falsified (Do Not Revisit):** Jacobians / `J-Space` lenses & dynamic firewalls, flat Euclidean subspace truncation (`SVD` / `Q_d`), Helmholtz-Hodge `PureSkew`/`PureSym` splitting, single-neuron ranking heuristics, `L25–39` layer-chopping shortcuts, Taylor/Tucker linearization, `256`-room static slicing, and `INT3` byte-accounting tricks.

## Next Active Step — Pure-Geometry & Truck-Weighing Plan (`pure_geometry_core/`)
1. **Weigh the Smooth Truck (`32B -> 16B -> 8B -> 4B -> 2.9B`):** Measure Barron Smoothness Norm across all 40 layers and run exact Rank-1 **Frank-Wolfe / Carathéodory Herding** (preserving cross-neuron cancellation) vs Maurey sampling vs Random control.
2. **Static Bilinear Tensor Eigendecomposition (Pearce et al., 2024):** Inspect the exact degree-2 weight tensor $Q_L(w)$ on zero-SiLU `40L Poly2` (Attention-readout vs Trivia-readout eigen-gaps & conditional saddle modes).
3. **Curved & Non-Euclidean Surface Geometry (Zero Jacobians):** Measure curved intrinsic dimension (`TwoNN`) vs flat linear rank (`PCA`), **Gromov $\delta$-hyperbolicity** & Lorentz hyperbolic ($\mathbb{H}^r$) vs flat ($\mathbb{R}^r$) distortion (Sarkar's Theorem), **Cartan Moving Frames** ($\kappa_1, \kappa_2$), and **Poincaré–Dulac** curved coordinate straightening directly on the smooth 40-layer trajectories.
4. **Compile & Socratic-Verify `< 2.94B` Core:** Build the winning pure-geometry `< 2.94B` standalone core, verify live greedy Socratic fluency on GPU (`qwen4_zt_a100`), then verify natively on Apple M5.

## Active Commands
- **Run Pure-Geometry Scripts on Locked Colab A100 (`qwen4_zt_a100`):**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/zero_text_stream/colab_zt.py --session qwen4_zt_a100 --script pure_geometry_core/<script.py> --out <out.json> --skip_cache_upload
  ```
- **Run Live 4-Room Socratic Interview Natively on Apple M5:**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/rcm_interview.py --core_file research/qwen4_35b_lab/local_mac_lab/kit_v2/<core>.safetensors --int4_vocab
  ```
