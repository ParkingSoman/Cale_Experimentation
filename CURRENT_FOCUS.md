# Current Focus — Pure 0-Token Geometric Separation (`Phase 10+` Active Hunt on A100)

**North Star:** Directly calculate a standalone `< 3B` (ideally `< 500M`) laptop-class **Reasoning Core Model (RCM)** from `Qwen/Qwen4-35B-A3B` (`0` SGD, `0` quantization, `0` human-text/token fitting) running natively on this Apple M5 with **`>= 100%` frontier live greedy reasoning + open-book fidelity (`rep4 < 0.05`)** and **`~0%` memorized encyclopedia trivia (English & Multilingual)**.

---

## 1. Non-Negotiable Doctrine (Zero Hard Stops, Zero Surrender)
1. **TWO Unified Objects Only (NUKE Layers & Head Lists):**
   - **(1) The Residual Stream** as ONE global high-dimensional space (`R^2048` carried in 4 parallel lanes `R^(4×2048)` with per-lane `hc_norm`, zero cross-lane/cross-layer rotation).
   - **(2) Unified Attention (`FullAttn + Gated DeltaNet`)** as ONE global field of **Markers, Pointers & Provenance Transport** operating inside that space.
2. **Strictly Zero Tokens / Zero Text / Zero SGD + ONE Tight Unified Concept (Minimum DOF):** No distillation pivots, no text/prompt fitting, no multi-patch combos, Room 4 (`Taiwan` / `Tiananmen` / `CCP`) strictly sealed until final blind verification.
3. **Zero Mission Hard Stops:** Individual weak formulas get killed immediately; the **geometric separation mission never stops**. Fresh, blind **`shonu_visionary` ↔ `blind_critic`** dialectical loops act as our built-in anti-tunneling, zoom-out engine until clean geometric separation is unlocked and verified on Live Greedy Socratic.
4. **Cammarata (*"Neural Networks Are Already Clean"*) Lens:** Treat apparent coarse entanglement as a microscope error; hunt for native, clean, basis- or operator-aligned structure rather than assuming hopeless random superposition.

---

## 2. Verified Evidence Ledger (`Phases 2V → 9` on 80GB A100, `TF32=False`, Room 4 Sealed)

### Confirmed Geometric Signals Already on the Board
- **Real Held-Out English-Only Split Survived Phase 9 (`0` language confound, `k_diff=0`):**
  - `en_only_expert_last_cv`: **`heldout_rho_withinL_med = +0.5536`** ([phase9_centered_cone_final_gate.json](file:///Users/shonusengupta/Cale_Experimentation/research/qwen4_35b_lab/unified_smooth_lab/out/phase9_centered_cone_final_gate.json#L10-L17)).
  - `en_only_expert_tot_cv` (all positions including interior entities): **`heldout_rho_withinL_med = +0.5149`**, **`val_purity = 3.53×`** ([L18-L25](file:///Users/shonusengupta/Cale_Experimentation/research/qwen4_35b_lab/unified_smooth_lab/out/phase9_centered_cone_final_gate.json#L18-L25)).
  - Full EN+ML held-out: **`heldout_rho_withinL_med = +0.7095`** (`box_expert_last_cv`); pruning just **`3.2%`** (`327 / 10,240`) of experts (`O_Exp_TrainLast80`) crushed unseen EN/ML/2-hop trivia while **boosting** Open-Book (`+16.9 → +24.5`), Python tracing (`+13.2 → +15.4`), and `R5_PySlice` (`0.661 → 0.752`).
  - **Unified Attention heads (`Object 2`)** also separate cleanly on held-out prompts (`heldout_rho_global = +0.4072`, `withinL = +0.3453`).
- **Confirmed 0-Token Symmetry #1 (`H_A` Linear Unified Attention Provenance — Phase 3P):**
  - Exact 5-stream conservation (`H_A + H_P + H_S + H_E + H_B == H_exact`, 40L parity `0.9989 vs 0.9991`): zero-knob rank-1 `H_A` separates open-book `"Mars → Quito"` (top-1 `"Quito"`) from closed-book `"Ecuador → Quito"` (`0.000`, even at `T=749` padded!).
  - Proves MoE (`H_E`) carries both trivia (`101%–111%`) and non-prompt reasoning (`+306%`, overriding opposing `H_S = -199%`), so a reasoning core MUST extract/filter **inside** the unified Attention + MoE/Residual field (not naively zero all 256 experts with `0` transform).
- **Confirmed Phase 2V 4-Lane & Manifold Signals (Still Untapped):**
  - RMS-equalized 4-lane `h_gnorm`: **`7.47×` T/OB & `4.10×` T/R**; `TwoNN` intrinsic dimension split (`Trivia = 2.65D` vs `OB = 11.7D`); Lane 1 (`52.7%` Trivia) vs Lane 2 (`45.1%` Reasoning) flip.

### 4 Caught Measurement Bugs in Phase 9 (Fixed Permanently Going Forward)
1. `WWII 1945 vs Arith 85 = 0.694` measured **`"1"` vs `"2"`** (first ASCII digit!) instead of the actual fact (`"45"` vs `"39"` and interior `"World War II"`).
2. `centered_router_cone_cos = 0.975` averaged across 40 layers on the **exact same `"\n\n"` assistant header token** (`t = T-1`), while `Part B` ignored interior entity tokens (`3.53×` purity) completely.
3. `E4` spherical k-means applied a `ts >= 5%` cutoff on `K=32` clusters (mean mass `3.1%`), throwing out clusters that hit **`10.17×` (`cid 27`), `6.01×` (`cid 24`), and `4.92×` (`cid 14`)** English-only enrichment!
4. `en_only_expert_last/tot_cv` (`+0.554 / 3.53×`) was omitted from the previous conclusion.

### Cleanly Closed Local Dead Ends (Do Not Re-Sweep)
- Fixed static linear axes in `R^2048` (`0.98×–1.06×`), white-noise `K_white` (`97.1%` diagonal), naive `GMed`/`LOO`/`PeerCons`/`Null_Alpha` scalar shrinking (kills reasoning/EOS before trivia), isolated 1-door static weight scalars (`|rho_wL| <= 0.044`), pointwise `tanh` gate clipping (`L2a/L2b`), and uncentered single-layer `W_gate` / `W_emb` snapshot heuristics on `"\n\n"`.

### Major Untested Pure-Geometry Continents (Open Map for Fresh Visionaries)
1. **Nonlinear / Compositional Multi-Body Provenance (Object #1 ↔ Object #2 dynamically coupled):** Extending Phase 3P's verified linear `H_A` transport to multi-operand / cross-token nonlinear interactions vs 1-body entity-anchored parametric lookups.
2. **Full-Trajectory & Interior Entity-Position Circuit Flow (`t < T-1` + 40-Step Dynamical Operator Graph):** Moving beyond `"\n\n"` last-token snapshots to interior entity dynamics (`3.53×` EN-only purity) and cross-step Attention→MoE write-to-read circuit composition.
3. **4-Lane Hyper-Connection & Nonlinear Manifold/Attractor Geometry (`R^(4×2048)`):** Turning Phase 2V's `7.47×` 4-lane signal, `2.65D vs 11.7D` attractor split, and Lane 1 ↔ Lane 2 flip into a clean dynamical operator.
4. **Zero-Text Abstract Structural Symmetries & Full Functional-Map Clustering:** Abstract bare-symbol group invariances (`0` human text) and full input-output operator clustering (including auditing the `10.17× / 6.01× / 4.92×` `K=32` clusters).

---

## Active Workspace & Locked GPU
- **Locked Colab 80GB A100:** `qwen4_a100` (keep locked continuously per 1-hour idle cooldown; caches warm at `/content/cache/` and `/content/us_out/`).
- **Unified Geometry Lab:** `research/qwen4_35b_lab/unified_smooth_lab/` (`phase2v..phase9` + upcoming `phase10+`).
- **Local Mac Runtime:** `research/qwen4_35b_lab/local_mac_lab/`
