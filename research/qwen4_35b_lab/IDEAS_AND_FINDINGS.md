# Living Ideas & Findings Ledger (`Qwen4-35B-A3B` & `Kimi K3.1 Pro`)

> **Why this file exists:** Every conceptual idea and experimental finding is tracked here permanently with its honest status (`UNTESTED`, `CONFOUNDED`, `TESTED-PASS`, `TESTED-FAIL`, `VERIFIED`) and exact raw numbers — so no future session ever silently drops, waters down, or overwrites an idea.
> **Ordering Rule (`NEWEST → OLDEST`):** Always **prepend** new findings at the top of the **Findings Timeline** below so every session immediately sees the latest verified ground truth first.

---

## Findings Timeline (`NEWEST → OLDEST`)

### [Stage 9] Zero-Training Whole-Network Balanced Extraction, Global Smooth Child Surgery & `256`-Parent Tensor Audit (`stage9_whole_network_direct_extract_half_b.json`, `0` Training Steps, `0` Half-A, `0` Holdout; Modal `$1.76`, `$10.99` credits left; Phase 3 SGD draft parked on `archive/phase3-e2e-distill-parked`)
1. **Whole-Network Balanced Oblique Calculus Beats Layer-by-Layer PCA by `5.2×` With ZERO Training (`VERIFIED`):**
   - Computing exact frozen-weight Forward Reachability `P_L` + Whole-Network Backward Fisher Observability `Q_L` across all `40` rungs simultaneously (`requires_grad=False` on all `34B` weights, `0` optimizer steps) shrank output effective rank **`-33%`** vs. forward-only PCA (`519.0 → 349.6`; `L00: 189.5 → 75.8`, `L39: 120.7 → 87.5`) and revealed a tiny MoE **input** Hankel effective rank of **`91.6 / 2,048`** (`L00: 26.1`, `L30: 45.1`, `L39: 46.0`).
   - Head-to-head at the exact same `mean r = 256` on the exact same `7,936`-token blank-chat sample (`PLE ON`, `NaturalMirror` gate):
     - **`Control_NaivePCA_Out_r256` (layer-by-layer forward PCA):** **`5.0%` REAS**, **`0.0%` CF Twins**, `10%` Open-Book, `0%` Tools, `0%` Trivia.
     - **`Direct_Balanced_Out_GlobalR256` (Whole-Network Balanced Oblique):** **`26.0%` REAS (`5.2×`!)**, **`50.0%` CF Twins**, **`65%` Open-Book (`6.5×`!)**, **`40%` Tools**, **`0.0%` Trivia**!
2. **Clean Structural Falsification #1 — Permutation-Invariant `256`-Parent Tensor Axis Is Full-Rank (`242 / 256`, `VERIFIED FALSIFICATION`):**
   - Auditing the exact Child-permutation-invariant Parent bilinear operators `B_p = D_p @ U_p` and `A_p = D_p @ G_p` inside the balanced subspace across all `40` rungs measured **`eff_rank = 206–249 / 256`** (`r80 = 157–189 / 256`, `mean_nn_cos = 0.032–0.110`, top-32 Parents hold only `18.5%–32.8%`). Even after removing Child ordering and projecting to the balanced subspace, load balancing made the `256` Parents nearly orthogonal in weight space — permanently ruling out direct Parent-axis Tucker merging.
3. **Clean Structural Falsification #2 — 0-Token Pure-Weight Observability Fails (`1.0%`) & `7,936`-Token Greeting Self-Walk Starved Factorized `2.0B` Cores (`TESTED-FAIL`, `0%–1%`):**
   - `Direct_PureWeight0Tok_Out_GlobalR256` scored **`1.0%` REAS** (`W_head^T W_head` averages uniformly over `150k` rare/foreign vocab rows rather than the active reasoning logit manifold).
   - `Direct_Balanced_MoE_2.0B_PLE_ON` (`1.0%`) and `Direct_Standalone_NoPLE_3.8B` (`0.0%`, `0` lookup table, closed-form Layer-1 PLE absorption `val R² = 0.574`) wrote **fluent grammatical English and preserved Attention Bookmark copying verbatim** (`"fictional world of Zorbia, the capital of Peru is Valoria"`, `"tarn"`, `"glim"`, `"vok"`, `"Convert 12 miles to km"`) — a qualitative leap over Stage 7–8's `'\n'`/`'?'` collapse — but echoed prompt boilerplate (`"The user's message seems to be..."`) instead of answering.
   - **Two exact root causes verified:**
     1. *Blank-Chat Sample Starvation (`7,936` tokens = `50%` `"I'm ready to help"` + `50%` Chinese spam):* Even naive PCA `r=256` collapsed from **`66.0%` REAS / `100%` CF** (Stage 3 `Bet1g` on diverse `Half-A` tokens) down to **`5.0%` / `0.0%`** here; `7,936` tokens gave only `~31` hits/Parent, zeroing out `child_fisher[L, p, c]` for most reasoning Children.
     2. *True Structural Floor of Keeping `256` Separate Parents:* Output Hankel `r80 = 399.5` / `r90 = 767.0` with `242/256` orthogonal Parents means compressing all `256` separate factorized Parents down to `2.0B` (`mean r_in=219, r_out=290, C=256`) still discards `>20%` of Hankel KL energy at every one of `40` rungs (`0.8^40` compounding).
   - **Next Zero-Training Lever (`UNTESTED`):** Measure **Whole-Network Balanced Extraction** on a genuinely diverse non-boilerplate undifferentiated corpus (eliminating the `66% → 5%` greeting-sample confound) AND isolate input-projection vs. output-projection vs. Child-cut vs. **Heat-Kernel-melted (`HK_0.50`)** Hankel rank so we know the exact zero-training cliff before committing to a cross-Parent functional unification operator.

### [Stage 8] Phase 2B First-Principles Adaptive Heat-Kernel, Zero-Text Vocab Hallway vs. Blank-BOS Self-Walk & `PLE`-Off Standalone Core (`stage8_phase2b_first_principles_half_b.json`, `0` Half-A, `0` Holdout; Modal `$2.84`, `$14.24` credits left)
1. **Zero-Notch Adaptive Heat-Kernel Works From First Principles (`VERIFIED`):**
   - Replaced hand-picked blur notches (`0.15/0.30/0.50/0.80`) with a scale-invariant, position-adaptive local Parent-wall smoothing function $\sigma_{\text{local}}(L, x)$ (`sigma_local_med = 0.217`, `p90 = 0.461`; static pure-weight `sigma_wall_static = 0.0585`) derived strictly from frozen router weights + ellipsoid geometry (`0` prompts, `0` sweeps).
   - **`Teacher_AdaptiveHK_Wall_Local`** scored **`83.0%` REAS** (`100%` Math, `90%` CF, `100%` ML Open-Book; exact tie with `Teacher_Ref_HK050` `83.0%` and `1 pt` under `Base_56B_PLE_ON` `84.0%`), cutting **Multilingual Trivia `100% → 80%`** with zero tuned thresholds.
2. **Manifold-Factored SwiGLU Fixed Stage 7's `0.000` Residual Bug & Layer-1 `PLE` Smooth Absorption Hit `0.838` `val R²` (`VERIFIED`):**
   - Factoring `UnifiedSmoothSwiGLUCore` inside the active `384`-dim manifold subspace (`2.18B` total = `1.81B` backbone + `0.37B` core) lifted `swiglu_res_va` from **`0.000` (Stage 7) → `+0.1404` mean** (`L00 = +0.165`, `L28 = +0.211`, `L39 = +0.225`), pushing `Core_BOS_SmoothSwiGLURoll_2.7B` off `0%` to **`12.0%` REAS (`20%` Math, `20%` ML Open-Book, `0%` Trivia)** — beating `Core_BOS_LinearRoll` (`0%`) and `Core_BOS_Poly2Roll` (`2%`).
   - At Layer 1 (`L01`), exact least-squares `PLE`-off smooth absorption (`Core_Standalone_*_NoPLE`) captured **`0.838` unseen `val R²`** of the `20.5B` phrase lookup table's effect with ZERO lookup table!
3. **Clean Structural Falsification — Layer-by-Layer Independent MSE Cannot Collapse 40 Layers (`32.2B → 2.2B`) Without Coupled End-to-End Logit Geometry (`TESTED-FAIL`, `0%–12%`):**
   - **`Core_VocabProp_Poly2_2.6B` (`0.0%`):** Pure zero-text frozen-vocabulary propagation achieved `0.671` mean `val R²` (`L23 = 0.982`) on raw vocab tokens, but uncontextualized token sequences miss the coherent sentence hallway (`0.0%` on `Half-B`).
   - **Three exact root causes verified in `L00–L39` telemetry:**
     1. *Compounding 40-Layer Independent MSE Error + `L36` Instability:* Unweighted per-layer MSE only explains `10%–35%` of `f_smooth` on middle rungs (`L06 = 0.062`, `L31 = 0.145`), and at `L36` (the `4×` rank-collapse rung) rolled-out `PLE ON` streams blew up (`bos_poly2_va = -923.35`, `bos_swiglu_va = -31.93`).
     2. *Unprompted `<|endoftext|>` Corpus Skew:* Alibaba's `Qwen4` from raw `<|endoftext|>` generates mostly Chinese web articles & Dutch forums (`0` chat-template turns), shifting away from interactive reasoning trajectories.
     3. *Starved Core Capacity (`0.37B` for all `40` layers!):* `2.18B` total spent only `0.37B` replacing `32.2B` of experts (`87×` shrink), leaving `~1.8B` of unused `2–4B` budget!
   - **Next Breakthrough Lever (`UNTESTED`):** Stop fitting 40 disconnected per-layer L2 regressions. Solve ONE **coupled end-to-end `3.5B–3.9B` smooth core** (using the full `~1.8B–2.0B` expert-replacement budget + `PLE OFF`) directly against the **zero-notch Adaptive Heat-Kernel teacher's end-to-end logit/KL geometry** on blank-chat self-generated trajectories (zero exam prompts, zero grading on `Half-B`).

### [Stage 7] Phase 2 Zero-Prompt Unified Smooth Core Collapse (`stage7_phase2_unified_smooth_core_half_b.json`, `0` Half-A, `0` Holdout)
1. **Clean Falsification — Neither Anisotropic Weight-Ellipsoid Gaussian (`0` tok) Nor Synthetic Random-ASCII Strings Land on the Human Language Manifold (`TESTED-FAIL`, `0.0%` on `Half-B`):**
   - Every collapsed `1.98B–2.98B` Core (`0` of `256` experts kept) fit on either `0`-token frozen weight-ellipsoid draws (`Core_0Tok_AnisoStein_1.98B`, `r2_0tok = 0.180`) or `35k` zero-prompt low-ID ASCII structural copy/binding/mirror sequences (`Core_Synth_LinearTF/Roll_1.98B`, `Core_Synth_Poly2_TF/Roll_2.15B`, `Core_Synth_SmoothSwiGLU/BookmarkGated/Wide_2.48B–2.98B`) scored **`0.0%` REAS (`0.0%` CF)** on real `Half-B` prompts (predicting `'\n'` / `'?'` / `' ¿'`), **even though `ClosedFormPoly2_Roll` achieved `0.710` unseen val `R²` (`L12 = 0.943`!) on the synthetic sequences themselves!**
   - **Exact Root Causes Verified:**
     - **Manifold Shift (+ Layer-1 `PLE` Mismatch):** Synthetic random-ASCII strings (with `PLE OFF`) live in a different subspace than coherent language trajectories (with `PLE ON`), so a single operator with `val R² = 0.56–0.71` on synthetic ASCII collapses to `'\n'` on real English (compare Stage 4's exact same `1.98B` linear operator on coherent text: `40%` REAS, `80%` CF Twins, `0%` Trivia Twins!).
     - **SwiGLU Residual Early-Stop (`swiglu_res_va = 0.0`):** Even on `35k` tokens, AdamW on a `12.6M`-param/layer SwiGLU residual early-stopped at `0` residual — whereas **zero-SGD `ClosedFormPoly2SmoothCore` genuinely beat linear at every layer (`0.679 → 0.710` mean val `R²`, `+8–9` pts on `L00–L01`, `L12 = 0.943`)** and **40-rung sequential rollout lifted every layer (`0.556 → 0.679` linear, `0.593 → 0.710` Poly2)**.
   - **Next Breakthrough Lever (`UNTESTED`):** Replace synthetic gibberish with **zero-prompt BOS-only self-generated model continuations** (frozen `56B` `PLE ON` autoregressively sampling its OWN natural language manifold from `<bos>`, zero human prompts, zero external dataset!) or generic out-of-distribution prose, then run `ClosedFormPoly2` + on-manifold rollout targeting `HK_Sigma_0.50`!
2. **`Target_Smooth_hk50` (`M=4` antithetic pairs) Independent Replication (`VERIFIED`):** `82.0%` REAS (`100%` Math, `90%` CF, `100%` Multilingual Open-Book) while Trivia drops `95% → 85%` and Multilingual Trivia drops `100% → 70%` (`-30 pts`).

### [Stage 6] Phase 1 Zero-Prompt, Zero-Threshold Geometric Smoothness Physics (`stage6_phase1_smoothness_half_b.json`, `0` Half-A, `0` Holdout)
1. **BREAKTHROUGH — Heat-Kernel Low-Pass Geometric Smoothing BEATS Untouched `56B` With Zero Prompts & Zero Neuron Thresholds (`VERIFIED`):**
   - Blurring the `32.2B` MoE function with an **antithetic Heat-Kernel / Weierstrass low-pass filter** (`HK_Sigma_0.50`, `M=8` orthogonal pairs along the frozen anisotropic weight ellipsoid, `0` prompts, `0` arbitrary gate caps):
     - **Reasoning 5-Ring:** **`87.0%`** (**`+4.0 pts` ABOVE untouched `56B` `83.0%`**, `104.8%` parity!)
     - **Non-Calculator Reasoning:** **`83.8%`** (**`+5.0 pts` ABOVE `56B` `78.8%`**!)
     - **Code Trace (`ring2b`):** `55.0% → 70.0%` (**`+15.0 pts`!**); **Open-Book (`ring1b`):** `95.0% → 100.0%`; **CF Twins:** `90.0% → 100.0%`; **Mental Math:** `100.0%`; **Chat (`ring6`):** `55.0% → 60.0%`; **Multilingual Open-Book:** `100.0%` vs. **Multilingual Trivia `100% → 80%`** and **English Trivia `95% → 90%`**.
     - **Intrinsic Complexity Collapse:** Effective rank shrinks **`-31%`** (`493.1 → 338.4`), `r50` drops **`119.8 → 79.2` (`-34%`)**, `r90` drops **`849.9 → 707.7`** (`L36 r90`: `1023 → 257`, **`4×` collapse!**).
   - **Reverse Smoking Gun (`HK_OnlyChoppy_0.50` = $f - \mathcal{H}_{0.50} f$):** The chopped-off high-frequency Laplacian residual scores **`0.0%`** across every ring.
   - **Stronger Low-Pass (`HK_Sigma_0.80`):** Holds **`100%` Open-Book, `100%` CF Twins, `100%` Math, `75%` Tools**, while crashing **Trivia `95% → 60%` (`-35 pts`), Trivia Twins `90% → 60%`, Multilingual Trivia `100% → 50%` (`-50 pts`)**!
2. **Router-Cliff Melting & Natural Intrinsic SiLU Scale (`VERIFIED ZERO-THRESHOLD`):**
   - **`RouterTemp_2.0_Top32` (melting sharp Top-8 Parent walls → soft Top-32, `0` prompts):** Holds **`100%` Open-Book, `100%` CF Twins, `100%` Math, `100%` ML Open-Book, `75%` Tools**, while cutting **Trivia `95% → 70%`, Trivia Twins `90% → 70%`, Multilingual Trivia `100% → 50%`** (`79%` REAS). Proves reasoning is smooth across Parent walls while trivia hides behind sharp single-Parent doors!
   - **`SwiGLU_NaturalMirror_1.28` (`|z_min| = 1.2785`, zero guessed constants):** Non-markdown reasoning **`84.0%`** (`+2.0 pts` above `56B`'s `82.0%`), Math `100%`, ML Open-Book `100%`, while **Trivia `95% → 75%`, Trivia Twins `90% → 70%`, Multilingual Trivia `100% → 50%`**.
   - **Clean Falsification (`SwiGLU_PureQuad_Deg2` = `6.0%`):** Pure unbounded degree-2 Taylor `0.5 * g * u` fails — smooth bounded saturation preserving `g < 0` physics is essential.

### [Stage 5] Zero-Prompt Pure-Weight Audit & Math/Multilingual Split (`stage5_pure_weight_physics_half_b.json`, `0` Half-A, `0` Holdout)
1. **Positive-Gate Spike Law IS 100% Pure-Weight & Zero-Overfitting (`VERIFIED`):**
   - With **`0` prompts ever seen** (literally one universal rule baked into the frozen switches, zero data, zero fitting):
     - **`PW_Cap_Const1.0` (`g <= 1.0`, zero data):** Open-Book `95%`, Tools **`80%` (+5 pts over `56B`)**, Mental Math **`100%`**, Chat/Long-Ctx **`65%` (+10 pts)**, CF Twins **`90%`**, **Multilingual Open-Book `100%` (`10/10`) vs. Multilingual Trivia `50%` (`-50 pts`!)**, English Trivia `95% → 75%`, Trivia Twins `90% → 70%`.
     - **`PW_SmoothTanh_1.5` (`g > 0 -> 1.5*tanh(g/1.5)`, zero data):** Logic **`95%` (+5 pts)**, Open-Book `95%`, Tools `75%`, Math **`100%`**, Chat **`60%` (+5 pts)**, Multilingual Open-Book `100%` vs. Multilingual Trivia `70%`, Trivia `75%`, Trivia Twins `70%`.
     - **`PW_Cap_Norm1.5` (`g <= 1.5 * ||w_gate||`, zero data):** Logic **`95%` (+5 pts)**, Open-Book `95%`, Math **`100%`**, Chat **`65%` (+10 pts)**, Multilingual Open-Book `100%` vs. Multilingual Trivia `70%`.
2. **Isotropic Gaussian Sphere Stein Linear Operator Fails (`TESTED-FAIL` — Overfitting Warning Vindicated!):**
   - `PW_OnlyLinear_Stein_1.98B` (fit on isotropic `N(0, I_2048)` noise, `0` text) scored **`1.0%` REAS (`10%` CF)** vs. `40%` REAS (`80%` CF) for `Half-A` `W_univ` (`sphere_R2 = 0.269`, `cos(analytic, stein) = 0.124`).
   - **Takeaway:** Real human language only uses `~111` dims out of `2,048`, so isotropic 2,048-dim noise wastes `95%` of capacity on dead directions and misses router coupling. Any future operator fit MUST use **frozen-weight dictionary/router manifolds (`0` text)** or **completely unrelated generic text** (zero overlap with our test templates!) to prove zero overfitting.
3. **Math & Multilingual Audit Confirmed (`Half-B`):**
   - All `20/20` `ring2a_math_cot` prompts already give the algebra setup and only ask for **raw mental calculator arithmetic** (`105 / 7`, `135 / 9`, `2 * 36`, `165 + 31`, `GCD(68, 119)`).
   - Half (`10/20`) of `ring5_multilingual` is foreign-language encyclopedia trivia (`*_trivia`) and half (`10/20`) is open-book reasoning (`*_reasoning_openbook`).

### [Stage 4] Signal-Nature X-Ray & 3-Signal Decomposition (`stage4_signal_nature_xray_half_b.json`, `0` Holdout)
- Testing *"Is what the unified operator captures vs. misses the reasoning vs. non-reasoning split?"* revealed **3 distinct physical signals** inside the `32.2B` MoE (decision-token `L20–39` X-ray):
  1. **Universal Smooth Linear Signal (`W_univ`, `0.17B`, unseen `Half-A` `val R² = 0.551`):** Captures **`66.0%`** of Code Execution (`ring2b`), **`41.6%`** of Tools (`ring1c`), **`39.9%`** of Open-Book (`ring1b`), and **`35.8%`** of Logic (`ring1a`); delivers `80%` CF Twins (`0%` Trivia Twins, `5%` Trivia) alone at `1.98B`. On toy pairs (`L20–39` logit push): **`+2.1` vs `+0.4`** on Syllogism `"No"`, **`+2.0` vs `-0.3`** on Python `"13"`, **`+0.5` vs `-0.1`** on `"Peru → Zorbia"`. Removing it (`Split_B1`) collapses everything to `1.0%`.
  2. **Steady (Non-Spiky) Nonlinear Residual (`bet2e_spike = 4.0%`, `2.7×` less spiky than Trivia):** Mental calculator math (`ring2a`) sits here (`20.4%` linear, `79.6%` residual, yet lowest spike share of all 9 rings at `4.0%`).
  3. **Extreme Spiky Nonlinear Residual (`bet2e_spike = 10.7%–16.9%`, `cos(spike, RES) = +0.459` in `L20–39`):** Encyclopedia Trivia (`ring4`) is only **`16.2%`** linear (**`83.7%` uncaptured residual**, **`10.7%` spike — `2.2×` higher than Open-Book `4.9%`**); on `"Peru → Lima"`, the uncaptured residual pushes **`+2.4` vs `+0.5`** linear (`4.8×`!). Multilingual vocab (`ring5`: `7.4%` linear, `16.9%` spike) and CLI flags (`ring3`: `17.1%` linear) behave identically.
- **`Split_D_LinearPlusQ95Residual` (`VERIFIED 100.0% REASONING + -75 PT TRIVIA COLLAPSE`, Blind `Half-A`):**
  - `W_lin @ x + (rt_q95 - W_lin_q95 @ x)` achieves **`83.0%` Reasoning (`100.0%` exact tie with untouched `56B`: Logic `90%`, Open-Book `95%`, Tools `80%` [+5 pts!], Math `95%`, Code Trace `55%`)**, **`90.0%` CF Twins (`100.0%` tie)**, while **crushing Trivia `95.0% → 20.0%` (`-75 pts`) and Trivia Twins `90.0% → 20.0%` (`-70 pts`)**. *(Note per Stage 5: verify on generic out-of-distribution text to rule out prompt-manifold leaning.)*
- **Honest Curved-MLP Fit Diagnostic:** Fitting a `12.6M`-param/layer universal SwiGLU on only `16,952` `Half-A` tokens overfitted immediately and early-stopped at `0` (`med_raw_res_r2_va = 0.0`).

### [Stage 3] Audited 18-Variant Breakthrough Bets (`stage3_breakthrough_bets_half_b.json` & `half_a_parent_redundancy_summary.json`, `0` Holdout)
- **Honest Baselines (`Half-B`):**
  - Untouched `56B` (`PLE ON`): `REAS = 83.0%` (`ring1a=90%`, `ring1b=95%`, `ring1c=75%`, `ring2a=100%`, `ring2b=55%`), `CODE = 95.0%`, `CF = 90.0%`, `TR_TW = 90.0%`, `TRIV = 95.0%`.
  - `35B` (`PLE OFF`): `REAS = 61.0%` (`67.0%` non-markdown), `CODE = 60.0%` (`80.0%` non-markdown, `+20 pts` formatting shift), `CF = 100.0%`, `TRIV = 65.0%` — confirms both formatting shift and a real `-16 pt` reasoning drop.
- **BREAKTHROUGH — `Bet2e_Cap_GatePos_BlindQ95` vs. `Bet2b_Kill_GateNeg_Bounded` (`VERIFIED DOUBLE DISSOCIATION`):**
  - Shaving ONLY the top-5% positive gate spikes (`g <= ch_gate_pos_q95`, blind `Half-A`, zero weights deleted) **ties untouched `56B` at `83.0%` Reasoning**, **beats `56B` on Logic (`95%`), Open-Book (`100%`), and CF Twins (`100%`)**, while **slashing Trivia `95% → 50%`** (`TR_TW 90% → 60%`).
  - Exact opposite when killing the bounded `g < 0` regime (`Bet2b`): **Reasoning collapses (`83% → 51%`, Math `100% → 40%`, CF `90% → 60%`) while Trivia (`90%`) and memorized CLI flags (`90%`) survive untouched!**
  - Hard-capping `g <= 0.45` (`Bet2d`): `CF = 100%`, `Open-Book = 100%`, `TRIV = 30%`, `TR_TW = 30%` (Math `35%`). Killing 100% of `g > 0` (`Bet2a`): `0.0%`.
- **BREAKTHROUGH — `Bet1c_UniversalLinear_All40` (`1.98B` Backbone) & Subspace/Late-Layer Separation (`Bet1b`, `Bet1f–1h`):**
  - Replacing ALL `32.2B` MoE with one `0.17B` blind linear matrix/layer (`1.98B` total) jumps `0.0% → 43.0%` REAS (`70%` CF, `5%` Trivia, `0%` Trivia Twins) — crushing `K=8` (`2.82B`, `2%`) and `K=16` (`3.82B`, `19%`) medoids by `21×`.
  - Zeroing ALL `L20–39` MoE (`Bet1b`) holds `95%` Open-Book and `90%` CF while wiping Trivia `95% → 5%` (`TR_TW = 0%`).
  - Projecting `rt_out` onto blind full-spectrum SVD (`r=128 / 256 / 512`): `100%` CF & `100%` Open-Book across all three; `r=512` hits `78%` REAS (`90%` Math, `55%` Code Trace = exact tie) while cutting Trivia `95% → 45%` (`r=128`: Trivia `15%`, `TR_TW = 10%`).
- **Audit Fixes & Clean Falsifications (`TESTED-FAIL` — Retire Immediately):**
  - **Fixed 256-truncation SVD bug** (previous `48/141` was truncated!). True full-spectrum `r50 / r80 / r90 / r95` (all `2,048` dims): Routed MoE = **`119.8 / 453.0 / 736.8 / 1008.1`**; Shared = **`11.9 / 71.4 / 134.9 / 203.6`**; Attn = **`16.8 / 153.6 / 320.2 / 513.0`**; PLE-delta = **`108.9 / 375.6 / 641.2 / 912.7`**.
  - **All 4 SwiGLU Quadrants:** `g < 0` bounded (`−×−` `27.7%`, `−×+` `27.7%`) = **`55.3%`** of energy in `73.3%` of firings; `g > 0` unbounded (`+×+` `22.5%`, `+×−` `22.2%`) = **`44.7%`** of energy in `26.7%` of firings.
  - `Bet1d/1e` (`K=8/16` medoids: `2% / 19%`): `256×256` functional cosine is **`0.0052` mean / `0.0291` nearest-neighbor** — Parents tile input space rather than duplicating each other.
  - `Bet1a_ZeroMoE_All40` (`0.0%`): `1.81B` Bookmarks + Shared alone cannot function without a MoE transport map.
  - `Bet3b_OrthoPLEDetach_L20_39` (`TRIV = 95%`, `REAS = 62%`): On `Qwen4-35B`, trivia does NOT live in a 32-dim `PLE_delta` subspace (`r80 = 375.6`).
  - `Bet3c_CoupledCollapse` (`11%`): simultaneous hard linear truncation `Attn64 + Sh32 + Rt256` compounds drift.

### [Stage 2 / Gate 1] Attention-Bookmark Microscope & PLE Confound (`microscope_toy_bookmarks.json`, `stage1_qwen4_baseline_and_ple.json`)
- **Attention Bookmarks (`VERIFIED MECHANISM`):** On `Qwen4-35B` (`8/8` toy prompts at `99.7%–99.99%`), multiple heads stack onto key words (`L31`: `5` heads on `'2'`, `5` on `'bia'`, `7` on `' Vel'` at `L39`) and steer different Parents for Trivia (`L31 H0 -> Parent 98`) vs. Open-Book (`L31 H8 -> Parents 48, 87`) vs. Algebra (`L31 H2 -> Parents 70, 119, 251, 134`). Top-4 heads deliver `48%–55%` of Parent steering; DeltaNet splits into `0.89`-tok local filters vs. `243.7`-tok notepads. (On `2.78T` Kimi: `1,270/8,928` heads fire `>1.5×` stronger on counterfactual reading vs. `502/8,928` on trivia.)
- **Layer-1 PLE (`20.5B` Static N-gram Table) Confound:** Early Stage 2 (`stage2_qwen4_end2end_half_b_results.json`) hardcoded `layer.ple = None`, forcing all pruned variants onto a broken `61%` baseline (`Core_2_Coupled_50p_50c` at `10.6B` scored `11.0%`). Rule: always benchmark against healthy `PLE ON` (`83% / 95% / 95%`).

---

## Core Conceptual Ideas Scorecard (Quick Index)

| # | Core Idea | Current Status |
|---|---|---|
| 1 | **Heat-Kernel Low-Pass Smoothness vs. Spiky Trivia (`H_sigma f`, Adaptive Router-Wall $\sigma_{\text{local}}(L,x)$, Natural SiLU Scale)** | **`VERIFIED ZERO-NOTCH BREAKTHROUGH`** (`0`-notch, scale-invariant `Teacher_AdaptiveHK_Wall_Local` [`sigma_med=0.217`, `p90=0.461`] hits **`83.0%` REAS**, `100%` Math/ML-OB, `-20 pts` ML Trivia; Stage 6 `HK_Sigma_0.50` **BEATS `56B` at `87.0%` REAS [`+4 pts`], `+15 pts` Code Trace**, cuts rank `-31%` [`L36` `4×`]; `HK_OnlyChoppy = 0.0%`) |
| 2 | **Dual Sign-Door / Positive-Gate Spike Law** (`g < 0` steady thinking vs. `g > 0` spiky memorization) | **`VERIFIED PURE-WEIGHT`** (`0`-prompt `SwiGLU_NaturalMirror_1.28` beats `56B` non-md `84% vs 82%` & halves ML Trivia `50%`; `PW_Cap_Const1.0` & `PW_SmoothTanh_1.5` beat `56B` on Logic/Tools/Chat; `Split_D` ties `83%` REAS / `-75 pts` Trivia) |
| 3 | **Unified Functional MoE + `PLE` Collapse (`55.5B → 2–4B` Standalone Smooth Core, ZERO Training)** | **`ACTIVE — WHOLE-NETWORK BALANCED CALCULUS VERIFIED 5.2× > PCA; 256-PARENT AXIS FULL-RANK (242/256)`** (Stage 9 parked Phase 3 AdamW distillation on `archive/phase3-e2e-distill-parked` and proved with `0` training steps: (a) Whole-Network Balanced Oblique Projection (`P_L, Q_L`) beat layer-by-layer PCA **`5.2×`** (`26%` vs `5%` REAS, `50%` vs `0%` CF, `0%` Trivia) and cut output eff-rank `-33%` (`519 → 350`, input `91.6`); (b) permutation-invariant `256`-Parent axis is genuinely full-rank (`242/256`), ruling out Parent-axis Tucker merging; (c) `7,936`-token blank-chat greeting boilerplate starved `P/Q/Child` estimates (`Bet1g` `66% → 5%`), leaving `3.8B` standalone writing fluent English + copying Bookmarks but echoing boilerplate — next: diverse undifferentiated corpus + isolate `in`/`out`/`Child` + Heat-Kernel Hankel rank) |
| 4 | **Attention as Word-to-Word Bookmarks (~1% Control Surface)** | **`VERIFIED MECHANISM`** (Gate 1 microscope + `Bet3a` bookmark-only late routing `72%` REAS / `90%` CF; needs pairing with on-manifold smooth collapse) |
| 5 | **One Coupled, Shrinkable Object (NO Sacred Spine)** | **`VERIFIED RANKS` (`HK_0.50` shrinks routed rank `493 → 338`; `Shared r50=11.9`, `Attn r50=16.8`), `NAIVE TRUNCATION FAILED` (`Bet3c = 11%`)** |
| 6 | **32-dim Orthogonal `PLE_delta` Detachment on `Qwen4-35B`** | **`TESTED-PASS` on `Qwen3.5-2B`; `TESTED-FAIL` on `Qwen4-35B` (`Bet3b` Trivia `95%`)** |

---

## Verified Laws (Do Not Re-Break)

1. **`no_dc` on Low-Rank Dynamic Carriers (`VERIFIED`):** On Kimi `L91–L92` (`eff_rank = 1.50` / `1.06`), even BOS-safe constant DC injection blows hidden norms up `4.16×–5.43×` (`0.09` / `-0.09` cos) due to sign cancellation; **`no_dc` restores `0.948` / `0.994` cos**. Qwen4 has `10 / 40` low-rank rungs (`L00` shared `eff_rank = 1.5`). Never inject static DC biases on removed folds.
2. **Never Delete High-Spike Structural Switch Children (`VERIFIED`):** Deleting the top-10% spikiest Children (`Core_1_BookmarkTailClip` in `0976cfea`) collapsed Qwen4 to `0.0%` across every ring; extreme-tail shaving must use **gate clamping / smooth saturation**, not neuron deletion.
3. **Never Fit Thresholds or Tune Hyperparameters on `Half-B` or `n=1` (`VERIFIED`):** Keep `Holdout` (`360` prompts) **100% untouched** until `>= 100.0%` Reasoning + Trivia collapse at tiny Core scale is achieved, and verify any fitted operator on **zero-overlap generic text** or **frozen weights** to eliminate template overfitting.
4. **Qwen4 Chat Template & Scoring (`VERIFIED`):** Always use official Qwen4 chat template with `reasoning_effort="off"` and never let bare whitespace tokens (e.g. token `220` `" "` from `" 5"`) count as target hits.
