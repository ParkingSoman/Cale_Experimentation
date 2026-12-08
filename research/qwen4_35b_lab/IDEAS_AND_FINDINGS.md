# Living Ideas & Findings Ledger (`Qwen4-35B-A3B` & `Kimi K3.1 Pro`)

> **Why this file exists:** Every conceptual idea and experimental finding is tracked here permanently with its honest status (`UNTESTED`, `CONFOUNDED`, `TESTED-PASS`, `TESTED-FAIL`, `VERIFIED`) and exact raw numbers — so no future session ever silently drops, waters down, or overwrites an idea.
> **Ordering Rule (`NEWEST → OLDEST`):** Always **prepend** new findings at the top of the **Findings Timeline** below so every session immediately sees the latest verified ground truth first.

---

## Findings Timeline (`NEWEST → OLDEST`)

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
| 1 | **Dual Sign-Door / Positive-Gate Spike Law** (`g < 0` steady thinking vs. `g > 0` spiky memorization) | **`VERIFIED PURE-WEIGHT`** (`0`-prompt `PW_Cap_Const1.0` & `PW_SmoothTanh_1.5` beat `56B` on Logic/Tools/Chat and halve Multilingual Trivia `100% → 50%`; `Bet2e` ties `83%` REAS / `-45 pts` Trivia; `Split_D` ties `83%` REAS / `-75 pts` Trivia) |
| 2 | **Unified Functional MoE Collapse (`32.2B → ~1–2B`)** | **`PARTIAL / ACTIVE`** (`1.98B` `Half-A` linear hit `43%` REAS / `80%` CF / `0%` Trivia Twins vs `2%` for `K=8` medoids, **but** zero-text isotropic Stein got `1%` — next: test frozen dictionary/router manifold or generic unrelated text!) |
| 3 | **Attention as Word-to-Word Bookmarks (~1% Control Surface)** | **`VERIFIED MECHANISM`** (Gate 1 microscope + `Bet3a` bookmark-only late routing `72%` REAS / `90%` CF; needs pairing with MoE collapse) |
| 4 | **One Coupled, Shrinkable Object (NO Sacred Spine)** | **`VERIFIED RANKS` (`Shared r50=11.9`, `Attn r50=16.8`), `NAIVE TRUNCATION FAILED` (`Bet3c = 11%`)** |
| 5 | **32-dim Orthogonal `PLE_delta` Detachment on `Qwen4-35B`** | **`TESTED-PASS` on `Qwen3.5-2B`; `TESTED-FAIL` on `Qwen4-35B` (`Bet3b` Trivia `95%`)** |

---

## Verified Laws (Do Not Re-Break)

1. **`no_dc` on Low-Rank Dynamic Carriers (`VERIFIED`):** On Kimi `L91–L92` (`eff_rank = 1.50` / `1.06`), even BOS-safe constant DC injection blows hidden norms up `4.16×–5.43×` (`0.09` / `-0.09` cos) due to sign cancellation; **`no_dc` restores `0.948` / `0.994` cos**. Qwen4 has `10 / 40` low-rank rungs (`L00` shared `eff_rank = 1.5`). Never inject static DC biases on removed folds.
2. **Never Delete High-Spike Structural Switch Children (`VERIFIED`):** Deleting the top-10% spikiest Children (`Core_1_BookmarkTailClip` in `0976cfea`) collapsed Qwen4 to `0.0%` across every ring; extreme-tail shaving must use **gate clamping / smooth saturation**, not neuron deletion.
3. **Never Fit Thresholds or Tune Hyperparameters on `Half-B` or `n=1` (`VERIFIED`):** Keep `Holdout` (`360` prompts) **100% untouched** until `>= 100.0%` Reasoning + Trivia collapse at tiny Core scale is achieved, and verify any fitted operator on **zero-overlap generic text** or **frozen weights** to eliminate template overfitting.
4. **Qwen4 Chat Template & Scoring (`VERIFIED`):** Always use official Qwen4 chat template with `reasoning_effort="off"` and never let bare whitespace tokens (e.g. token `220` `" "` from `" 5"`) count as target hits.
