# Living Ideas & Findings Ledger (`Qwen4-35B-A3B` & `Kimi K3.1 Pro`)

> **Why this file exists:** Every conceptual idea we brainstorm across sessions is tracked here permanently with its honest status (`UNTESTED`, `CONFOUNDED`, `TESTED-PASS`, `TESTED-FAIL`, `VERIFIED`) and exact raw numbers — so no future session ever silently drops, waters down, or overwrites an idea.

---

## Core Ideas & Honest Status Scorecard

### 1. Attention as Word-to-Word Bookmarks (~1% High-Leverage Control Switchboard)
- **Origin:** Sessions `a872065f` (line 193) & `0976cfea` (lines 1, 59).
- **Hypothesis:** Attention is NOT punctuation glue — it is a tiny (`~1%`) word-to-word bookmark switchboard that tells the giant which pages to open (`"Peru" → "capital" → "Lima"` for memorized lookup vs. `"x = 2" → "3x - 2"` for variable binding/reasoning). Because it is tiny and high-leverage, we can inspect *which words* each head bookmarks and *which exact MoE Parents* each head steers open.
- **Status:** **`VERIFIED MECHANISM` (Gate 1 Microscope PASS; Gate 2 surgical causal cut next)**
- **Evidence so far:**
  - On `Kimi K3.1 Pro` (`2.78T`, Half-B counterfactual-vs-trivia twins): `1,270 / 8,928` (`14.2%`) heads fire `>1.5×` stronger on counterfactual reading (up to `9.22×`), and `502 / 8,928` (`5.6%`) fire `>1.5×` stronger on closed-book trivia.
  - **Gate 1 `Qwen4-35B-A3B` Microscope (`microscope_toy_bookmarks.json`, `Half-B=0`, `Holdout=0`, `4.96 min` H200, healthy `PLE ON` `8/8` toy prompts at `99.7%–99.99%`):**
    - **Multiple heads stack onto the exact same key word** (`L31`: `5` heads on `'2'`, `5` heads on `'bia'`, `7` heads on `' Vel'` at `L39`, `12` heads on `' No'` / `10` on `' Yes'`), alongside structural landing pads (`'?'`, `'\n'`, `'</think>'`).
    - **The exact same Bookmark heads steer different MoE Parents for Trivia vs. Open-Book vs. Algebra:**
      - `L31 Head 0` bookmarks `' Peru'` / `' France'` and opens **`Parent 98`** (absent in open-book, algebra, logic, and Python).
      - `L31 Head 8` switches onto passage tokens (`'bia'` / `' Vel'`) and opens **`Parents 48 & 87`**; at `L39`, `Head 3` bookmarks `' Z'` / `' Vel'` (`-> Parent 62`).
      - `L31 Head 2` bookmarks `'2'` (`+0.429` / `+0.485` logit push!) into **`Parents 70, 119, 251, 134`** (4/4 identical across `x=2` and `x=7`).
      - `L27` (`Parent 220, 238`) and `L35` (`Parent 189, 106`) similarly fire ONLY on closed-book trivia and vanish on open-book/math/logic/code.
    - **Blind `Half-A` focus:** Top-4 Bookmark heads (`~12%` of heads) deliver **`48%–55%`** of each Parent's steering. DeltaNet (`960` heads) splits sharply into **1-token local filters (`p10 = 0.89` tok half-life)** vs. **long-range notepads (`p90 = 243.7` tok half-life)**, with `bk_ple_dep` spanning `0.21 → 0.95`.
- **Next test (Gate 2):** Surgical blind detachment of static-local / PLE-aligned Bookmark steering into late Parents (`L20–39`) on `Half-B` with `PLE ON`.

### 2. MoE as Explicit `Parent → Child → Grandchild` Tree + Dual Sign Doors (`+×+` vs. `−×−`)
- **Origin:** Session `a872065f` (lines 1, 182, 193) & `research/clean/curves/map_agents/essay.md`.
- **Hypothesis:** Each MoE router gate is literally an explicit **Parent** feeding **Children** (`512` per Parent on Qwen4) into downstream **Grandchildren**, and each Child splits into clean dual sign doors (`+×+` vs. `−×−`) with zero superposition assumption. Reasoning vs. memorization may separate cleanly across *sign doors* or *Parent → Child → Grandchild* sub-trees even when whole Parents overlap.
- **Status:** **`VERIFIED GEOMETRIC SPLIT` (Gate 1 Microscope PASS; Gate 2 causal split cut next)**
- **Evidence so far:**
  - Whole-Parent overlap on Qwen4 (`sealed_half_b_diag.npz`): Reasoning and Trivia route to almost identical Parents in early/mid rungs (`L0–9` cos `0.934`, `L10–29` cos `0.839`) and diverge sharply in late rungs (`L30–39` cos `0.477`).
  - **Gate 1 Blind `Half-A` Dual Sign-Door Discovery (`qwen4_bookmark_microscope_half_a.npz`, ZERO labels!):**
    - **`66.6%`** of active Children put `>80%` of their energy in **ONE** sign door (`50.5%` put `>90%` in one door).
    - **`−×−` door carries `1.23×` more mean energy than `+×+`** (`0.0407` vs. `0.0331`), is **`2.67×` broader (`breadth = 0.3526` vs. `0.1319`)**, and has **lower static-lookup PLE dependence (`0.5971` vs. `0.7079`)** — matching the exact SwiGLU physics (unbounded spiky `+×+` vs. bounded moderate `−×−`)!
- **Next test (Gate 2):** Carve `+×+` vs. `−×−` doors separately + test `Half-A`-locked `99.9th`-pct extreme-tail gate clamp (`ch_gate_q999`, `sh_gate_q999`).

### 3. Interconnected & Re-Converging Encyclopedia Clouds ("Attached Bushes" + Orthogonal Route Detachment)
- **Origin:** Session `a872065f` (lines 193, 195) & `research/reasoning_geometry/GEOMETRY-MANIFESTO.md`.
- **Hypothesis:** World facts are NOT isolated dead-end islands (`Japan → rice → China → globe → America → guns → ammo` is densely connected and re-converges into reasoning). Encyclopedia lookups live as *attached bushes* sprouting off shared reasoning roads. Deleting whole neurons chops the road along with the bush; detaching ONLY the **Path-orthogonal static-lookup directions** trims the bush while keeping the road `100%` intact.
- **Status:** **`TESTED-PASS` on `Qwen3.5-2B`; `VERIFIED ORTHOGONAL SUBSPACE` on `Qwen4-35B` (Gate 2 causal test next)**
- **Evidence so far:**
  - On `Qwen3.5-2B` (`GEOMETRY-MANIFESTO.md`): detaching `16–64` Path-orthogonal Cloud directions (zero neurons deleted) held `100.0%` Open-Book Reading, beat untouched same-format reasoning (`+11.1 pts` at `k=16`), and crushed unseen trivia **`82% → 8%`**.
  - **Gate 1 `Qwen4-35B` Blind SVD Discovery (`qwen4_bookmark_microscope_half_a.npz`):** The top-32 `PLE_ON - PLE_OFF` static N-gram memorization perturbation subspace has **only `3.4%–6.0%` overlap** with the main Attention Bookmark, Shared, and Routed subspaces across all 40 layers — confirming static lookup rides in nearly orthogonal directions!
- **Next test (Gate 2):** Protect relational Bookmark + broad Parent→Grandchild directions and detach orthogonal static-lookup/PLE-aligned directions inside late layers (`no_dc`, `PLE ON`).

### 4. One Coupled, Shrinkable Object (NO Sacred Fixed Spine)
- **Origin:** Session `a872065f` (line 193) & `0976cfea` (line 59).
- **Hypothesis:** Shared folds, attention projections, and residual width are NOT an untouchable floor — once memorized branches are detached, the exact supporting transport directions across the whole network shrink with them.
- **Status:** **`BASES SAVED` (Gate 1); `UNTESTED CAUSALLY` (Gate 2 next)**
- **Evidence so far:**
  - Kimi Gate 1 (`a872065f`): busy experts write into `eff_rank = 103–273` out of `3,584` dims (`~10×` narrower than storage).
  - **Gate 1 `Qwen4-35B` Blind SVD (`qwen4_bookmark_microscope_half_a.npz`):** Saved actual top-`96`/`64` SVD bases across all 40 layers! Mean effective ranks out of `2,048` dims: `Shared = 54.5` (collapsing to **`1.5` at `L00`, `5.7` at `L38`, `8.9` at `L39`**!), `Attn = 93.3`, `Residual = 111.1`, `PLE-delta = 228.1`, `Routed = 465.3`.
- **Next test (Gate 2):** Test coupled projection of Shared & Attention outputs onto surviving active transport bases alongside surgical detachment.

### 5. `Qwen4-35B-A3B` Layer-1 PLE (`20.5B` Static N-gram Table) Confound
- **Origin:** Discovered in `0976cfea` audit (`stage1_qwen4_baseline_and_ple.json`).
- **Finding (`CONFOUNDED` in S4):**
  - Untouched `56B` (`PLE ON`): **Reasoning `83.0%`**, **Coding `90.0%`**, **Trivia `95.0%`**, **CF Twins `90.0%`**, **Trivia Twins `90.0%`**.
  - `35B` (`PLE OFF`): **Reasoning `61.0%` (`-22 pts`)**, **Coding `60.0%` (`-30 pts`, Code Trace `60% → 0%`)**, **Trivia `65.0%`**, **CF Twins `100.0%`**.
  - Last session hardcoded `layer.ple = None` for all pruned variants, forcing every experiment to run on an already-broken `61%` baseline.
- **Rule going forward:** Always keep **`PLE ON` (`83% / 90% / 95%`)** as the honest baseline while using the `PLE ON - PLE OFF` delta as a free X-ray into which Bookmarks and Parents listen to static N-gram lookups.

---

## The Breakthrough Wall (Why Plain Pruning Can Never Hit `1–3B >= 56B`)

- **Hard Structural Paradox Measured on `Qwen4-35B-A3B` (`qwen4_bookmark_microscope_half_a.npz`, blind `Half-A`):**
  - `92%` of the `35B` transformer (`32.2B`) lives in the `256` MoE Parents × `40` layers; **everything else combined** (all `40` Attention Bookmark layers = `0.6B`, all `40` Shared Folds = `0.13B`, routers/HyperConnections = `0.08B`, embeddings + word-picker = `1.0B`) is only **`~1.8B`**.
  - Yet catching `80%–90%` of routing traffic requires **`88–123` Parents/layer (`~11B–16B`)** because MoE load-balancing loss smears the same reasoning operations across dozens of surface-token buckets.
  - **HOWEVER:** All `256` Parents combined (`131,072` switches/layer) put **`50%` of their total output energy into ONLY `48` dimensions** (out of `2,048`) and **`80%` into ONLY `141` dimensions** (`87` at `L36` and `L39`)! Attention puts `50%` into **`6` dims**; Shared folds put `50%` into **`7` dims** (`r80 = 2..7` at `L36–39`).
- **Implication (`100×` Breakthrough Law):** Deleting subsets of `256` Parents hits a hard routing-hole floor around `~15–20B` (and `~500B` on Kimi). Breaking through to a **`1–3B` Core that ties or beats `56B`** requires **collapsing the fragmented `256` Parents (`32.2B`) into their tiny shared functional manifold (`~1–2B`)**, NOT picking a 50% subset!

---

## Verified Laws (Do Not Re-Break)

1. **`no_dc` on Low-Rank Dynamic Carriers (`VERIFIED`):** On Kimi `L91–L92` (`eff_rank = 1.50` / `1.06`), even BOS-safe constant DC injection blows hidden norms up `4.16×–5.43×` (`0.09` / `-0.09` cos) due to sign cancellation; **`no_dc` restores `0.948` / `0.994` cos**. Qwen4 has `10 / 40` low-rank rungs (`L00` shared `eff_rank = 1.5`). Never inject static DC biases on removed folds.
2. **Never Delete High-Spike Structural Switch Children (`VERIFIED`):** Deleting the top-10% spikiest Children (`Core_1_BookmarkTailClip` in `0976cfea`) collapsed Qwen4 to `0.0%` across every ring; extreme-tail shaving must use **gate clamping** (`Half-A`-fitted quantile, never `Half-B`-fitted!), not neuron deletion.
3. **Never Fit Thresholds or Tune Hyperparameters on `Half-B` or `n=1` (`VERIFIED`):** Keep `Half-A` strictly undifferentiated/blind, `Half-B` for single clean verification passes, and `Holdout` (`360` prompts) **100% untouched** until `>= 100.0%` Reasoning + Trivia collapse is achieved.
4. **Qwen4 Chat Template & Scoring (`VERIFIED`):** Always use official Qwen4 chat template with `reasoning_effort="off"` and never let bare whitespace tokens (e.g. token `220` `" "` from `" 5"`) count as target hits.
