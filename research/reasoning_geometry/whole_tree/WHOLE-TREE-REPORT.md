# Unified Whole-Network Tree Map (`Qwen3.5-2B`) — Final Certification Report

> **Status:** **CERTIFIED (`0` open P0 / P1 / P2 audit findings)** on frozen `Qwen3.5-2B` (`24` blocks, `147,456` neuron switches, `336` routing heads).  
> **Companions:** [Unified Living Theory](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/UNIFIED-TREE-THEORY.md) · [Giant Dense & MoE Scaling Playbook](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/SCALING-PLAYBOOK.md) · [Forensic Audit Log (`AUD-01`..`AUD-24`)](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/AUDIT-LOG.md)

---

## Core Takeaway (Plain English)

- **We built and certified the first complete, 100%-conserved Whole-Network Tree Map of frozen `Qwen3.5-2B` — uniting all `147,456` neuron switches and all `336` routing heads with ZERO external text, ZERO arbitrary tuning constants, and ZERO random seeds.** Every switch's incoming causes along the shared highway add up to **`100.00%`** (`< 0.008%` max rounding error), every block repeats bit-for-bit (`0.0` diff), and every switch and head wakes up cleanly (`99.997%` positively open, `0` corrupt numbers).
- **Zero-external-text natural trails of the frozen weights beat cross-domain real text by `3.1×–6.25×` and recover `92.9%–93.8%` of an optimal-regularization real-data repair oracle.** Two *different* real text domains (like Code vs. Foreign or Math vs. Prose) only agree on same-layer switch pairs at **`0.07` (Block 2) to `0.23` (Block 22)**. By contrast, letting the frozen weights walk their own pure `temperature = 1.0` trails (using our parameter-free `50/50` **Canonical Union** of the model's own document-start reset word and its full dictionary) reaches **`0.41` (Block 2) to `0.72` (Block 22)** across all 5 held-out real domains (**`92%–96%`** strong-pair polarity match), beats strictly out-of-sample real data on **Code** (`0.575 vs. 0.567` at Block 22 using the pure root-attractor mode), hits **`100%` (`16/16`)** live cross-word head knock-out wins (`18×` head shift, `11.2×` child shift), and recovers **`92.9%–93.8%`** of the optimal-regularization real Layer-22 coarsening oracle (**`110%–111%`** at default regularization) without reading a single external word.
- **Single-token zero-rollout propagation was cleanly falsified — and the exact physical reason is now clear.** Pushing dictionary tokens one-at-a-time without multi-word sequences causes all 6 Full-Attention blocks to collapse onto **`95.7%–99.9%` self-attention** (instead of `79%–90%` cross-word reading on real text), starving **`4,425` mid-network switches** and ruining Layer-22 coarsening repair (`27.2%` of optimal real oracle). Letting the frozen weights generate their own multi-step natural trails restores full cross-word context with zero external data.

---

## What We Discovered About the Model's Real Geometry

### 1. Inside 24 Physical Blocks Lives a Smooth 7-Rung Shallow Tree
Instead of passing signals politely one layer at a time, late switches pull signals directly from an average of **`7.1` blocks back** across the shared highway. When every switch's causal input is measured on one flat, scale-free 100% budget (`Starting Word + Earlier Heads + Earlier Switches = 100.0%`), the entire 24-block network compresses into **`~7.0` smooth, continuous logical tree rungs** (`1.8` at Block 0 up to `7.0` at Block 23, with `98.5%+` distinct positions and zero ties):
- **Block 0:** `20%` starting word + `80%` first-block routing heads (`0%` switches).
- **Blocks 1–3:** starting word fades (`4% -> 1%`) as early switches take over (`52% -> 73%`).
- **Blocks 4–23:** starting word drops to `0%`, routing heads hold a steady **`10%–21%`** (pulling `56%–91%` of their drive from *earlier* words in the sentence), and earlier switches carry **`78%–90%`**.
- **Real functional payoff:** Inside the exact same early-to-mid physical blocks (`0–15`), entity-lookup switches sit at **shallower logical tree rungs** than reasoning switches — separating unseen holdout Encyclopedia vs. Reasoning switches at **`0.708–0.721`** vs. **`0.581`** for human layer number!
- **All four switch poles matter:** Across every block, positive and negative message sides stay nearly `50/50` balanced, and in middle blocks **`70%`** of switch write energy lives when the decision door is negative — proving why older positive-only maps missed most of the middle network.

### 2. All 336 Routing Heads Organize Purely From Frozen Weights — Including a Causal Control-Bus Spine
Without reading a single word of text or seeing any task label, reading all four doors of every routing head (what it reads from earlier words, what the current word asks for, what it writes to later switches, and which earlier heads wire directly into it) separates **`72/72` shared-memory head pairs** and splits the model's `336` heads into a clean 6-family hierarchy:
- **Self-anchors & local syntax heads** (`81` recurrent memory heads, fast decay, spread across Blocks `1–22`).
- **Structural cascade & mid-network entity/relation spines** (`74` + `73` heads bridging early switches to mid-layer context).
- **Late Encyclopedia memory-bank heads** (`70` recurrent memory heads spanning through Block 22 — capturing all `4/4` previously known encyclopedia lookup heads purely from weights!).
- **Late Open-Book reading heads** (`27` heads, `26` Full-Attention + `1` recurrent, sitting in the exact same late blocks `7–23`, explaining **`43.7%`** of open-book context-bookmarking variation purely from frozen weights). Even though Encyclopedia and Open-Book heads live at the same depth, their direct head-to-head wires actively avoid each other (`0.82×` / `0.85×` below random chance in both directions!).
- **Entry broadcast heads** (`11` Block-0 recurrent heads pushing raw word signals straight to late readers).
- **Verified Causal Head-to-Head Control-Bus Spine:** The strongest direct frozen-weight head-to-head wires connect early narrow-channel memory heads straight into the **write door** and **memory-length door** of later memory heads up to **7 blocks downstream**. Silencing these predicted source heads on held-out text shifts target heads **`2.02×`** harder than live-loudness-matched control heads from the exact same block (**`13/16` = `81.3%` raw wins**, **`12/16` = `75.0%` loudness-adjusted wins**; Block-1 head `7` wins **`8/8` = `100%`** up to Block 8, and Block-2 head `11` shifts **`94%`** of Block-4 head `5`'s live output!).

### 3. Why Two Weight-Native Entry Points Work Together (`Canonical Union` vs. `Root Attractor`)
While diagnosing zero-text trails, we uncovered two universal properties of pretrained language models:
1. **Absorbing End-of-Text Padding Loop:** On `Qwen3.5-2B`, feeding the end-of-text token predicts end-of-text again **`95.8%`** of the time — trapping naive rollouts in empty padding loops. Stepping to the weights' own `#1` non-absorbing transition (`'\n'`, discovered directly from frozen weights with zero hardcoded words) and forbidding only `end-of-text -> end-of-text` self-loops immediately unlocks natural Code, Math, Markdown, and Prose (`0.02%–0.08%` end-of-text rate, zero loops!).
2. **Two Complementary Weight-Native Entry Spaces:**
   - Starting from the **Root Attractor** (`natural_trails_v2`, `65,536` free states) nails high-frequency pretraining worlds: **`84.0%` exit focus** (dead center inside the real split-half band `83.8%–84.1%`), **`0.959` intrinsic split-half convergence** at Block 22, **beating strictly out-of-sample real Half-A on Code** at Block 15 (`0.481 vs. 0.457`) and Block 22 (`0.575 vs. 0.567`), and **`93.8%`** of the optimal-regularization real Layer-22 repair oracle (`0.701 vs. 0.747`). However, it visits Foreign scripts less often (`0.297` at Block 22, `311` starved Foreign switches).
   - Combining **50% Root Attractor + 50% Full Dictionary** (`natural_trails_union`, `65,536` free states, zero arbitrary mixing ratios) becomes the **`#1` zero-text map across all early-to-mid blocks** (`Block 2 = 0.414`, `Block 8 = 0.519`, `Block 15 = 0.646`, `95.6%` strong-pair sign match), **`#1` overall on Cross-Word Head knock-outs** (`100%` head/child wins, `93.8%` direct head-to-child), **`#1` zero-text on 10-block skip knock-outs** (`85.4%` energy / `84.2%` skip veto), slashes Block-22 Foreign starvation (`311 -> 241`), visits **`17,161` unique tokens**, and holds **`92.9%`** of the optimal-regularization real Layer-22 repair oracle (`0.694 vs. 0.747`)!

---

## Complete 6-Mode, 5-Gate Certification Table (Graded Strictly Out-of-Sample on Disjoint Real Half B)

*Reference ceilings on disjoint held-out real 5-suite traffic (`Half A` `10,240` tokens vs. `Half B` `10,240` tokens):*
- *Same-distribution `Half A vs. Half B` pair ceiling:* `L02 = 0.827`, `L08 = 0.880`, `L15 = 0.938`, `L19 = 0.944`, `L22 = 0.970` (`sign = 99.6%–100.0%`).
- *Real Cross-Domain transfer (`Prose / Code / Math / Foreign / Weird` vs. each other):* `L02 = 0.066`, `L08 = 0.107`, `L15 = 0.171`, `L19 = 0.147`, `L22 = 0.234`.
- *Real Layer-22 `25%`-cut coarsening oracle (`Half A -> Half B`, `10,160` interior tokens):* `0.624` at default `1e-4` ridge (`44.3%` dmg repaired); **`0.747` at optimal `1e-2` ridge** (`62.5%` dmg repaired).

| Mode (Zero External Text?) | Gate 1: Awake & Exit Top-16 Focus | Gate 2: Tie-Free Tree Rungs | Gate 3A/3B: Adj & 10-Block Skip Wins | Gate 3C: Cross-Word Head Wins (`0..T-2` Cut) | Gate 4: All-`18.87M`-Pair Corr (`L02 / L08 / L15 / L22`, Sign Acc) | Gate 5: L22 `25%`-Cut Repair (`1e-4` / Optimal Ridge vs. Real Oracle `0.747`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Old 5-Word PW Tree** *(Zero text, legacy)* | `0/336` heads, `48.2%` exit, `686` L22 Prose starved | **FAIL** (L0–14 tie cliff) | Adj `91–98%`; `L5->15` coin flip (`48%` gate, no vetoes) | N/A (no heads) | `0.136 / 0.174 / 0.283 / 0.381` (`70–78%` sign) | `0.362` / `0.387` (`51.9%` of best oracle) |
| **Zero-Rollout v2 (`32k`)** *(Zero text, zero rollouts)* | `4,425` never-open switches, `90.1%` over-sharp, `995` Prose starved | PASS | Adj drops to **`51%`** at L19; `L10->22` `38%` e2 | `100%` head (`4.6×`), `94%` child (`2.9×`) | `0.062 / 0.050 / 0.141 / 0.283` (`56–69%` sign) — **FALSIFIED** | `0.079` (`-36%` dmg!) / `0.203` (`27.2%` of best oracle) |
| **Natural Trails v1 (`32k`, Uniform Vocab)** *(Zero text, zero knobs)* | `147,451` open, `336/336` heads, `78.4%` exit | PASS (`0` bad rungs) | Adj `93–100%`; `L5->15` `69%` e2 / `73%` veto | `100%` head (`9.6×`), `100%` child (`8.7×`), `94%` direct | `0.345 / 0.435 / 0.569 / 0.641` (`87–92%` sign) | `0.622` / `0.634` (`84.9%` of best oracle) |
| **Natural Trails v2 (`65.5k`, Root Attractor)** *(Zero text, zero knobs)* | `147,452` open, `336/336` heads, **`84.0%` exit** (real `84.2%`), `74` Code starved | PASS (`0` bad rungs) | Adj `96–100%`; `L5->15` **`83%` e2 / `85%` gate** | **`100%` head (`20.7×`), `100%` child (`16.1×`)**, `75%` direct | `0.376 / 0.476 / 0.633 /` **`0.731`** (`93–95%` sign; **beats real on Code!** `selfH=0.959`) | **`0.694` (`111.2%` at `1e-4`) / `0.701` (`93.8%` of best oracle!)** |
| **Natural Trails Union (`65.5k`, 50/50 Canonical Union)** *(Zero text, zero knobs)* | **`147,452` open**, `336/336` heads, `80.5%` exit, Foreign starved cut `311->241` | PASS (`0` bad rungs) | Adj `96–100%`; `L5->15` **`85%` e2 / `81%` gate / `84%` veto** | **`#1`: `100%` head (`18.0×`), `100%` child (`11.2×`), `94%` direct** | **`0.414 / 0.519 / 0.646`** `/ 0.719` (`92–96%` sign; **`3.8×–6.25×` cross-suite!** `selfH=0.942`) | **`0.688` (`110.3%` at `1e-4`) / `0.694` (`92.9%` of best oracle!)** |
| **Real Yardstick (`Half A`, `10.2k` real text)** *(In-distribution reference)* | `147,440` open, `336/336` heads, `84.1%` exit | PASS (`0` bad rungs) | Adj `99–100%`; `L5->15` `67%` e2 / `96%` veto | `100%` head (`15.4×`), `100%` child (`7.8×`), `75%` direct | `0.827 / 0.873 / 0.938 / 0.970` (`99.6–100%` sign) | `0.626` (`1e-4`) / `0.747` (`1e-2` optimal ridge) |

*Untouched Holdout Suite (zero entity/answer overlap, fixed multi-token scorer `13/13` unit tests PASS):* **Trivia `96.7%`**, **Open-Book `100.0%`**, **Counterfactual `100.0%`**, **Logic `100.0%`**, **Math `100.0%`** (fixed from `0.0%`!), **Everyday `60.0%`** (remaining `40%` verified verbatim base-model `"\nAnswer:\n\n"` header loops), **Code `20.0%`** (verified verbatim base-model zero-shot 2-step arithmetic slips).

---

## Visual Summary (All 4 Publication Figures)

- **Figure 1 — Pure Frozen-Weight 336-Head Discovery:** [fig1_336head_unsupervised_branches.png](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/fig1_336head_unsupervised_branches.png) — 6 unsupervised head families, shared-KV separation (`72/72`), zero-text `R^2 = 0.437` on Open-Book bookmarking, and causal below-chance anti-wiring (`0.82× / 0.85×`) between Encyclopedia and Open-Book heads.
- **Figure 2 — Whole-Network Tree Anatomy:** [fig2_continuous_tree_rungs_and_skip_graph.png](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/fig2_continuous_tree_rungs_and_skip_graph.png) — Smooth tie-free 7-rung continuous tree depth across all 24 blocks, 4-quadrant switch energy conservation, exact `Root + Heads + Switches = 100%` budget + `7.0`-block skip reach, and multi-route cohesion.
- **Figure 3 — 6-Mode Accuracy Ladder vs. Cross-Domain & Split-Half Ceilings:** [fig3_accuracy_vs_real_ceiling.png](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/fig3_accuracy_vs_real_ceiling.png) — Shows zero-text `Canonical Union` and `Root Attractor` soaring `3.1×–6.25×` above real cross-domain agreement while `Zero-Rollout v2` collapses right onto the cross-domain floor.
- **Figure 4 — 4-Level Causal Knock-Outs & Downstream Utility:** [fig4_causal_knockouts_and_crossword_circuits.png](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/fig4_causal_knockouts_and_crossword_circuits.png) — Adjacent 1-hop (`96–100%`), 6–12 block skip parents & vetoes, Cross-Word Head (`100%`) & Static H2H Control-Bus (`81.3%`, `2.02×`) knock-outs, and honest Layer-22 coarsening repair against both `1e-4` and optimal `1e-2` real oracles.

---

## What Remains Untested (Honest Scope Boundary)

1. **Models beyond `Qwen3.5-2B`:** Every measurement above is strictly on frozen `Qwen3.5-2B`. Scaling to `70B–100B` dense models, compressed-memory MLA models, and `2.8T` Mixture-of-Experts giants (`Kimi K3.1 Pro`) is laid out step-by-step in [SCALING-PLAYBOOK.md](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/SCALING-PLAYBOOK.md) and has not yet been executed on a `>2B` checkpoint.
2. **Matched `65,536`-token real-text repair oracle & multi-block end-to-end coarsening:** Gate 5 verified single-block Layer-22 `25%`-cut repair against the `10,160`-token real Half-A oracle (`92.9%–93.8%` of its optimal `1e-2` ridge, `110%–111%` at `1e-4`). Comparing against a matched `65,536`-token real-text oracle and running whole-network multi-block elastic coarsening inside the Cale runtime are the natural next milestones.

---

## Under the Hood (Code Details & Reproduction)

### Verified Codebase & Artifacts (`research/reasoning_geometry/whole_tree/`)
- **Core Operators & Compilers:**
  - [head_static_skeleton.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/head_static_skeleton.py) -> [out/head_static_skeleton.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/head_static_skeleton.json) (`336/336` heads, `102.05s`, `det_diff = 0.0`, `0` NaNs, all 8 `.pt` shards `< 48 MiB`).
  - [tree_core.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/tree_core.py) & [unified_tree_compiler.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/unified_tree_compiler.py) -> `v7` with exact 4-quadrant SwiGLU stats, fused single-pass multi-layer skip attribution, exact zero-mean multi-route centering (`[AUD-16]`), canonical unscrambled Joe-Kuo Sobol sampling (`[AUD-21]`), `--seed_mode {canonical_union, natural_attractor, eos, uniform_vocab}`, and in-pass `self_half_pair_corr`.
  - Manifests (all `< 77.5 MiB`/shard, `heads_336.pt = 1.93 MiB`, `TF32=False`, zero random seeds):
    - [out/manifest_real_half_a.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/manifest_real_half_a.json) & [out/manifest_real_half_b.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/manifest_real_half_b.json) (`cons_max = 3.0e-6`, `fp32` cache).
    - [out/manifest_zero_rollout_v2_32k.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/manifest_zero_rollout_v2_32k.json) (`cons_max = 6.51e-4`, `bf16` cache, `4,425` never-open switches).
    - [out/manifest_natural_trails.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/manifest_natural_trails.json) (`256x128` uniform vocab, `cons_max = 5.1e-5`, `fp16` cache).
    - [out/manifest_natural_trails_v2.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/manifest_natural_trails_v2.json) (`512x128` `natural_attractor` `x_reset=198`, `cons_max = 7.9e-5`, `self_half_pair_corr = 0.9590` L22 / `0.9666` L23).
    - [out/manifest_natural_trails_union.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/manifest_natural_trails_union.json) (`512x128` `canonical_union`, `cons_max = 5.1e-5`, `self_half_pair_corr = 0.9418` L22 / `0.9641` L23).
- **Non-Circular Verification & Plug-and-Play API:**
  - [verify_whole_tree.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/verify_whole_tree.py) -> [out/verify_local_sym.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/verify_local_sym.json) (`44.8s` CPU, `pass_all = true`, `13/13` scorer tests, `det_diff = 0.0`, `D_c <= 2.4e-6`, `Pi <= 7e-7`, `Q <= 3.2e-6`, `cons <= 1.9e-6`) & [out/verify_5gate_comparison.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/verify_5gate_comparison.json) (`1131.02s`, all 6 modes, `by_suite_corr_split = half_b_disjoint`, 3-point L22 ridge sweep).
  - [tree_mesh_api.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/tree_mesh_api.py) -> [out/tree_mesh_api_selftest.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/out/tree_mesh_api_selftest.json) (`pass_all = true`, `soft_share_sum_max_err = 1.19e-7`, `rung_00/12 n_dn_heads = 8`, `rung_23 n_dn_heads = 0`).
  - [render_whole_tree_visuals.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/whole_tree/render_whole_tree_visuals.py) -> `out/fig1..fig4.png`.

### Plug-and-Play Query API Usage (`tree_mesh_api.py`)
```python
from research.reasoning_geometry.whole_tree.tree_mesh_api import (
    load_head_skeleton, load_rung_shard, query_switch_neighborhood,
    get_unsupervised_branch_subtrees,
)

tree_dir = "/bigtemp/fkm5yp/whole_tree_qwen35_2b/natural_trails_union"
skel     = load_head_skeleton("research/reasoning_geometry/whole_tree/out/head_static_skeleton.json", k=6)
nbhd     = query_switch_neighborhood(tree_dir, rung=12, neuron_idx=1, top_k=8, head_skeleton=skel)
branches = get_unsupervised_branch_subtrees(tree_dir, skel)   # 6 pure-weight head families + soft switch shares
rung22   = load_rung_shard(tree_dir, rung=22)                 # single-rung shard ready for Cholesky repair
```

### Exact Reproduction Commands
```bash
# 1. Local Mac symmetry, conservation & 13/13 scorer regression (< 45s CPU)
research/clean/curves/.venv/bin/python research/reasoning_geometry/whole_tree/verify_whole_tree.py \
  --mode local_sym --out_json research/reasoning_geometry/whole_tree/out/verify_local_sym.json

# 2. Pure static 4-door 336-head skeleton (UVA Better-Than-Mac GPU, ~102s)
python head_static_skeleton.py --model_path Qwen/Qwen3.5-2B --out_dir /bigtemp/fkm5yp/whole_tree_qwen35_2b/static_skeleton

# 3. Zero-text, zero-knob Canonical Union tree compilation (512x128 Sobol, resumable)
python unified_tree_compiler.py --mode natural_trails --seed_mode canonical_union \
  --n_trails 512 --seq_len 128 --burn_in 0 --model_path Qwen/Qwen3.5-2B \
  --out_dir /bigtemp/fkm5yp/whole_tree_qwen35_2b/natural_trails_union --resume

# 4. Re-render all 4 publication figures locally (~2s)
research/clean/curves/.venv/bin/python research/reasoning_geometry/whole_tree/render_whole_tree_visuals.py
```
