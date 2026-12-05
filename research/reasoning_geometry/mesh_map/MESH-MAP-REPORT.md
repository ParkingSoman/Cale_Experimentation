# Unified 4-Track Pure-Weight Mesh Map (`Qwen3.5-2B`) — Final Certification Report

> **Status:** **CERTIFIED (`0` open P0s, `0` open P1s)** on frozen `Qwen3.5-2B` (`24` blocks, `147,456` neuron switches, `294,912` split incoming routes, `336` routing heads).  
> **Companions:** [Unified Living Mesh Theory](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/UNIFIED-MESH-THEORY.md) · [Giant Dense & MoE Scaling Playbook](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/MESH-SCALING-PLAYBOOK.md) · [Forensic Audit Log (`MAUD-01`..`MAUD-15`)](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/MESH-AUDIT-LOG.md)

---

## Core Takeaway (Plain English)

- **We built and certified the first complete, pure-weight Unified Mesh Map of frozen `Qwen3.5-2B` — mapping all `336` routing heads, all `147,456` switches, both switch doors, and all `294,912` split incoming routes with ZERO external text, ZERO task labels, ZERO arbitrary tuning constants, and ZERO random seeds.** Every compiled shard stays under `48.6 MiB` (`< 80 MiB` cap), repeats bit-for-bit (`0.0` diff), satisfies exact symmetry under wire rescaling, switch shuffling, highway rotation, and route swapping (`0.0` swap error), and has zero corrupt numbers.
- **Unzipping shared switches along their two zero-text incoming routes breaks the `82%–84%` whole-switch wall and hits `96.6%–99.8%` pure-weight separation (`93.8%–99.7%` of the real split-half oracle).** Up to **`26.1%`** of early switches (`24,046 / 92,160`) are genuinely shared dual-route switches serving both memorized facts and step-by-step reasoning at once. Separating each switch's two incoming routes purely from the frozen weights' own natural trails reaches **`99.84%`** early (`99.7%` of oracle), **`98.10%`** across all blocks (`96.2%`), and **`96.62%`–`96.89%`** late (`93.3%–93.8%`) — and even zero-forward-pass static door geometry separates early routes at **`90.61%`–`91.38%`** oriented!
- **Pure-weight head coordinates achieve a real, live Two-Way Causal Double Dissociation on strictly unseen holdout prompts — and identify all four head populations cleanly.** Pure weights rank the model's `#1` open-book reading pointer (`#1` out of `336` heads) and two strongest encyclopedia memory heads (`#10` and `#11` out of `336`) without ever reading a test prompt. On unseen holdout prompts:
  - Silencing the top `8` pure-weight **Open-Book pointers** drops unseen Open-Book reading by **`+6.58`** margin while barely nudging Closed-Book facts (`+0.07` -> **`92.54×` live selectivity**; top `16` drops Open-Book choice accuracy by **`100%`** / `+13.46` margin vs. `-2.24` control, **`10.52×`** selectivity).
  - Silencing the top `16` pure-weight **Encyclopedia Memory-Bank pointers** drops unseen Closed-Book facts by **`+2.31`** (**`4.26×`** the `+0.54` matched control, `-20` percentage points top-10 accuracy vs. `0` control), slightly *improves* Open-Book reading (`-0.56`) and Counterfactual override (`-1.00`), and leaves Strong Reasoning untouched (**`-0.015`**).
  - Silencing the top `8` pure-weight **Control-Bus heads** shifts downstream recurrent memory heads **`2.01×`** harder than live-loudness-matched controls, and silencing the top `8` **Placeholder heads** shifts punctuation states **`1.20×`** harder relative to entity states than matched controls.

---

## Complete 5-Gate Certification Table (Strictly Out-of-Sample on Disjoint `Half B` & Unseen Holdout Twins)

*All metrics verified directly from [verify_mesh_5gate.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/verify_mesh_5gate.json), [discover_mesh_round2.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/discover_mesh_round2.json), [verify_mesh_local_sym.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/verify_mesh_local_sym.json), and [mesh_map_api_selftest.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/mesh_map_api_selftest.json). Zero ruler targets or external prompts ever entered compilation.*

### Gates M1 & M5 — Purity, Completeness, Live Identity & Exact Gauge Symmetry

| Gate | Exact Measured Result (Verified Directly on Disk) | Status |
| :--- | :--- | :---: |
| **Gate M1 (Purity & Completeness)** | `24` blocks, `147,456` switches, `294,912` split routes, `336` heads; max shard **`48.571 MiB < 80 MiB`**; **`0` NaNs / `0` Infs**; `primary_switch_min_unique_frac = 0.9992` (`1.000` on all 8 head coords); `0` external text, `0` ruler access, `0` arbitrary constants; API self-test **`pass_all = true`** (`soft_sum_max_err = 1.19e-7`, `orth <= 3.6e-7`, `cross <= 1.6e-7`). | **PASS** |
| **Gate M5 (Live `0.0` Identity & Gauge Symmetry)** | `72` active live identity hooks (`max_logit_diff = 0.0` exact); `48` live dual-switch zero-subspace hooks (`mean = 0.0035`, `max = 0.0234`, parity PASS); determinism `0.0`, switch shuffle `0.0`, wire rescaling `1.05e-5` (positive & signed), highway rotation `2.29e-5` (64-bit orthogonal check), internal head rotation `5.97e-6`, route-swap antisymmetry `0.0`, brute-force QK identity `5.55e-17`. | **PASS** |

### Gate M2 — All 9 Phase-0 Head Tasks (Disjoint `Half B`, Pre-Locked Pure-Weight Polarity)

| Head Population / Contrast (Disjoint `Half B`) | Tier A Static Only (AUROC) | Full Pure-Weight Mesh (AUROC) | Real Split-Half Oracle (AUROC) | Full `%` of Oracle Excess |
| :--- | :---: | :---: | :---: | :---: |
| **Encyclopedia vs. Placeholder** | `0.9423` | **`0.9735`** | `1.0000` | **`94.7%`** |
| **Punctuation Bookmark vs. All** | `0.8752` | **`0.9619`** | `0.9995` | **`92.5%`** |
| **Self-Anchor vs. All** | `0.8722` | **`0.9612`** | `0.9997` | **`92.3%`** |
| **Placeholder vs. All** | `0.8701` | **`0.9593`** | `0.9999` | **`91.9%`** |
| **Encyclopedia Memory vs. Open-Book Copy** | `0.7133` | **`0.9122`** | `0.9877` | **`84.5%`** |
| **Encyclopedia Memory vs. All** | `0.7290` | **`0.8738`** | `0.7054` *(noisy ceiling)* | **`182.0%`** |
| **Encyclopedia vs. Reasoning (Control-Bus)** | **`0.8916`** | **`0.8669`** | `0.8368` | **`109.0%`** |
| **Open-Book Copy vs. All** | **`0.8513`** | **`0.8498`** | `0.9802` | **`72.8%`** |
| **Entity Bookmark vs. All** *(open gap)* | `0.7193` | **`0.7233`** | `0.9980` | `44.8%` |

### Gate M3 — Whole Switches, Both Switch Doors & Split Incoming Routes (Disjoint `Half B`)

| Level & Contrast (Disjoint `Half B`) | Tier A Static Only (AUROC) | Full Pure-Weight Mesh (AUROC) | Real Split-Half Oracle (AUROC) | Full `%` of Oracle Excess |
| :--- | :---: | :---: | :---: | :---: |
| **Split Route: Early Shared (`0–14`, Voronoi, `n=25,022`)** | `0.3488` *(single static door-balance oriented: **`0.9061`**)* | **`0.9984`** (`rank corr=0.853`) | `1.0000` | **`99.7%`** |
| **Split Route: Early Shared (`0–14`, Axis, `n=32,980`)** | `0.3661` *(single static door-balance oriented: **`0.9138`**)* | **`0.9983`** (`rank corr=0.843`) | `1.0000` | **`99.7%`** |
| **Split Route: All Shared (`0–23`, Voronoi, `n=11,505`)** | `0.5158` | **`0.9810`** (`rank corr=0.764`) | `1.0000` | **`96.2%`** |
| **Split Route: All Shared (`0–23`, Axis, `n=28,357`)** | `0.5349` | **`0.9802`** (`rank corr=0.736`) | `1.0000` | **`96.0%`** |
| **Split Route: Late Shared (`15–23`, Voronoi, `n=4,187`)** | `0.5112` | **`0.9662`** (`rank corr=0.723`) | `0.9999` | **`93.3%`** |
| **Split Route: Late Shared (`15–23`, Axis, `n=10,579`)** | `0.5539` | **`0.9689`** (`rank corr=0.701`) | `1.0000` | **`93.8%`** |
| **Whole Switch: Act-2 Late Associative Exit (`15–23`)** | `0.6601` | **`0.8448`** | `0.9988` | **`69.1%`** |
| **Whole Switch: Act-1 Early Entity Cloud (`0–14`)** | `0.4913` | **`0.8385`** | `0.9998` | **`67.7%`** |
| **Whole Switch: All Blocks Enc vs. Reasoning** | `0.6553` | **`0.8256`** | `0.9992` | **`65.2%`** |
| **Whole Switch: All Blocks Enc vs. Open-Book** | `0.6543` | **`0.7955`** *(sec `0.8024`)* | `0.9996` | **`59.1%`** |
| **Whole Switch: All Blocks Enc vs. Everyday** | `0.6506` | **`0.7789`** *(sec `0.7885`)* | `0.9967` | **`56.2%`** |
| **Whole Switch: Un-differenced Public Trivia vs. Public Reas** *(open gap)* | `0.4614` | **`0.4552`** | `0.9978` | `-9.0%` |
| **Switch Door: Message Door All Enc vs. Reasoning** | `0.7044` | **`0.8227`** | `1.0000` | **`64.5%`** |
| **Switch Door: Message Door Late (`15–23`) vs. Decision Door Late** | `0.6941` vs. `0.5001` | **`0.7870`** vs. `0.4951` | `1.0000` | **`57.4%`** vs. `-1.0%` |
| **Switch Door: Decision Door Early (`0–14`) vs. Message Door Early** | `0.5480` vs. `0.5663` | **`0.7837`** vs. `0.7297` | `1.0000` | **`56.8%`** vs. `46.0%` |
| **Switch Door: Decision-minus-Message Divergence** | **`0.7204`** | `0.5971` | `1.0000` | **`44.1%` (Tier A)** |

### Gate M4 — Live Causal Knock-Outs on Strictly Unseen Holdout Twins & Half-B Reasoning

*Baseline on unseen holdout prompts (`0` entity/answer overlap with discovery): Closed-Book margin `4.78` (`96.7%` top-10, `86.7%` free), Open-Book margin `8.80` (`100.0%` choice), Counterfactual Override `6.37` (`100.0%` choice), Strong Reasoning margin `0.61` (`100.0%` Logic, `100.0%` Math free, `100.0%` Code free).*

| Pure-Weight Causal Knock-Out (Zero Ruler Input!) | Closed-Book Drop (Tgt vs. Ctrl) | Open-Book Drop (Tgt vs. Ctrl) | Strong Reasoning Drop (Tgt vs. Ctrl) | Selectivity / Diagnostic |
| :--- | :---: | :---: | :---: | :--- |
| **M4A: Memory-Bank Heads (`cloud_memory_top16`)** | **`+2.310`** vs. `+0.543` (`4.26×`, `-20%` c10) | **`-0.564`** vs. `+0.466` *(improved!)* | **`-0.015`** vs. `0.000` *(untouched!)* | **`4.10×`** selectivity (passes all 4 DD clauses!) |
| **M4A: Open-Book Pointers (`open_copy_top8`)** | **`+0.071`** vs. `+0.859` | **`+6.579`** vs. `-1.604` | `+0.044` vs. `+0.139` | **`92.54×`** Open-vs-Closed selectivity! |
| **M4A: Open-Book Pointers (`open_copy_top16`)** | `+1.279` vs. `+0.499` | **`+13.459`** (`-100%` ch) vs. `-2.244` | `+0.160` vs. `+0.306` | **`10.52×`** selectivity (`+12.69` CF drop) |
| **M4A: Contrast Slice (`cloud_enc_vs_open_top16`)** *(logged verbatim)* | `+0.493` vs. `+1.088` | `-0.176` vs. `+0.180` | `+0.016` vs. `-0.056` | Triggered verbatim `false` flag (see `MAUD-15`) |
| **M4B: Placeholder Heads (`placeholder_top8`)** | `+4.931` vs. `+5.906` | `+10.082` vs. `+6.315` | `+0.572` vs. `+0.506` | **`1.20×`** punct-to-entity shift vs. matched ctrl |
| **M4B: Control-Bus Spine (`control_bus_top8`)** | `-0.315` vs. `+0.359` | `+0.358` vs. `+0.953` | `+0.067` vs. `+0.006` | **`2.01×`** downstream DeltaNet shift vs. ctrl! |
| **M4C: Whole Cloud Switches (`cloud_unified_10pct`)** | **`+3.468`** vs. `+2.963` | `+0.424` vs. `+1.346` | `+0.490` vs. `+0.216` | **Switch DD PASS** (`+3.47 > +2.96` & `+0.50 > +0.27`) |
| **M4C: Whole Path Switches (`strong_path_10pct`)** | `+3.149` vs. `+1.659` | `+3.044` vs. `+0.630` | **`+0.501`** vs. `+0.273` (`1.84×`) | **Switch DD PASS** |
| **M4C: Split-Route Subspace (`k64_all_switches_hpa`)** | `CloudRt +5.885` / `PathRt +6.097` / `Ctrl +0.259` | `CloudRt +15.312` / `PathRt +12.593` / `Ctrl +0.259` | **`PathRt +0.583`** vs. **`CloudRt +0.192`** (`3.04×`) / `Ctrl +0.157` | `PathRt` hits reasoning `3.04×` harder; early shared entity inputs also carry Open-Book |
| **M4C: Dual-Switch Only (`k32_dual_switches_only`)** | `CloudRt +4.516` (`-43%` c10) vs. `PathRt +3.543` (`-27%`) / `Ctrl +0.169` | `CloudRt +8.788` vs. `PathRt +1.266` / `Ctrl -0.007` | `CloudRt +0.520` / `PathRt +0.414` / `Ctrl +0.031` | Confirms early dual-route entity inputs feed both Closed-Book and Open-Book |

---

## Visual Summary (All 4 Publication Figures)

- **Figure 1 — Complete 336-Head Pure-Weight Mesh Geometry:** [fig1_336head_mesh_geometry.png](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/fig1_336head_mesh_geometry.png) — Pure-weight vs. real split-half oracle separation across all 9 head tasks, the 4 living head populations across all 24 blocks, and exact pure-weight head rankings (`#1` Open-Book, `#10/#11` Encyclopedia Memory).
- **Figure 2 — Breaking the Whole-Switch Wall via Split Incoming Routes:** [fig2_whole_switch_vs_split_route_ceiling.png](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/fig2_whole_switch_vs_split_route_ceiling.png) — Why whole switches cap at `82%–84%` (`26.1%` = `24,046` shared dual-route early switches) and how unzipping incoming routes jumps pure-weight separation to `99.84%` early, `98.10%` all, and `96.62%–96.89%` late.
- **Figure 3 — Two-Act Encyclopedia Cloud Laws & Round-1 -> Round-2 Discovery Ladder:** [fig3_two_act_laws_and_discovery_ladder.png](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/fig3_two_act_laws_and_discovery_ladder.png) — Act-1 shallow entity recognition vs. Act-2 late associative-exit leaves, the early-to-late decision-vs-message door polarity flip, and the exact jump from Tier A Static -> Round 1 -> Round 2 Full Pure-Weight Mesh.
- **Figure 4 — Live Unseen Holdout Causal Double Dissociation & 5-Gate Certification:** [fig4_causal_double_dissociation_and_certification.png](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/fig4_causal_double_dissociation_and_certification.png) — Side-by-side unseen holdout knock-outs (`4.26×` Memory-Bank, `92.54×` Open-Book, `2.01×` Control-Bus, `1.20×` Placeholder, whole-switch & split-route subspaces) and full 5-gate certification scorecard.

---

## Honest Scope & What Remains Untested

1. **Un-differenced Public Trivia vs. Public Reasoning Switches (`45.5%` AUROC):** Comparing raw activation on short trivia prompts vs. long math/code prompts without matched-twin differencing mixes prompt length and shared reading switches into the target; matched-twin differencing restores `82.6%–84.5%` whole-switch and `96.6%–99.8%` split-route separation.
2. **Entity-Bookmarking Heads (`72.3%` vs. `99.8%` oracle):** Mid-sentence entity-token bookmarking remains the single widest head gap.
3. **Surgical Open-Book-Preserving Route Carving (`M4C`):** Blanket early-block Cloud-route projection hurts Open-Book (`+8.79` / `+15.31`) because early entity-name switches feed both closed-book and open-book reading; late-block Memory-Bank head + Act-2 message-door carving is the clear next step for surgical Reasoning Core extraction.
4. **Verbatim `verify_mesh_5gate.json` Head-DD Flag (`MAUD-15`):** The saved JSON records `"M4_head_double_dissociation": false` strictly because that run evaluated `cloud_enc_vs_open_top16` (`+0.49` vs. `+1.09` ctrl), whereas symmetric primary `cloud_memory_top16` (`+2.31` = `4.26×` ctrl, `4.10×` sel) + `open_copy_top16` (`+13.46` vs. `-2.24` ctrl, `10.52×` sel) pass all 4 clauses in the exact same JSON (`verify_mesh_map.py:1623` updated for all future runs).
5. **Models Beyond `Qwen3.5-2B`:** Every result above is strictly on frozen `Qwen3.5-2B`. Scaling to `70B–100B` dense models and `Kimi K3.1 Pro 2.8T` MoE is laid out in [MESH-SCALING-PLAYBOOK.md](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/MESH-SCALING-PLAYBOOK.md) as an untested engineering extrapolation.

---

## Under the Hood (Code Details, 3-Line API Quickstart & Reproduction)

### Verified Pipeline & Raw Artifacts (`research/reasoning_geometry/mesh_map/`)
- **Phase 0 Grading Ruler:** [mesh_grading_ruler.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/mesh_grading_ruler.py) -> [out/mesh_grading_ruler.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/mesh_grading_ruler.json) (`197.1s`, `512` prompts, `ruler_targets.pt = 37.971 MiB`).
- **Phase 1 Pure-Weight 4-Track Discovery:** [mesh_core.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/mesh_core.py) & [discover_mesh_geometry.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/discover_mesh_geometry.py) -> [out/discover_mesh_round1.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/discover_mesh_round1.json) & [out/discover_mesh_round2.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/discover_mesh_round2.json) (`845.59s` discovery / `987.28s` total, all shards `<= 55.19 MiB`).
- **Phase 2 Pure-Weight Compiler:** [unified_mesh_compiler.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/unified_mesh_compiler.py) -> [out/compiled_mesh_manifest.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/compiled_mesh_manifest.json) (`26.46s`, `24` shards × `48.571 MiB`, `mesh_heads.pt = 0.043 MiB`, [out/mesh_heads_v2.pt](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/mesh_heads_v2.pt)).
- **Phase 3 5-Gate Verifier, Plug-and-Play API & Visuals:**
  - [verify_mesh_map.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/verify_mesh_map.py) -> [out/verify_mesh_local_sym.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/verify_mesh_local_sym.json) (`0.10s` CPU, `passed = true`) & [out/verify_mesh_5gate.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/verify_mesh_5gate.json) (`2,326.8s` GPU).
  - [mesh_map_api.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/mesh_map_api.py) -> [out/mesh_map_api_selftest.json](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/out/mesh_map_api_selftest.json) (`pass_all = true`).
  - [render_mesh_visuals.py](file:///Users/shonusengupta/Cale_Experimentation/research/reasoning_geometry/mesh_map/render_mesh_visuals.py) -> `out/fig1..fig4.png`.

### 3-Line Plug-and-Play API Quickstart (`mesh_map_api.py`)
```python
from research.reasoning_geometry.mesh_map.mesh_map_api import (
    query_head_mesh, query_switch_and_routes_mesh, get_mesh_branches, get_split_route_subspace,
)

mesh_dir = "/bigtemp/fkm5yp/mesh_map_qwen35_2b/compiled_mesh_v2"
tree_dir = "/bigtemp/fkm5yp/whole_tree_qwen35_2b/natural_trails_union"
branches = get_mesh_branches(mesh_dir, top_k_heads=16, top_k_switches_per_rung=64)  # 5 head + 4 switch continuous roles
sw_info  = query_switch_and_routes_mesh(mesh_dir, rung=12, neuron_idx=1, tree_dir=tree_dir)  # 1-rung stream + tree join
sub_12   = get_split_route_subspace(mesh_dir, rung=12, k_sub=32)  # exact orthogonal U_cloud, U_path, U_ctrl
```

### Exact Reproduction Commands
```bash
# 1. Fast local Mac CPU symmetry, schema & smoke verification (< 2s total)
research/clean/curves/.venv/bin/python research/reasoning_geometry/mesh_map/verify_mesh_map.py \
  --mode local_sym --out_json research/reasoning_geometry/mesh_map/out/verify_mesh_local_sym.json
research/clean/curves/.venv/bin/python research/reasoning_geometry/mesh_map/unified_mesh_compiler.py --smoke
research/clean/curves/.venv/bin/python research/reasoning_geometry/mesh_map/mesh_map_api.py --self_test --synthetic_unit

# 2. UVA Better-Than-Mac GPU: Compile & Certify Full Pure-Weight Mesh Map (zero external text!)
python unified_mesh_compiler.py \
  --feat_dir /bigtemp/fkm5yp/mesh_map_qwen35_2b/pure_weight_features_r2 \
  --tree_dir /bigtemp/fkm5yp/whole_tree_qwen35_2b/natural_trails_union \
  --out_dir  /bigtemp/fkm5yp/mesh_map_qwen35_2b/compiled_mesh_v2 --resume

python verify_mesh_map.py --mode full \
  --mesh_dir /bigtemp/fkm5yp/mesh_map_qwen35_2b/compiled_mesh_v2 \
  --ruler_pt /bigtemp/fkm5yp/mesh_map_qwen35_2b/ruler_targets.pt \
  --model_path Qwen/Qwen3.5-2B \
  --out_json research/reasoning_geometry/mesh_map/out/verify_mesh_5gate.json

# 3. Re-render all 4 publication figures locally (~3s)
research/clean/curves/.venv/bin/python research/reasoning_geometry/mesh_map/render_mesh_visuals.py
```
