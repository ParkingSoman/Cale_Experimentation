# Kimi K3.1 Pro (`2.78T`) — Master Diverse Probe Atlas Report

> **Status:** **COMPLETE (`\$0` cloud spend, `100%` real frozen `2.78T` `moonshotai/Kimi-K3.1-Pro` weights, all `93 / 93` layers, all `1,800 / 1,800` prompts, `0` errors or invalid numbers!)**  
> **Scope Boundary:** Every number below was measured directly on untouched `Kimi K3.1 Pro` across all `93` layers (`82,432` routed experts, `8,928` attention heads, `565,248` always-on shared-expert switches + `33,792` Layer-0 dense switches) over `153,879` valid tokens across `9` capability rings and `38` fine-grained sub-categories (`40% Half A` / `40% Half B` / `20% Sealed Holdout`). Live end-to-end evaluation of newly carved cores on the `Sealed Holdout` remains **untested** and is now unlocked without ever re-running untouched probes on the `2.78T` giant.

---

## Core Takeaway (Plain English)

1. **We now own a permanent, once-and-for-all ground-truth map of real `2.78T` Kimi K3.1 Pro — saved locally (`17` files, `271 MiB`) so any new tree-mapping, mesh-mapping, clustering, or core-slicing idea runs in under `1 second` on your Mac:**
   - Every single one of the `93` layers finished with **`0` invalid numbers (`0` NaNs/Infs)** across all **`1,800` prompts** (`720` Discovery Half A, `720` Blind Audit Half B, `360` Sealed Holdout — zero duplicates, zero shared entities across splits, all `100` counterfactual-vs-trivia twins split-aligned).
   - Every local file is strictly under `40 MiB` (largest `32.75 MiB`), including per-prompt expert routing, per-prompt attention head activity, all `91 / 91` layer-to-layer expert handoff graphs, same-layer co-firing graphs, resting-balance repair vectors, the full untouched `2.78T` baseline scorecard, and the final pre-word-picker hidden states (`24.83 MiB`) — plus `9` stratified replay checkpoints (`7.0 GB`) saved on UVA `/bigtemp` for 2-second single-layer carving tests.
2. **Split-half reliability is rock-solid (`0.954 – 1.000`) across all `9` rings and all `3` organs — zero overfitting:**
   - **Attention heads (`8,928`):** **`0.997 – 1.000`** agreement between Half A and Half B across every ring.
   - **Always-on shared switches (`565,248`):** **`0.966 – 1.000`** agreement between Half A and Half B across every ring.
   - **Routed experts (`82,432`):** **`0.954 – 0.9999`** top-specialist agreement from Half A to blind Half B across all `9` rings, and **`0.9551`** agreement on the Reasoning-vs-Trivia+Craft preference ranking across all `82,432` experts.
   - **Ring structure confirmed at 6× larger scale:** Abstract Logic, Math, Code Tracing, and Tool Calling form a coherent reasoning cluster (`+0.15` to `+0.29` cross-ring agreement, `0` to `-0.06` with Encyclopedia Trivia), while Memorized Coding Craft (`Ring 3`) clusters directly with Encyclopedia Trivia (`Ring 4`, `+0.265`).
3. **Biggest practical discovery from testing all `1,800` diverse prompts (including Multilingual, Tools, Code Tracing & Long-Context):**
   - **Answer-step thinking stays compact:** Across Reasoning (`Ring 1 + Ring 2`), `80%` of answer-step routing weight fits in **`43.8` experts/layer** (`190.2B` total / `~95 GiB` 4-bit), narrowing **`46%`** from Early layers (`59.9`) to Late layers (`32.5`); `95%` fits in **`96.6` experts/layer** (`350.5B` / `~175 GiB` 4-bit).
   - **Naive frequency cutting DOES NOT wipe out trivia on full diverse prompts — contrastive / tree-mesh carving DOES:** When reading all `153,879` tokens across all capabilities, keeping the top `250/896` most-frequent reasoning experts still retains `70.0%` of Trivia+Craft weight (only `+8.1` percentage points separation). Switching to a simple contrastive score immediately opens a **`+39.8` to `+43.8` percentage-point gap** on blind Half B (`69.4%` Reasoning vs. `29.6%` Trivia+Craft, or `60.2%` vs. `16.4%`), tested locally in `0.80 seconds`!

---

## Key Verified Scorecards

### 1. Untouched `2.78T` Baseline Scorecard (`1,800` Prompts, All 9 Rings)

| Capability Ring (`200` prompts each: `80 A / 80 B / 40 Holdout`) | Top-1 Match (All) | Top-1 Match (Holdout) | Avg Right-Answer Prob (All) | Avg Margin (All) | Split-Half Expert Top-10% Agreement (`A -> B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ring 1A: Pure Abstract Reasoning** | `57.0%` | `60.0%` | **`59.5%`** | `+1.39` | **`0.9981`** |
| **Ring 1B: Open-Book & Counterfactual Twins** | **`80.0%`** | **`82.5%`** | `43.9%` | `+1.89` | **`0.9981`** |
| **Ring 1C: Tool Calling, JSON & Multi-Turn** | `34.5%` | `30.0%` | `23.0%` | `+0.15` | **`0.9995`** |
| **Ring 2A: Math & Algorithmic CoT** | `8.5%` *(space-first)* | `35.0%` | **`71.9%`** | **`+2.99`** | **`0.9540`** |
| **Ring 2B: Code Tracing (Py/JS/C++/Rust)** | `0.0%` *(prose/space)* | `0.0%` | `26.8%` | `-0.03` | **`0.9998`** |
| **Ring 3: Memorized Coding Craft (CLI/APIs)** | `40.5%` | `45.0%` | `36.6%` | `+0.71` | **`0.9985`** |
| **Ring 4: Closed-Book Encyclopedia Twins** | **`71.0%`** | **`72.5%`** | `38.2%` | `+1.13` | **`0.9983`** |
| **Ring 5: Multilingual (5 Families, Reas + Trivia)** | **`63.5%`** | `60.0%` | `35.3%` | `+1.29` | **`0.9990`** |
| **Ring 6: Everyday Chat & Long-Context (`512–1,536`)** | **`77.5%`** | **`75.0%`** | `41.7%` | `+1.18` | **`0.9999`** |

*(Note: Just like Sprint 1, Kimi's tokenizer outputs a standalone leading space `' '` before digits on `"Final integer:"` math prompts and often starts with `"Respond"` or markdown backticks on code/CLI prompts — so average target probability (`71.9%` on Math, `+2.99` margin) and our saved top-16 output distributions are the exact clean grading ruler for comparing future carved cores against the untouched `2.78T` giant.)*

### 2. Master Natural Reasoning Core Size Envelope (Selected on Half A -> Blindly Measured on Half B)

| Slice & Mode (Untouched `57.0B` Spine + Kept Experts across `92` Layers) | Avg Experts / Layer (of `896`) | Early (`L1–30`) / Mid (`L31–61`) / Late (`L62–92`) | Total Params (`Est. 4-Bit`) | Blind Half-B Target Weight | Blind Half-B Trivia Weight | Blind Half-B Craft Weight |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ring 1+2 Answer-Step (`80%` weight)** | **`43.8`** | `59.9 / 39.6 / 32.5` | `190.2B` (`~95 GiB`) | `79.6%` | `73.3%` | `75.5%` |
| **Ring 1+2 Answer-Step (`90%` weight)** | **`70.8`** | `95.7 / 63.2 / 54.4` | `272.3B` (`~136 GiB`) | `89.1%` | `80.5%` | `82.2%` |
| **Ring 1+2 Answer-Step (`95%` weight)** | **`96.6`** | `126.7 / 85.9 / 78.1` | `350.5B` (`~175 GiB`) | `93.9%` | `84.7%` | `86.0%` |
| **Ring 1+2 Answer-Step (`99%` weight)** | `144.2` | `176.3 / 126.7 / 130.7` | `495.2B` (`~248 GiB`) | `97.8%` | `90.3%` | `90.4%` |
| **Ring 1+2+Multi+Chat Answer-Step (`80%`)** | **`50.5`** | `66.0 / 43.9 / 42.3` | `210.6B` (`~105 GiB`) | `79.9%` | `77.8%` | `78.7%` |
| **Ring 1+2+Multi+Chat Answer-Step (`95%`)** | `131.1` | `161.1 / 114.4 / 118.9` | `455.4B` (`~228 GiB`) | `94.4%` | `90.6%` | `89.8%` |
| **Ring 1+2 All-Tokens (`80%` weight)** | `261.6` | `344.3 / 225.5 / 217.7` | `852.0B` (`~426 GiB`) | `79.4%` | `72.1%` | `69.3%` |
| **Ring 1+2+Multi+Chat All-Tokens (`80%`)** | `310.6` | `370.3 / 260.8 / 302.6` | `1,000.7B` (`~500 GiB`) | `79.8%` | `71.3%` | `68.1%` |
| **Contrastive Ring 1+2 vs Trivia+Craft (`250/layer`, `0.5` penalty)** | `250.0` | uniform (`~817B` / `~408 GiB`) | `816.8B` (`~408 GiB`) | **`69.4%`** | **`29.6%`** *(Trivia+Craft)* | **`+39.8pp` gap!** |
| **Contrastive Ring 1+2 vs Trivia+Craft (`250/layer`, `1.0` penalty)** | `250.0` | uniform (`~817B` / `~408 GiB`) | `816.8B` (`~408 GiB`) | **`60.2%`** | **`16.4%`** *(Trivia+Craft)* | **`+43.8pp` gap!** |

### 3. Attention Head Mechanics Exposed by Long-Context (`512–1,536` tokens)
- **Full-attention layers (`24 × 96 = 2,304` heads):** **`1,058`** heads place `> 50%` of their attention on position 0 (placeholder/sink heads), and all `2,304` heads cleanly record exact long-range (`> 64`-token), self, previous-token, and entropy profiles.
- **Recurrent memory layers (`69 × 96 = 6,624` heads):** **`2,696`** long-memory state-holding heads (retention `> 0.90`) separate cleanly from **`41`** ultra-fast local heads (retention `< 0.50`).

---

## Under the Hood (Code Details, Local Files & Cluster Assets)

### Code & Reports (Committed on Branch `feat/kimi-master-probe-atlas`)
- **Suite Builder (`1,800` prompts, `9` rings, `38` subfamilies, strict `40/40/20` anti-leakage validator):** [master_probe_suite.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/master_probe_suite.py)
- **Opt-In Stats & Energy Hooks (`0.0` exact diff vs untouched engine):** [kimi_layer_engine.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/kimi_layer_engine.py)
- **Resumable 93-Layer Single-Pass Telemetry Engine (`TF32=False`, native `bf16`, local NVMe contiguous per-block memmaps, `SubprocessShardPrefetcher`):** [run_master_probe_atlas.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/run_master_probe_atlas.py)
- **Committed JSON Summaries & Scorecards:**
  - [master_probe_atlas_summary.json](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/master_probe_atlas_v1/master_probe_atlas_summary.json) (`33 KiB`)
  - [master_probe_suite.json](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/master_probe_atlas_v1/master_probe_suite.json) (`1.38 MiB`)
  - [untouched_baseline_scorecard.json](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/master_probe_atlas_v1/untouched_baseline_scorecard.json) (`0.77 MiB`)

### Local Binary Ledgers (`research/kimi_k31_lab/out/master_probe_atlas_v1/`, `271.03 MiB` total — gitignored via `*.npz`/`*.pt`, all `< 33 MiB` each!)
- **Experts (`82,432`):** `expert_prompts_ans.npz` (`11.44 MiB`), `expert_prompts_all.npz` (`18.20 MiB`), `expert_cat_agg.npz` (`18.76 MiB`), `expert_sub_w.npz` (`12.02 MiB`), `expert_sub_e.npz` (`12.06 MiB`), `expert_graphs.npz` (`28.42 MiB` — all `92` within-layer co-firing graphs + all `91 / 91` cross-layer transition graphs!).
- **Attention Heads (`8,928`):** `head_prompts_ans.npz` (`27.91 MiB`), `head_prompts_all_and_agg.npz` (`32.75 MiB`), `head_mechanics_and_dc.npz` (`16.89 MiB` — exact `head_pre_mean` `[93, 96, 128]` `fp32` per-split & overall + DSA/KDA mechanics).
- **Shared & L0 Dense Switches (`565,248 + 33,792`):** `shared_switches_all.npz` (`25.59 MiB`), `shared_switches_fin.npz` (`26.67 MiB`), `shared_switches_dc.npz` (`13.23 MiB` — exact `shared_act_mean`, `routed_lat_mean`, `l0_dense_act_mean` `fp32`).
- **Pre-Word-Picker Hidden States & Top-16 Output Distributions:** `h_final_all_prompts.pt` (`24.83 MiB`, `[1800, 7168]` `fp16`), `baseline_top16_logits.npz` (`0.07 MiB`, `[1800, 16]`).

### Persistent UVA `/bigtemp` Assets (`/bigtemp/fkm5yp/kimi_k31_lab/master_probe_atlas_v1/`)
- `replay_inputs/layer_{000,004,012,024,044,062,076,091,092}_inputs.pt` (`792 MiB` each = `7.0 GiB` total, stratified `360`-prompt subset + `replay_manifest.json`)
- `resting_balance_dc_full.pt` (`130 MiB`, full `[93, 96, 7168]` `fp16` `head_out_dc_fp16` + exact `fp32` means)
- `layer_telem/layer_{000..092}_telem.pt` (`93` atomic per-layer checkpoints)
- UVA Slurm provenance: `7102941` (`L00–L01`, `lynx02` A4500, `9m 18s`, `exit 0`), `7103449` (`L02–L91`, `lynx02` A4500, `8h 15m`, atomic sync at `L89`), `7115057` (`L90–L92`, `affogato13` RTX 4000 Ada, `67.7m`, `L92 sync=1`), `7115181` (final readout + verification + packing, `affogato13`, `6m 31s`, `exit 0`).
