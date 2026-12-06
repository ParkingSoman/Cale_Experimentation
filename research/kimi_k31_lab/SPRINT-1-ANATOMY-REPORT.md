# Kimi K3.1 Pro (`2.8T`) — Sprint-1 Self-Carving Anatomy Report

> **Status:** **SPRINT-1 COMPLETE (`0` cloud spend, `100%` real `2.78T` `moonshotai/Kimi-K3.1-Pro` weights, all `93` layers verified on `1×` UVA GPU!)**  
> **Scope Boundary:** Every number below was measured directly on frozen `Kimi K3.1 Pro` across all `93` layers (`8,928` attention heads, `82,432` routed experts, `565,248` always-on shared-expert switches) on our `288`-prompt 4-Ring Nested Onion Suite (`Half A` vs. `Half B` strictly disjoint) plus a `5`-prompt OpenRouter setup check. Selective expert carving (`K > 0`) and spine-carving are **untested** and gated on these findings for Sprint 2.

---

## Core Takeaway (Plain English)

1. **We broke the `2.8T` iteration wall on a single `16 GB` GPU (`\$0` cloud spend):** Using surgical HTTP-Range downloads (`106 GB` permanent Always-On Spine, rolling 1-layer expert streaming onto local NVMe, zero `1.56 TB` mirror), we ran **all `93` exact layers of real `2.78T` `Kimi K3.1 Pro`** (`69` recurrent Delta layers + `24` sparse full-attention layers + 12-layer block-skipping connections + `SiTU` switches + narrow-doorway Latent MoE + exact 4-bit expert unpacking), verified live next-token parity (`"The capital city of France is"` -> **`" Paris"` at `76.2%` probability**, `89.6%` Open-Book, `85.4%` Trivia, `79.2%` Coding Craft, `67.5%` exact next-token probability on Math), and saved a **24-layer replay cache** on `/bigtemp` for rapid Sprint-2 experiments.
2. **Your "4-Ring Nested Onion" hypothesis is TRUE across all `93` layers and all `3` organs — Memorized Coding Craft (`Ring 3`) clusters with Encyclopedia Trivia (`Ring 4`) and separates cleanly from Pure Abstract Reasoning (`Ring 1A`) and Math (`Ring 2`)!**
   - Across **all `82,432` routed experts** (all tokens, Half A vs. Half B, `0.95–0.99` reliability):
     - **Pure Abstract Reasoning vs. Encyclopedia Trivia:** **`-0.647`** (opposite experts — sharpening from `-0.587` Early -> `-0.667` Mid -> **`-0.686` Late**!).
     - **Pure Abstract Reasoning vs. Memorized Coding Craft:** **`-0.452`** (`-0.525` in Mid layers!).
     - **Open-Book Reading vs. Memorized Coding Craft:** **`-0.418`** (`-0.507` in Late layers!).
     - **Memorized Coding Craft vs. Encyclopedia Trivia:** **`+0.302` to `+0.380`** (same knowledge neighborhood!).
   - **Live `57.1B` Spine-Only confirmation (`97.95%` of the model — all `82,432` routed experts — ripped out cold with zero repair):**
     - Memorized Coding Craft collapses **`175×` harder** than Pure Abstract Reasoning and **`750×` harder** than Math (`0.025%` average probability on the right answer vs. `4.3%` Abstract and `18.6%` Math!), while Encyclopedia Trivia collapses **`27×–118×` harder** (`0.16%`).
3. **The honest MoE Collapse verdict — MoE does NOT disappear cold, it splits cleanly into TWO regimes (Tiny Core on Thinking vs. Wide Subword Router on Early Reading):**
   - **You cannot drop all `896` routed experts cold (`57.1B` Spine-Only):** Top-1 accuracy drops to `0%–17%` because the Always-On Shared Experts (`12.2B`, `46%–54%` of MLP output) and the `16` active Routed Experts (`48.6B` active) write into **nearly perpendicular directions (`0.09` overlap)**.
   - **On the answer-predicting thinking step (`92` MoE layers):** **`90.2%` of all `82,432` expert slots NEVER fire once** on Ring 1 (Abstract + Open-Book)! Across Ring 1A + Ring 1B + Math combined:
     - **`80%` of weight** fits in **`23.4` experts/layer** (`2.6%` of `896` -> **`128B` total / `~64 GB` 4-bit** with untouched `57B` spine).
     - **`95%` of weight** fits in **`49.0` experts/layer** (`5.5%` -> **`206B` total / `~102 GB` 4-bit**).
     - **`100.0%` zero-miss coverage** fits in **`100.5` experts/layer** (`11.2%` -> **`362B` total / `~180 GB` 4-bit**).
   - **Across all prompt words (reading every input token):** Early Layers `1..30` act like a wide **subword/token router** (`264` experts/layer for `80%` of Ring 1+Math), then **narrow by `41%` in Mid/Late Layers `31..92`** (`155–174` experts/layer for `80%`!).
4. **Pure-Weight Structural Discoveries Across All `93` Layers (Zero Forward Passes!) — Plus One Honest Gap:**
   - **Exact `100.0%` Depth Separation of Word-Pinned Experts:** Input-word-pinned experts live **`1,882` Early / `0` Mid / `0` Late**; output-word-pinned experts live **`0` Early / `850` Mid / `5,507` Late (`86.6%`)**!
   - **Layer 12 Is the Master Control-Bus Hub:** Out of all `8,928` heads, **`60` of all `78` narrow-beam heads (`77%`)** sit on **Layer 12** (the first 12-layer block boundary!), while **`92.8%` (`415 / 447`) of output-sharp Memory-Bank heads** live in Late Layers `62..92`.
   - **Even the `12.2B` Always-On Shared Experts contain Late Output-Word Pockets:** **`88.6%` (`25,032 / 28,263`)** of their sharpest output-word switches live in Late Layers `62..92`.
   - **Honest Gap (Important for Sprint 2!):** Simple static frozen router weights alone (Stage 1 `0` forward passes) only predict live Trivia-vs-Abstract experts at **`0.55–0.58` AUROC** (vs. **`0.966`** split-half ceiling!). That proves **static router-row weights alone are NOT enough** on a 896-expert Latent MoE — we need **zero-text Natural Trails (or micro-expert weight geometry inside the `w1/w2/w3` banks)** to separate experts purely without prompts, just like our `Qwen3.5-2B` jump from Tier-A Static (`0.50–0.65`) to Full Natural-Trail Mesh (`0.97–0.998`)!

---

## Key Verified Scorecards

### 1. Untouched `2.78T` vs. `57.1B` Spine-Only (`0 / 896` Routed Experts Deleted Cold)

| 4-Ring Suite (`48` prompts each) | Untouched `2.78T` Top-1 Acc | Untouched `2.78T` Avg Right-Answer Prob | `57.1B` Spine-Only (`0/896`) Top-1 Acc | `57.1B` Spine-Only Avg Right-Answer Prob | Spine Survival Ratio vs. Coding Craft |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ring 2: Math** | *(space-first tok)* | **`67.5%`** (`logp -0.39`) | `0.0%` | **`18.6%`** (`logp -1.68`) | **`750×`** |
| **Ring 1A: Pure Abstract Reasoning** | `45.8%` *(space-first on ops)* | **`38.2%`** (`logp -0.96`) | **`16.7%`** | **`4.3%`** (`logp -3.14`) | **`175×`** |
| **Ring 1B: Open-Book & Counterfactual** | **`89.6%`** | **`35.2%`** (`logp -1.04`) | **`8.3%`** | **`1.3%`** (`logp -4.36`) | **`51×`** |
| **Ring 4: Closed-Book Trivia** | **`85.4%`** | **`38.3%`** (`logp -0.96`) | `2.1%` | **`0.16%`** (`logp -6.45`) | `6.4×` |
| **Ring 3: Memorized Coding Craft** | **`79.2%`** | **`32.6%`** (`logp -1.12`) | `0.0%` | **`0.025%`** (`logp -8.30`) | `1.0×` *(wiped out!)* |
| **Control: Everyday Grammar** | `66.7%` | `16.0%` (`logp -1.83`) | `0.0%` | `0.13%` (`logp -6.64`) | `5.3×` |

*(Note on `Ring 2 Math` & `Ring 1A` invented-op `top1_prefix_acc`: Kimi's tokenizer predicts a standalone leading-space token `' '` before numeric digits on `"Output only the integer:"` prompts, which triggered our whitespace-trim filter while placing **`67.5%` probability directly on the exact right integer token**.)*

### 2. Natural Self-Carving Parameter Envelope (Implied Directly by Kimi's Own Routing)

| Natural Routing Slice (Untouched `57.0B` Spine + Kept Experts across `92` Layers) | Avg Experts / Layer (of `896`) | Routed Params | Total Params (`%` of `2.78T`) | Est. 4-Bit Size |
| :--- | :---: | :---: | :---: | :---: |
| **Always-On Spine Only (Extreme Lower Bound — tested live)** | `0.0` | `0.0B` | `57.0B` (`2.05%`) | `~28.5 GiB` |
| **Answer-Step Ring 1 + Math (`80%` weight)** | `23.4` | `71.1B` | `128.1B` (`4.61%`) | `~63.7 GiB` |
| **Answer-Step Ring 1 + Math (`95%` weight)** | `49.0` | `148.9B` | `205.9B` (`7.41%`) | `~102.2 GiB` |
| **Answer-Step Ring 1 + Math (`100.0%` ZERO-MISS)** | `100.5` | `305.4B` | `362.4B` (`13.04%`) | `~179.6 GiB` |
| **All-Tokens Ring 1 + Math (`80%` weight — `264` Early / `155` Mid / `174` Late)** | `192.0` | `583.4B` | `640.4B` (`23.04%`) | `~317.1 GiB` |
| **Untouched Full `Kimi K3.1 Pro`** | `896.0` | `2,722.7B` | `2,779.7B` (`100%`) | `~1,375 GiB` |

---

## Visual Summary (All 4 Verified Figures)

- **Figure 0 — Complete 93-Layer Pure-Weight Structural Atlas:** [fig0_93layer_pure_weight_atlas.png](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/fig0_93layer_pure_weight_atlas.png)
- **Figure 1 — Always-On Spine Power Split & MoE Concentration by Ring:** [fig1_moe_collapse_and_energy.png](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/fig1_moe_collapse_and_energy.png)
- **Figure 2 — The 4-Ring Nested Onion Test (Routed Experts vs. Attention Heads vs. Shared Switches):** [fig2_four_ring_onion_heatmaps.png](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/fig2_four_ring_onion_heatmaps.png)
- **Figure 3 — 92-Layer Depth Anatomy & Zero-Text Pure-Weight Out-of-Sample Grading:** [fig3_depth_and_pure_weight_map.png](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/fig3_depth_and_pure_weight_map.png)

---

## What Sprint 1 Unlocks Next (Gated Sprint-2 Options)

Because we now have the **100% real anatomy of all `93` layers**, **24 saved layer-input replay checkpoints** (`~2.3 GB` on `/bigtemp`), and the **permanent `106 GB` Always-On Spine**, three super-clear Sprint-2 directions open up:

1. **Direction A — Test True `100.0%` Lossless Expert Self-Carving in 2-Second Replay (Depth-Adaptive!):** Because Early Layers `1..30` act like a wide subword router (`264` experts for `80%`) while Mid/Late layers (`31..92`) narrow sharply (`155` all-tokens / `23–49` answer-step), test keeping **depth-adaptive expert pools** (plus **merging top-firing reasoning experts directly into the Always-On Shared Experts** or testing steady-state bias repair!) on our 24 saved replay layers in minutes — letting the model show us its *exact* `100.0%`-lossless curve!
2. **Direction B — Upgrade Zero-Text Expert Discovery from Tier-A Static (`0.58`) to Full Natural-Trail / Micro-Weight Mesh:** Since Stage-1 proved static router rows alone hit `0.58` AUROC (unlike `0.966` split-half ceiling), run zero-text **Natural Trails** + **per-expert `w1/w2/w3` micro-weight door geometry** on probe layers to separate Reasoning vs. Coding/Trivia experts cleanly with ZERO prompts!
3. **Direction C — Carve Inside the `57.1B` Always-On Spine (`36.1B` Attention + `12.2B` Shared Experts):** Now that we know **Layer 12** is the Master Control-Bus Hub (`60/78` narrow heads!) and **Late Layers `62..92`** hold **`92.8%` of output-sharp Memory-Bank heads** and **`88.6%` of output-sharp Shared-Expert switches**, test physically slicing late Memory-Bank heads & switches while strictly shielding Layer 12's Control-Bus spine!

---

## Under the Hood (Code Details, Raw Artifacts & Reproduction)

### Verified Code & Local Raw Artifacts (`research/kimi_k31_lab/`)
- **MXFP4 Exact Unpacker (`0.0` err vs brute-force):** [mxfp4_ops.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/mxfp4_ops.py)
- **Surgical HTTP-Range Spine & Rolling Expert Fetcher:** [hf_range_fetcher.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/hf_range_fetcher.py)
- **Exact Standalone Single-Layer Kimi K3.1 Pro Engine (`0.0` det, `AttnRes` + `KDA` + `Gated DSA` + `SiTU` + `LatentMoE`):** [kimi_layer_engine.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/kimi_layer_engine.py)
- **Stage-0 OpenRouter & 93-Layer Parity Verifier:** [stage0_parity_check.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/stage0_parity_check.py) -> [out/openrouter_5prompt_ref.json](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/openrouter_5prompt_ref.json) & [out/stage0_fast_trivia.json](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/stage0_fast_trivia.json)
- **Stage-1 Pure-Weight 93-Layer Spine + Router X-Ray & Local Atlas:** [stage1_static_spine_xray.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/stage1_static_spine_xray.py) & [compile_kimi_carved_map.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/compile_kimi_carved_map.py) -> [out/stage1_static_spine_xray.json](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/stage1_static_spine_xray.json) & [out/kimi_93layer_carved_atlas.json](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/kimi_93layer_carved_atlas.json)
- **Stage-2 `288`-Prompt 4-Ring Nested Onion Suite & 93-Layer Anatomy Audit:** [four_ring_probe_suite.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/four_ring_probe_suite.py) & [stage2_four_ring_anatomy_audit.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/stage2_four_ring_anatomy_audit.py) -> [out/stage2_four_ring_anatomy.json](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/out/stage2_four_ring_anatomy.json) (`4h 17m`, `RTX 5080`, `bf16`, `TF32=False`, `exit_code=0`)
- **Parallel Live `57.1B` Spine-Only (`0/896` Experts) Evaluator:** [spine_only_57b_eval.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/spine_only_57b_eval.py) (`affogato13`, `RTX 4000 Ada`, `1,211.7s` for all `93` layers `scale=1.0`)
- **Visual Renderer:** [render_sprint1_visuals.py](file:///Users/shonusengupta/Cale_Experimentation/research/kimi_k31_lab/render_sprint1_visuals.py)

### Persistent UVA `/bigtemp` Reusable Lab Assets (`/bigtemp/fkm5yp/kimi_k31_lab/`)
- `spine/` (`106.05 GiB`, `94` safetensors files: all `93` layers' Always-On BF16 Spine + dictionary)
- `stage1_xray/` (`12.9 MiB` total: `stage1_heads.npz`, `stage1_routers.npz`, `stage1_shared_switches.npz`, JSON)
- `stage2_anatomy/layer_telem/` (`93` per-layer telemetry shards) + `stage2_4ring_ledger.npz` + `replay_inputs/` (`24` probe layers saved for 2-second Sprint-2 replay!)
