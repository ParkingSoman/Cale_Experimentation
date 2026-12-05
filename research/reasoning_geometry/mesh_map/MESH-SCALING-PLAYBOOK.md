# Unified Pure-Weight Mesh Map — Giant Dense & MoE Scaling Playbook

> **Purpose:** A reusable, architecture-agnostic step-by-step recipe for compiling and certifying the **Pure-Weight Unified Mesh Map** (all routing heads, all switches, both switch doors, and every split incoming route) on **any** trained language model — from `Qwen3.5-2B` up to `70B–100B` dense checkpoints and `2.8T` Mixture-of-Experts frontier giants (`Kimi K3.1 Pro`) — with **zero external text**, **zero arbitrary tuning constants**, **zero cluster-ID hardcoding**, and **exact route-swap symmetry**.  
> **Status:** `v1` (CERTIFIED on `Qwen3.5-2B`, `0` open P0s / `0` open P1s. All `>2B` dense, MLA, and `2.8T` MoE scaling steps are explicitly marked as engineering extrapolations not yet executed on a `>2B` checkpoint.)

---

## Core Plain-English Strategy: Why the Mesh Map Scales Without Exploding

Building a pure-weight Mesh Map on top of a certified Whole-Network Tree Map does **not** require retraining, prompt datasets, or quadratic all-pairs tables across a giant model. The exact same four physical coordinates scale naturally when organized hierarchically:

1. **Zero hardcoded dimensions or cluster numbers:** Every block count, switch width, head count, highway width, and block mixer type (full attention, recurrent memory, compressed-memory attention, or hybrid) is read directly from the loaded model. Continuous rank-standardized coordinates replace brittle cluster labels everywhere, so the exact same equal-weight formulas work whether a model has `24` blocks or `160` blocks.
2. **Instant static screen first (`Tier A`), then streamed natural-trail enrichment (`Full Mesh`):**
   - Before running a single token forward pass, pure frozen-weight door geometry already flags the model's control-bus spine (`89.2%`), open-book reading pointers (`85.1%`), attention placeholders (`87.0%–94.2%`), and early split-route door alignment (`90.6%–91.4%` oriented).
   - Streaming the frozen model's own zero-text natural trails one block at a time adds word-identity pinning, word rarity, out-of-context associative share, and continuous multi-hop head-role flow — pushing split-route separation to `96.6%–99.8%` with bounded memory.
3. **On Mixture-of-Experts (`MoE`) giants like `Kimi K3.1 Pro 2.8T`, map the Mesh at Macro-Expert + Micro-Expert zoom levels:**
   - **Macro Mesh (Heads + Experts):** Every Expert acts as a super-switch with two natural incoming route facets on the shared highway (from its router door and its routed token stream). Computing all continuous head-role flows and Macro Expert cloud-vs-path coordinates across the entire `2.8T` giant takes only tens of thousands of nodes — small enough to compile in minutes on a single node.
   - **Micro Mesh (Inside Each Expert):** Every individual expert is compact (`2,048–4,096` switches) and only sees its own sparse routed tokens (`e.g. 8 / 256 = 32×` fewer tokens than a dense layer!). Each expert compiles its own switch + split-route coordinates independently in parallel across GPUs, keeping every shard comfortably below the `80 MiB` cap.
4. **On ultra-wide dense layers (`>16,384` switches per block), sub-shard route facet vectors automatically:**
   - At `Qwen3.5-2B` (`6,144` switches × `2,048` highway width), storing both incoming route direction vectors per block fits cleanly in `48.6 MiB < 80 MiB`.
   - On a `70B–100B` dense model (for example `28,672` switches × `8,192` width = `896 MiB` for both route vectors), automatic row-chunking splits each block's route vectors into `< 80 MiB` sub-shards while keeping the lightweight 1D scalar coordinates in one tiny `< 3 MiB` block file (noted in audit item `MAUD-14c`).
5. **Non-circular 5-Gate certification before any carving or Cale deployment:** Every new model family must pass the exact same 5 gates — Purity & Tie-Free Completeness (`M1`), Head Oracle Grading (`M2`), Switch / Door / Split-Route Oracle Grading (`M3`), Unseen Holdout Live Causal Knock-Outs (`M4`), and Non-Vacuous `0.0` Live Identity + Full Symmetry (`M5`).

---

## Step-by-Step Scaling Playbook (5 Clean Stages)

### Stage 0 — Local Symmetry & Schema Gate (< 30 Seconds on CPU)
Before launching any cluster job on a new model family:
1. Run exact invariance checks on 2–3 real extracted blocks: `0.0` run-to-run determinism (with reduced-precision matrix shortcuts turned off), `< 0.0001` error under positive and signed switch-wire rescaling, switch shuffling, orthogonal highway rotation (verified in 64-bit precision), and internal head basis rotation.
2. Verify exact `0.0` route-swap antisymmetry (swapping Route 1 and Route 2 negates every route-gap coordinate identically and leaves dual-route strength unchanged to `0.0`).
3. Verify automatic 3-digit block shard naming (`000..999`) whenever block count reaches `100+`.

### Stage 1 — Pure-Weight 4-Track Feature Discovery (Streamed One Block at a Time)
*Zero external text, zero task labels, zero arbitrary constants.*
1. **Track 1A & 2A (Static Frozen Weights):** Fold block input and post-mixer normalizations cleanly into head reading doors and switch doors (including compressed-latent normalizations on MLA models like Kimi/DeepSeek). Stream one block (or one MoE expert) at a time to compute exact door asymmetry, exit sharpness, and static route-facet alignments without ever allocating a giant all-switches matrix.
2. **Track 1B & 4 (Natural-Trail Moving-Point & Rarity Geometry):** Reuse the compact token-ID file from the Whole-Network Tree's zero-text `Canonical Union` trails. Stream one block at a time in switch chunks to compute exact word-identity pinning, word rarity, out-of-context associative share, and distinct-word incoming parallelism — accumulating exact bucket statistics in bounded VRAM (`< 1 GB` working buffer per chunk).
3. **Track 2B+ (Continuous Multi-Hop Head-Role Flow):** Lock the pure-weight continuous head coordinates first (no cluster IDs!), then run one forward pass and one backward pass over the Tree Map shards (one block shard in RAM at a time) to measure every switch's exact upstream and downstream coupling to Memory-Bank, Open-Book, Entity-Bookmark, Placeholder, and Control-Bus heads.

### Stage 2 — Pure-Weight Unified Mesh Compilation (`< 80 MiB` Resumable Shards)
1. Combine all pre-locked equal-weight (`+1 / -1`) rank-standardized features into the 8 head coordinates, 8 switch coordinates, and 3 paired split-route coordinates for both `Tier A` (static only) and `Full` (static + tree + natural trails).
2. Stream incoming route direction vectors one block (or one expert) at a time, unit-normalize cleanly, slice strictly with isolated copies so no full-model storage leaks into a shard, verify zero corrupt numbers, and write atomic `< 80 MiB` shards with lossless `--resume`.
3. For ultra-wide dense layers where `4 × M × d >= 80 MiB`, automatically split route vectors into contiguous row-chunks (`MAUD-14c`) and record chunk paths in the manifest.

### Stage 3 — Dual-Route Orthogonal Subspace Extraction for Carving & Cale Presets
1. On any block (or expert), read only that single shard into memory (`< 50 MiB`), weight each high-contrast dual-route switch's encyclopedia route positively and reasoning route negatively, and extract separate, non-overlapping encyclopedia-route and reasoning-route directions directly from the positive and negative sides of that contrast balance.
2. **Key Lesson From `Qwen3.5-2B` Gate M4C:** Early entity-name switches are shared inputs for *both* closed-book encyclopedia recall and open-book reading. For surgical "Reasoning Core" extraction (removing memorized trivia while preserving both step-by-step reasoning and open-book reading), target **late-block Memory-Bank heads + Act-2 message-door / associative-exit subspaces** rather than blanket early-layer route detachment.

### Stage 4 — Non-Circular 5-Gate Certification (Disjoint Half B + Unseen Holdout Twins)
1. **Gate M1:** `100%` finite coordinates, `< 80 MiB` shards, `> 95%` distinct primary switch coordinates (`0` tie collapse), zero ruler/text provenance.
2. **Gate M2 & M3:** Grade strictly out-of-sample against disjoint `Half B` real split-half ceilings across all head tasks, switch contrasts (with matched-twin differencing!), both switch doors, and split-route Voronoi + Axis gaps.
3. **Gate M4:** Run live knock-outs on strictly unseen Holdout Twins + Half-B reasoning prompts with live-loudness-matched same-block controls (widening to nearest same-kind unused head on concentrated layers) and energy-matched switch controls, verifying two-way causal double dissociation on both heads and switches.
4. **Gate M5:** Verify non-vacuous `0.0` live identity hooks across every block, live zero-subspace dual-switch parity, and full gauge symmetry before shipping into the Cale inference engine.

---

## Under the Hood (Exact Scaling Engineering & MoE Formulas)

### Complexity & Memory Scaling Table (`2B` Verified vs. `70B–100B` Dense & `2.8T` MoE Extrapolated)

| Stage / Operator | `Qwen3.5-2B` (Verified Directly) | `70B–100B` Dense (Extrapolated) | `Kimi K3.1 Pro 2.8T` MoE (Extrapolated) | Scaling Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1 Discovery (`discover_mesh_geometry.py`)** | `24` rungs, `M=6,144`, `336` heads, `d=2,048`; `845.6s` on 1× RTX 6000, shards `<= 55.19 MiB` | `~80` rungs, `M=28,672`, `~4,096` heads, `d=8,192`; chunked `m_chunk=512..1024` + `vocab_chunk=16384`; `~1.5–2.5 hr` on 1–4× H100 | **Macro Pass:** `~6k–8k` heads + `~256–384` experts/rung (`~20–40 min` on 2–4× H100). **Micro Pass:** parallel per-expert on routed tokens only (`k_active / E_total ~ 1/32` token load!) | Exact 3-regime token-bucket contraction (`< 250 MB` GPU buffer); zero `O(M^2)` matrices |
| **Continuous Head-Role Flow (`compute_continuous_head_role_flow`)** | `336` heads, `147,456` switches; `< 3s` CPU, `< 1 GB` RAM | `4,096` heads, `2.3M` switches; `~30s` CPU streaming 1 rung shard at a time | Macro `(E_total)` flow in `< 15s` CPU; Micro per-expert flow streamed independently per expert shard | Strictly 1 `rung_XX.pt` shard loaded per step; 5 continuous rank-standardized roles (`0` cluster IDs) |
| **Phase 2 Compilation (`unified_mesh_compiler.py`)** | `26.46s` CPU; `mesh_heads.pt = 0.043 MiB`, `24` shards × `48.571 MiB < 80 MiB` | `~2 min` CPU; scalar coords `~2.5 MiB`/rung + **auto row-chunked route facets** (`MAUD-14c`: `B_rows = floor(75 MiB / (4*d))`, e.g., `2,400` rows -> `12` facet sub-shards/rung, each `< 75 MiB`) | **Macro shards:** `< 4 MiB`/rung. **Micro per-expert shards:** `M_e = 2,048..4,096`, `d = 7,168` -> `2 * M_e * d * 2 B = 56..112 MiB` (1–2 chunks/expert, every file `< 80 MiB`!) | `.clone()` per shard slice, automatic 3-digit `mesh_rung_000.pt` naming for `n_rungs >= 100`, `--resume` |
| **Split-Route Subspace Extraction (`mesh_map_api.py`)** | `d=2,048`; `< 0.1s`/rung CPU (`orth <= 3.6e-7`, `cross <= 1.6e-7`, `det = 0.0`) | `d=8,192`; `O(N_dual * d^2)` GEMM + `eigh(d)` -> `~1.5s`/rung on GPU (`fp64` or `fp32` with `TF32=False`) | Exact same `(d x d)` per-rung Macro contrast `C = sum w_m (u1 u1^T - u2 u2^T)` or per-expert contrast; `~1s`/rung on GPU | Exact `Q`-equivariant (`err = 1.5e-7`) and route-swap invariant (`err = 0.0`) |
| **Phase 3 Verification (`verify_mesh_map.py`)** | `2,326.8s` on 1× RTX 6000 (`fp16`, `TF32=False`); all 5 gates | Multi-GPU inference parallel across holdout prompts + per-block hooks; `~1–2 hr` on 4–8× H100 | Expert-parallel inference + selective Macro-Expert / Late-Head knock-out hooks (exact same `post_attention_layernorm` `rms_orig`-preserving detachment!) | Zero `scipy`, `getattr(blk, "self_attn", None)` guards, `% max(1, d - n_cand)` DCT wrap |

### MLA (Multi-Head Latent Attention) & MoE Drop-In Hooks (Extrapolations — Validate at Stage 0)
- **MLA Door Folding (Kimi / DeepSeek):** Absorb compressed KV/Q latent projections and intermediate latent RMSNorms (`G_kv`, `G_q`) directly into `W_Q_eff`, `W_K_eff`, `W_V_eff` before computing `compute_head_qk_self_align` (`tr((Q Q^T)(K K^T))`), `write_erank`, and `H2H` matrices. Every pure-weight head formula remains `Q / U / scale`-invariant without modification.
- **MoE Two-Level Route Facets:** At the Macro level, each expert `(r, e)` receives a weighted highway trajectory `{h_pa_r(t) : e in TopK(t)}` whose exact zero-mean 2-route split produces `(h_facet_route1, h_facet_route2)` for expert `(r, e)` identically to a dense switch. At the Micro level, each switch `(r, e, m)` computes its own `tok_pinning_rarity`, `tok_r2`, and `ooc_assoc_share` strictly over tokens routed to expert `e`.
- **Ultra-Wide Dense Facet Sub-Sharding (`MAUD-14c`):** Whenever `4 * M * d > 75 * 1024^2` bytes, split `h_facet_route1_fp16` and `h_facet_route2_fp16` into `ceil(M / B_rows)` `.clone()` chunks (`mesh_rung_{r:03d}_facets_{c:02d}.pt`) referenced by `manifest.json`, keeping `mesh_rung_{r:03d}.pt` under `5 MiB` for instant scalar queries and streaming facet chunks only during `get_split_route_subspace`.

### 3-Check Scope Boundary
- **Verified directly on `Qwen3.5-2B`:** All 6 pipeline scripts (`mesh_grading_ruler.py`, `mesh_core.py`, `discover_mesh_geometry.py`, `unified_mesh_compiler.py`, `verify_mesh_map.py`, `mesh_map_api.py`), all 7 raw JSONs in `out/`, `< 48.6 MiB` shards, `0.0` determinism, `q_diff = 2.29e-5`, and live unseen holdout double dissociation.
- **Untested extrapolations:** Any model `> 2B`, MLA compressed-KV folding, MoE Macro+Micro two-level mesh compilation (`Kimi K3.1 Pro 2.8T`), and dense facet sub-sharding (`MAUD-14c`).
