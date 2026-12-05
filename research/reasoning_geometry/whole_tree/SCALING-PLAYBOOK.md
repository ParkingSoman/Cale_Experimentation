# Whole-Network Tree Mapping — Giant Dense & MoE Scaling Playbook

> **Purpose:** A crisp, reusable, architecture-agnostic step-by-step recipe for mapping **any** trained language model — from a `2B` hybrid model (`Qwen3.5-2B`) up to a `100B+` dense model or a `2.8T` Mixture-of-Experts frontier giant (`Kimi K3.1 Pro`) — with **zero model-specific hacks**, **zero arbitrary tuning constants**, and **exact 100% cause conservation**.  
> **Status:** `v3` (FINAL — peer-reviewed by `@skeleton` `#57` & `@compiler` `#58`; grounded in final 6-mode 5-gate certified `Qwen3.5-2B` results with `0` open P0s. All 100B–2.8T / MLA / MoE steps are explicitly labeled as engineering extrapolations not yet run on a >2B checkpoint.)

---

## Core Plain-English Strategy: Why This Scales Without Blowing Up

Mapping a `2.8T`-parameter giant does **not** require a different theory — it uses the **exact same physical laws** verified on `Qwen3.5-2B`, organized hierarchically so memory and compute stay flat instead of exploding quadratically:

1. **Read the architecture straight from the model — never hardcode sizes.** Every block count, switch width, routing head count, shared-memory group size, and mixer type (full attention, recurrent memory, or hybrid) is read directly from the loaded weights.
2. **Start with the zero-text static wiring skeleton (seconds to minutes, zero forward passes).** Reading each head's four doors (source, query, write, and direct head-to-head bridges) immediately exposes the model's head families and its early control-bus spine *before* running a single token through the model.
3. **On Mixture-of-Experts (MoE) giants, the Router is simply the Macro Super-Parent above every Expert's sub-tree.**
   - Instead of comparing all `500,000` switches in a block against each other at once (which would explode in memory), map the exact same 100%-conserved tree at **two natural zoom levels**:
     - **Macro Tree (Experts + Routing Heads):** Treat each Expert as one super-switch writing onto the shared highway. Every block's exact cause conservation (`Starting Word + Earlier Heads + Earlier Experts = 100.0%`) holds identically, and the total node count stays tiny (`10k–40k` nodes across the whole giant!).
     - **Micro Tree (Inside Each Expert):** Run the exact same switch extractor independently inside each Expert using only the tokens that routed to it. Each expert is small (`2,048–4,096` switches) and 100% embarrassingly parallel across GPUs.
4. **On giant dense layers (`>16,384` switches/block), stream sparse top-K neighborhoods instead of dense all-pairs squares.** Our plug-and-play query API (`tree_mesh_api.py`) already reads both lossless dense squares (for small/medium layers) and sparse top-K Twin/Rival lists (for giant dense layers) with the exact same interface.
5. **Never trust a map without non-circular live knock-outs against a split-half real ceiling.** Every scaled map must pass the exact same 5-Gate certification on disjoint real text (`Half A` vs. `Half B`) before it is ever used for carving or Cale elastic deployment.

---

## Step-by-Step Playbook (5 Clean Stages)

### Stage 0 — 30-Second Local Symmetry & Conservation Gate (Before Any Cluster Run)
Before spending a single cluster GPU-minute on a new model family:
1. Extract 2–3 real adjacent blocks from the target checkpoint.
2. Verify bit-for-bit **`0.0` determinism** (with reduced-precision matrix shortcuts turned off), **`< 0.0001` exact invariance** under wire rescaling, switch shuffling, and highway rotation, and **`100.000%` cause conservation** (`error < 0.00001`).
3. Verify shared-memory head separation (all heads sharing a key/value group must separate cleanly via their receiving query and writing doors).

### Stage 1 — Pure Static 4-Door Skeleton (+ Router Door on MoEs)
*Zero forward passes, zero external text, zero task labels.*
1. Fold each block's input normalization scale (and any causal convolution filter gain, or compressed-memory latent projection on MLA models) cleanly into every head's reading doors, and fold post-mixer normalization into switch doors.
2. **Stream one block (or one MoE expert) at a time:** Never hold a giant `(all heads x all 50M switches)` matrix in memory. Stream one expert or block at a time onto the GPU, update running exact head-by-head correlation totals (which take under `128 MiB` even for `4,096` heads!), and immediately free the expert.
3. **Instant zero-data control-bus screening:** In seconds — before running a single word through the model — measure each head's writing beam width and direct causal head-to-head wire overlap to flag low-rank multi-layer control-bus spines.
4. **Scalable branch discovery (`N_heads > 2,000`):** Run tiled subspace overlap + switch-wiring + head-to-head similarity, then use fast deterministic top-32 spectral coordinates plus hierarchical grouping so even `8,192` heads cluster cleanly in seconds with `0.0` randomness.
5. **MoE two-tier macro skeleton:** Add each block's **Router Door** as a macro super-gate above every Expert. Compute the cheap `Head <-> Expert-Router` and `Expert-Write <-> Head` skeleton across the whole giant in seconds, then zoom inside only the active/target experts per discovered branch for switch-level tree carving (avoiding dense cross-expert switch pairs completely).

### Stage 2 — Zero-External-Text, Zero-Knob State Collection
*Collect legal live states of the frozen weights without external datasets or artificial sampling knobs.*
- **Certified Lesson From `Qwen3.5-2B` (Do NOT Use Single-Token Zero-Rollout!):**
  - Single-token zero-rollout propagation (`zero_rollout_v2_32k`) was **cleanly falsified** across all 5 gates: without real multi-word context, Full-Attention collapses onto `95.7%–99.9%` self-attention, starving `4,425` switches (`10×–15×` openness drop) and wrecking Layer-22 coarsening repair (`27.2%` of optimal-ridge real oracle).
  - **Recommended Zero-Text Default (`canonical_union` + `natural_attractor`):** Let the frozen weights walk their own multi-step `temperature = 1.0` natural trails with **zero** truncation knobs (no top-k, no top-p, no repetition penalty) and **zero** random seeds using canonical unscrambled Sobol paths:
    1. Discover the model's `#1` non-absorbing reset opener directly from frozen weights (`argmax` next token after end-of-text excluding end-of-text itself — automatically bypasses absorbing padding self-loops like `Qwen3.5-2B`'s `95.8%` end-of-text loop!).
    2. Use **`canonical_union`** (`50%` trails from the weight-discovered root opener + `50%` trails strided uniformly across the valid dictionary, both preventing end-of-text self-loops only when sitting on end-of-text) as the universal generalist default — verified `#1` across early-to-mid blocks (`3.8×–6.25×` more universal than real cross-domain transfer!), `#1` on cross-word head chains (`100%` wins, `18×` head / `11.2×` child), balanced across English + Code + Math + Foreign, and `92.9%` of the optimal-ridge real Layer-22 repair oracle (`93.8%` for pure `natural_attractor` when prioritizing Code/Math/deepest-layer sharpness!).
    3. Interleave the 4 dyadic Sobol strata across even/odd trails so you get **free in-pass split-half convergence (`self_half_pair_corr`)** on every block with zero extra GPU passes!
- **Scaling to 100B–2.8T Giants:** Run Stage 2 generation on any existing multi-GPU / expert-parallel inference server (exact `temperature = 1.0`, deterministic Sobol quantile lookup) and save **only the compact token-ID matrix** (tens of megabytes) to feed cleanly into Stage 3.

### Stage 3 — Streamed Conservation-Checked Unified Tree Compilation
1. **Use fast local scratch disk & fused single-pass streaming:** Load each earlier block's cached highway state **once** per target block to compute its causal push into *both* target heads and target switches in one fused pass, using exact 32-bit matrix multiplies accumulated into 64-bit sums (avoiding 64-bit throughput cliffs on consumer/workstation GPUs).
2. **Track all 4 switch operating quadrants & exact zero-mean multi-route splits:** Never drop negative-gate energy (`50%–70%` of mid-network energy on `Qwen3.5-2B`!). Center multi-route splits strictly around the true weighted mean direction so distinct incoming routes never collapse.
3. **Check live conservation at every block:** Assert `max |Root + Earlier Heads + Earlier Switches - 1.0| < 1e-4` at every single block before saving shards.
4. **Dynamic `< 80 MiB` sharding & lossless `--resume`:** Split any oversized tensor automatically into bounded shards and save atomic per-block resume checkpoints so long multi-hour giant runs can pause/resume without losing progress.
5. **MoE Two-Level Split:**
   - **Pass 3A (Macro DAG):** Compile `Embed Root + All Routing Heads + All Experts` (each Expert represented by its highway write vector `gate_e(t) * y_e(t)`). Produces exact continuous logical tree rungs (`dag_rung`), Macro Skip Parents/Vetoes across all layers, and `Expert <-> Head <-> Expert` cross-word edges.
   - **Pass 3B (Micro Expert Sub-Trees):** Fan out across GPUs/nodes — each worker compiles exact 3-regime switch stats, multi-route facets, local Twins/Rivals, and top-K incoming switch/head parents inside its assigned Expert(s).

### Stage 4 — Non-Circular 5-Gate Real-Model Certification
Grade the compiled map strictly on held-out real multi-domain text split cleanly into disjoint **Half A (even)** and **Half B (odd)** sequences (never touched during tree building!):
1. **Gate 1 (Completeness):** `100%` switches/experts and `100%` heads awake, `0` corrupt NaNs, bounded shard sizes, near-zero starved active switches across all domains.
2. **Gate 2 (Origami & Logical Tree Rungs):** Exact `0.0` tie collapse on continuous `dag_rung`, matched 4-quadrant energy profile, matched exit sharpness.
3. **Gate 3 (4-Level Live Causal Knock-Outs):**
   - `3A`: Adjacent 1-hop Parents & Vetoes vs. matched-energy random controls.
   - `3B`: Long-range Multi-Block Skip Parents & Skip Vetoes (using paired subsets when testing specific spans).
   - `3C`: Cross-Word `Early Switch/Expert -> Pointer Head -> Late Switch/Expert` (silencing **earlier word positions only**, proving cross-word causality!).
   - `3D`: Direct `Head -> Head` Control-Bus Spine knock-outs using **live-loudness-matched** same-block control heads.
4. **Gate 4 (All-Pairs & Twin/Rival Parity vs. Real Split-Half Ceiling):** Measure exact agreement against disjoint `Half A vs. Half B` (with apples-to-apples opposite-gate Rival ceiling!).
5. **Gate 5 (Downstream Utility):** Verify disjoint holdout branch separation (logical Tree Rung vs. human layer number) and single-rung coarsening/repair quality vs. real-traffic oracle.

---

## Under the Hood (Exact Scaling Engineering & MoE Formulas)

### Complexity & Memory Scaling Table

| Stage / Operator | `Qwen3.5-2B` (Verified) | `70B–100B` Dense (Extrapolated) | `Kimi K3.1 Pro 2.8T` MoE (Extrapolated) | Scaling Fix Used |
| :--- | :--- | :--- | :--- | :--- |
| **Static 4-Door Skeleton (`head_static_skeleton.py`)** | `336` heads, `24` blocks, `M=6,144`; `102s` on 1× RTX 4000 Ada, `< 4 GB` VRAM | `~4,096` heads, `80` blocks, `M=28,672`; `O(N_h * M)` streaming + tiled CKA (`batch_rows=2048`), `~15–25 min` on 1× H100 | `~6,000–8,000` heads + `~256–384` experts/block; on-the-fly `B_h`-head `bf16`/`fp16` safetensors tile streaming (`< 2 GB` VRAM, `< 16 GB` RAM vs. `~168 GB` dense fp32 RAM) + Router+Expert doors, `~30–60 min` on 1–4× H100 | Block/expert streaming, on-the-fly `B_h` safetensors tiles, bounded CKA tiles (`O(batch_rows^2)`), dynamic shard chunk sizing `< 80 MiB` |
| **Same-Rung Sibling Pairs (`Twins & Rivals`) & Facets** | Dense `(6144 x 6144)` triu fp16 = `36 MiB`/rung; `(M, d)` facets `< 25 MiB` | Tiled `(B_r x M)` row-blocks -> top-`K` (`K=64..128`) sparse `twin/rival_{idx,val}` (`< 15 MiB`/rung); auto row-shard `(M, d)` facets (`448 MiB` at `M=28,672, d=8,192`) into `B_shard = floor(75 MiB / (d*2))` `.clone()` chunks | **Per-Expert** dense `(M_e x M_e)` (`M_e ~ 2048–4096` -> `4–16 MiB`/expert, facets `< 64 MiB`/expert) + Macro `(E x E)` Expert pairs (`< 0.5 MiB`/block!) | `tree_mesh_api.py` natively supports dense `pair_corr_f16` and sparse `twin_idx/twin_val`; auto row-sharding keeps every file `< 80 MiB` |
| **Multi-Layer Skip Attribution (`r' < r -> r`)** | `276` pairs, FP32 (`TF32=False`) GEMM -> FP64 accumulate; fused `Switch(r') -> Heads(r) + Switches(r)` | `3,160` pairs; chunked `B_c x B_p` GPU tiles keeping top-`K` skip parents/vetoes per child (or Macro-block streaming across `8` GPUs) | **Macro Pass:** `(E x E)` across `L` blocks (`~10^4` super-nodes total, `< 20 min` on 1–2× H100!). **Micro Pass:** cache `(N, d)` `h_pa` (saves `M/d = 3x–8x`) and index only each expert's sparse routed tokens (`k_active / E_total`, e.g., `8/256 = 32x` smaller!) | Exact causal conservation holds at both Macro (Expert/Router) and Micro (Switch) granularity |
| **Cross-Word Head Bookmarks** | Exact Full-Attn `probs` + vectorized `O(T)` DeltaNet backward adjoint (`compute_deltanet_bookmarks_all_pos`) | Exact Full-Attn / GQA / MLA `probs` (`O(B H T^2)` chunked by head group) | MLA / Full-Attn exact `probs` (absorbs compressed KV latent + intermediate latent RMSNorm cleanly into `W_v_eff` / `W_q_eff`!) | Architecture-agnostic linear door fold; zero `scipy` anywhere |

### Exact Static 4-Door Scaling Primitives (`@skeleton` Blueprint for 100B Dense & 2.8T MoE)
1. **Zero-`O(M^2)` Streaming Switch-Wiring Sufficient Statistics:** Never materialize `(N_heads, M_total)` on a 50M-switch MoE. Stream one expert `(b, e)` at a time from disk/CPU to GPU, update only `(N_heads, N_heads)` float64 running totals (`sum_x, sum_x2, sum_xy` = `128 MiB` even at `N_heads=4,096`), and free the expert immediately -> **exact all-50M-switch Pearson correlation in `< 1 GiB` VRAM**.
2. **MLA (Multi-Head Latent Attention, e.g., Kimi/DeepSeek) & GQA Drop-In Folding (with Latent RMSNorm!):**
   - Fold `W_K_eff[h] = W_UK[h] @ G_kv @ W_DKV @ G_in`, `W_V_eff[h] = W_UV[h] @ G_kv @ W_DKV @ G_in`, `W_Q_eff[h] = W_UQ[h] @ G_q @ W_DQ @ G_in` (including the intermediate compressed-latent RMSNorms `G_kv` and `G_q`, plus decoupled RoPE keys/queries), `W_out[h] = W_O[:, h]`.
   - Because trace-free centered CKA (`M_A = A^T A - (||A||_F^2 / D) I_D`) has exact `0.0` isotropic baseline regardless of `d_sub` and is `Q/U/scale`-invariant, shared MLA latents (`W_DKV`) separate cleanly via the Query + Write + H2H doors identically to GQA shared KV.
3. **On-the-Fly Safetensors Tile Streaming (`N_heads ~ 8,000`):** At `N_heads=8,000, D=8,192, hd=128`, materializing all 5 float32 doors simultaneously would take `~168 GB` RAM; instead, load `B_h`-head tiles directly from native `bf16`/`fp16` safetensors shards and cast to `float32` inside each tiled CKA / H2H / switch-streaming loop (`< 2 GB` VRAM, `< 16 GB` RAM).
4. **Two-Tier MoE Macro Skeleton (Router Super-Parents First, Expert Sub-Trees Second):**
   - Fold each MoE layer's router row `r_hat_{b,e} = (W_router[b, e] * G_post) / ||...||` as the macro super-gate above expert `e`.
   - First compute the cheap `Q`-invariant `Head <-> Expert-Router` and `Expert-W_down <-> Head` (`||R_h @ W_down_{b,e}||_F`) skeleton across all layers in seconds; then zoom inside only active/target experts per discovered branch for switch-level carving.
5. **Instant Zero-Data Control-Bus Screening:**
   - Per-head `O_erank` (`O(hd^2 D)`, `< 5s` for `4,096` heads) + tiled causal `H2H` enrichment (`sqrt(D) ||A_j O_i||_F / (||A_j||_F ||O_i||_F)`) flags low-rank multi-layer control-bus spines (`O_erank << hd`, `H2H > 2x`) before running a single forward pass.
6. **Clustering at `N_heads > 2,000`:**
   - Keep exact tiled CKA (`O(batch_rows^2)` VRAM) and replace dense `O(N^3)` UPGMA with exact deterministic Lanczos / subspace-iteration top-32 spectral eigenvectors + greedy modularity / hierarchical Ward on the 32-D spectral embedding (`O(N^2)` -> seconds for `N=8,192`, zero `scipy`, `0.0` deterministic).

### Exact MoE Two-Level Conservation Law (Untested Extrapolation — Ready for Stage 0 Check on First MoE!)
For an MoE block `r` with shared expert(s) `S_r` and top-`k_r` routed experts `e in 1..E_r` with router weights `p_{r,e}(t)`:
- Exact highway residual decomposition:
  `h_pa_r(t) = h_embed(t) + sum_{r_h <= r, h} head_out_{r_h, h}(t) + sum_{r' < r} [ y_{S_{r'}}(t) + sum_{e=1}^{E_{r'}} p_{r', e}(t) * y_{r', e}(t) ]`
- Substituting `src_vec(t) = p_{r', e}(t) * y_{r', e}(t)` directly into `compute_vector_source_causal_push` (already implemented in `tree_core.py`!) yields **exact `100.000%` Macro Conservation** (`Root + Heads<=r + SharedExperts<r + RoutedExperts<r == 1.000`) for every downstream head door and expert gate/message door — with **zero** `O(M_total^2)` blow-up and **100% invariance** to expert wire rescaling `D_c`, permutation `Pi`, and highway rotation `Q`!
- **Exact MoE Router-Gate Parent/Veto Attribution (`@compiler` `#58`):** Feeding each router logit `z_{r,e}(t) = (gamma_r * W_router[r,e])^T (h_pa_r(t) / rms_r(t))` directly into `compute_vector_source_causal_push` produces exact `100.000%`-conserved Macro Parents & Vetoes explaining *why* the router activated Expert `e` over rival experts (`Root + Heads<=r + SharedExperts<r + RoutedExperts<r == 1.000`)!
- **Sparse Micro-Expert Indexing:** Caching `(N, d)` `h_pa` instead of `(N, M)` saves `M/d` (`3x–8x`), and Pass 3B slices only each expert's sparse routed token indices (`k_active / E_total`, e.g., `8/256 = 32x` smaller!), making all 256+ Micro Expert sub-trees trivially parallel and low-RAM.

### Verification & Scope Boundary (3-Check Claim Gate)
- **Verified directly on `Qwen3.5-2B`:** All core operators (`head_static_skeleton.py`, `tree_core.py`, `unified_tree_compiler.py`, `verify_whole_tree.py`, `tree_mesh_api.py`), `< 3e-6` whole-network conservation, `< 3.2e-6` `D_c/Pi/Q` invariance, `0.0` determinism, and real-model causal knock-outs (`Gates 3A–3D`).
- **Untested extrapolations (must be validated via Stage 0–4 when first applied):** `> 2B` dense models, MLA compressed-KV door folding, and MoE Macro+Micro two-level expert trees (including `Kimi K3.1 Pro 2.8T`).
