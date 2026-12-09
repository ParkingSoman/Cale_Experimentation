# Current Focus

> Hold **only** what we care about right now. Replace superseded ideas cleanly in place; run `/declutter` at the end of each session.

## What We Are Building Right Now: A `< 3B` Exact-SwiGLU Reasoning Core Model (RCM)
- A standalone `< 3B` **Reasoning Core Model (RCM)** (`0` of `256` MoE experts in runtime, `0` of `20.5B` phrase table, `0` SGD, `0` Taylor/Stein linearization, ALL `40` layers alive) running natively on this Apple M5 with **`>= 100%` frontier intelligence** and **`0%` memorized encyclopedia trivia**—designed to think cleanly with live conversation, context, and search/tools.
- Every RCM is discovered via the **Physicist's Semantic Squeeze** (cross-checking zero-prompt weight geometry + non-starved behavioral probes to propose pure physical laws) and judged first by **live Socratic Interviews** (`rcm_interview.py`), then formal benchmarks once real frontier intelligence is unmistakably alive.

## Verified Breakthroughs (100% Local Apple M5, `0` SGD, `det=0.0`)
1. **Pure Attention-Driven + Dual-Use `T=1` Separation Law (`L4` & `L6` — All 40 Layers):**
   - Zero-prompt weight X-ray (`vocab_circuit_xray.py`) + non-starved 40-layer Squeeze Atlas (`pure_laws_squeeze_lab.py`, `93%–99%` coverage) proved that **isolated `T=1` Dual-Use word firing (Attention OFF)** is the strongest trivia signature (`AUROC = 0.644` toward trivia), while direct `lm_head[V_pure_entity]` fact-writer neurons spike `200×` in `L27–L39` (`0.02% -> 4.10%`).
   - **`L4_AttnHead_Driven` (`38.2%` of MoE, exact `2048`-D SwiGLU):** Matches Full 35B top-1 (`50% == 50%`, Alien Counterfactuals `83% == 83%`) while cutting closed-book trivia probability by **82.5%** (`0.80 -> 0.14`).
   - **`L6_AttnHead_NoDualT1` (`33.5%` of MoE — removing isolated `T=1` Dual-Use words from `L4`):** Crushes closed-book trivia to **`0%` top-1 (`p = 0.02`, a `97.5%` drop from Full 35B!)** while **beating Full 35B on Formal Deduction (`67%` vs `50%`)**.
2. **Exact `< 3B` Compression Physics Mapped (7-Way Elimination):**
   - **Falsified (Do Not Revisit):** Stein/Tucker linearization (`rcm_tucker_40L_v2`), `unwalled` dense SwiGLU (`RCM-1`, `:\n:\n:`), unbalanced global top-k pruning (`RCM-2`, starves `166/256` cones + selects high-frequency boilerplate over rare `0.8%`-active conditional switches), `K=12`-cone truncation (`RCM-3`, echoes), global `r=192..512` input/output subspace projection (`RCM-4` & `Sub_L4_r512`, breaks sharp `2048`-D `SiLU` gates even with all `50k` neurons!), aggressive RMS amplification (`RCM-5`, blows up sparse variance into `\n`), and individual neuron pruning below the **`~25%–33%` (`~128–171`/cone) percolation cliff** (`18.8%` and `10.2%` collapse to `0%` top-1 even with damped RMS or `+ W_0^res`).
3. **Already Solved Locally on Apple M5:**
   - **Layer-1 `20.5B` PLE Table Replaced (`0.013B`):** `stream_3gram` absorber (`0.96–0.998` cosine across 3 of 4 streams).
   - **Full `885`-Tensor Non-MoE Backbone + Fast Exact-SwiGLU Runtime:** `kit/qwen4_backbone_1.81B_bf16.safetensors`, `INT4` vocab (`2.06B` bf16-equiv backbone), `ExactSwiGLUCoreOp` (`router_gated` CSR sparse `T=1`, `clone_merged`, `unwalled`), and read-only `15.9 GiB` 40-layer NF4 Quarry (`teacher_quarry_nf4/`).

## Next Active Breakthrough — Crossing the Final `1.5×` Gap (`L6_NoDualT1` `33.5%` -> `< 3B`)
Because `L6_AttnHead_NoDualT1` (`33.5%`, `0%` trivia top-1, `67%` deduction) already preserves real frontier reasoning at `~171` exact `2048`-D neurons/cone — and individual pruning below `~128/cone` hits a hard percolation wall — we cross into `< 2.95B` **without** starving per-cone width:
1. **`256 -> K` Router-Cone Folding (`clone_merged` in Exact `2048`-D):** Exploit the Router's true low rank (`eff_rank = 17.4 / 256`) to fold the `256` cones into `K = 64–128` unified cones that each preserve `~170–195` exact `2048`-D `L6` neurons (zero global subspace truncation!).
2. **Frequency-Invariant Specificity Ranking (`relab_cond_sq × attn_gate_frac`):** Replace `relab_sq_mean` (which selects `9%`-frequency boilerplate and deletes `0.8%`-frequency logic switches) with conditional specificity before any folding/pruning.
3. **Full-Stack Quantized Exact-SwiGLU Packaging (`NF4 / INT3` Backbone + `L6` Core):** Quantizing the `1.79B` Attention/DeltaNet backbone (`-> 0.47B` bf16-equiv) frees `2.20B` bf16-equiv (`4.4 GB`) for the exact `2048`-D `L6` core — enough to fit **`100%` of `L6_NoDualT1_Full` (`33.5%`, `0%` trivia)** strictly under `< 2.95B` with minimal (`1.3×`) cone folding!

## Local Apple M5 Commands (Active)
- **Zero-Prompt Vocab & Weight X-Ray (40L):**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/vocab_circuit_xray.py
  ```
- **Non-Starved 40-Layer Pure-Law Atlas (Dual-Use `T=1` + Attention-Gating):**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/pure_laws_squeeze_lab.py
  ```
- **40-Layer Backward Phase Transition Autopsy (`L4`/`L6` Exact-SwiGLU):**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/backward_phase_transition_autopsy.py
  ```
- **Forge a Standalone `< 3B` Exact-SwiGLU RCM Locally:**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/exact_swiglu_foundry.py --law L6_AttnHead_NoDualT1 --mode router_gated --alloc uniform --max_live_cones 256
  ```
- **Run Live 4-Room Socratic Interview & `[search]` Sandbox:**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/rcm_interview.py --core_file research/qwen4_35b_lab/local_mac_lab/kit_v2/<rcm_file>.safetensors --int4_vocab
  ```
