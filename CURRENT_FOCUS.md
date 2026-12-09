# Current Focus

> Hold **only** what we care about right now. Replace superseded ideas cleanly in place; run `/declutter` at the end of each session.

## What We Are Building Right Now: A `< 3B` Reasoning Core Model (RCM)
- A standalone `< 3B` **Reasoning Core Model (RCM)** (`0` of `256` MoE experts, `0` of `20.5B` phrase table, `0` SGD) running natively on this Apple M5 with **`>= 100%` frontier intelligence** and **`0%` memorized encyclopedia trivia**—designed to think cleanly with live conversation, context, and search/tools rather than imitate an LLM's memorized library or phrasing.
- Every RCM is judged first by **live Socratic Interviews** (`rcm_interview.py`—pushback, live rule twists, counter-intuitive worlds, live local `[search]` tool use, ambiguous sense-making, and trivia silence), then formal benchmarks once real frontier intelligence is felt.

## Already Solved Locally on Apple M5
1. **Layer-1 `20.5B` PLE Table Replaced (`0.013B`):** Our zero-pad-filtered `stream_3gram` absorber already replaces the `20.5B` phrase table cleanly (`0.96–0.998` cosine across 3 of 4 streams; `0.005B` baseline matches full `20.5B` PLE identically).
2. **Full `885`-Tensor Non-MoE Backbone & Fast Apple M5 Runtime Ready:** `kit/qwen4_backbone_1.81B_bf16.safetensors` (`5.2 GB`), vectorized fast CPU/MPS runtime (`6.6–13.3 tok/s`), zero-SGD INT4 vocab/LM-head (`2.06B` bf16-equiv backbone), and exact `0.0` determinism (`TF32=False`) are already local.

## Active 1000× Program (All 40 Layers, Local Apple M5 Foundry)
1. **One-Time Colab Quarry Fetch (`15.9 GiB`, ALL 40 Layers):** Pack all `40` layers of `Qwen/Qwen4-35B-A3B` MoE weights once into a read-only `NF4 (g=64)` Local Quarry (`teacher_quarry_nf4/quarry_L00..L39.safetensors`) with a 2-layer `bf16` vs `NF4` parity check—then disconnect from cloud GPUs for all iteration.
2. **40-Layer Semantic Squeeze Lab (`semantic_squeeze_lab.py` — Apple M5, ~2 min):** Stream all `40` layers (`5.24M` neurons) through a 6-axis Philosophical Question-Type & Symmetry Battery (`squeeze_battery_v1.py`), cross-checking 4 imperfect behavioral bounds against pure intrinsic weight geometry to derive **one unified per-neuron/continuous separation law across ALL 40 layers** (zero layer-chopping).
3. **Self-Consistent 40-Layer RCM Foundry (`local_core_foundry.py` — Apple M5, ~1–2 min/RCM):** Calculate standalone `< 3B` zero-expert RCMs sequentially (`L = 0 -> 39`) on the **RCM's own real trajectory** (letting the RCM swim in its own geometry instead of imitating `56B`'s trivia shadow), allocating capacity across all `40` layers by intrinsic purified spectrum.
4. **Live Socratic Interview & `[search]` Sandbox (`rcm_interview.py` — Apple M5):** Actively converse with every forged RCM across 4 rooms and diagnose its mind via Clinical Field Notes before formal benchmarks.

## Local Apple M5 Commands (Active)
- **Run 40-Layer Semantic Squeeze Discovery:**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/semantic_squeeze_lab.py
  ```
- **Forge a Self-Consistent 40-Layer `< 3B` RCM Locally:**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/local_core_foundry.py --recipe tucker_40L --self_consistent
  ```
- **Run Live 4-Room Socratic Interview & `[search]` Sandbox:**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/rcm_interview.py --core_file research/qwen4_35b_lab/local_mac_lab/kit_v2/rcm_tucker_40L.safetensors --int4_vocab
  ```
