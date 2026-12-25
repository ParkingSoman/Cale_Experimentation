# Cale Experimentation — Agent Handbook

## Core Thesis

Extract a standalone, consumer-hardware **Reasoning Core** (`< 3B` to `6B`, target `< 500M`) directly from `Qwen4-35B-A3B` with **zero SGD / zero gradient training**. Preserve `>= 100%` higher-order reasoning, multi-turn tool use, and epistemic honesty while driving memorized trivia toward `0%`.

## Current Working Results (Front & Center)

1. **Pure-BF16 `<3B` Reasoning Core (`labs/unified_smooth_lab/` + `labs/local_mac_lab/`):**
   - `U17D_1_Raw32K` (`2.961B`, `36L`, `0` SGD, `0` quant, `0` PLE): `Irred=0.789`, `OB=0.927`, `EOS=1.000`, `0/13` trivia leaks, `3/6` Socratic, cold-verified at `26.2 tok/s` (`59.0` B=3 swarm, `6.04 GB` RSS) on Apple M5 Metal.
   - `U22_2_RawHC` (`2.904B`, 100% raw `HC`): `Irred=0.830`, `WL=0.523`, `OB=0.966`.
   - `U23_CROWN` (`2.971B`, 100% raw `HC`): `AR=0.451`, `0/13` leaks.
   - Sub-3B Avengers M5 builds (`labs/decomposition/`, e.g. `av8`/`av10` at `2.96–2.99B`) verify multi-turn tool execution locally.
2. **MLX `6B` Reasoning Core (`labs/decomposition/hyperlab/`):**
   - `T0` (`6.03B`, `PLE=ON`, 100% raw 40L backbone): `8/12` auto on `V1–V12` (`V1, V3–V8, V12`), `0/6` trivia leaks.
   - `M5b` (`6.11B`, surgical geometry purification + `OnPolicyL00_23` + `StripR_L24_39` + `U_K` sensor): ties `15/18` 3-Axis Microscope record (`Read 6/6`, `Write 6/6`, `Trust 3/6`), `3/4` Agentic (first 6B core to solve **both** `V9` and `V10` together), `6/12` auto / `8/12` real on `V1–V12`, `0/6` leaks.
   - `M1f` (`6.03B`, dual `U_K` confidence nudge, `AUROC=1.000`): flips `3/6` held-out trivia (`HT1, HT3, HT6`) to clean `"I don't know"`, fixes `V11` unit tests.
3. **Exploratory Side-Quest — Vector Geometry & Reasoning Clouds (`labs/decomposition/hyperlab/`):**
   - Pure 2048-D 1D/3D vector-direction isolation (`vector_reasoning_cloud.py`, `reasoning_cloud_separation_lab.py`) and pure-CPU falsification (`cpu_falsify_theory.py`). Treat as exploratory R&D; keep the 3B and 6B cores as the main benchmark anchors.

## Standing Research Principles

1. **Zero KL / NLL Chasing:** Never rank layers, prune experts, or select models by KL divergence or next-token NLL. Treat `rel_chol` (relative layer output error) as a diagnostic ruler only—never trade backbone integrity or transcript coherence to lower it.
2. **Transcript-First Verification:** Never judge a run by a scalar score alone. Always inspect verbatim multi-turn `<think>`, tool calls, and final replies (`V1–V12`, `X1–X6`, `Micro18`, `HT1–HT6`). Keep full step breathing room (`2048` tokens) and stop early only on verified degenerate repeat loops.
3. **Zero Shortcuts & Zero Eval Overlap:** Zero SGD on the extraction path, zero prompt-coaching illusions, and strictly `0` n-gram/entity/tool overlap between calibration traces and held-out eval suites.
4. **Keep `PLE=ON` on M5 R&D (`hyperlab/`):** Match `TeacherOracleVault` during local R&D so core compression is never confounded with PLE removal. Pure-BF16 `PLE=OFF` promotion happens cleanly in `labs/unified_smooth_lab/`.
5. **Simplicity Over Patchwork:** Prefer unified per-layer geometric operators over fragile multi-band magic schedules.
6. **Hardware Inclusivity:** Active scripts run locally on Apple Silicon (`MLX`, 24 GB unified RAM), pure CPU (`HYPERLAB_CPU_ONLY=1`), or standard CUDA GPUs (`PyTorch` BF16). Ports to Linux/Windows/other GPUs are welcome.
7. **Dual-Doc Hygiene:** Every self-contained unit in this repo has a short human `README.md` (~150–200 words, plain English) and a structured `AGENTS.md` (technical reference). Keep them updated in sync.
8. **Fast-Iteration Discipline (Speed of Thought):**
   - **Read `AWS_SETUP.md` before touching AWS** (mandatory full local + unpacked-bundle smoke test first).
   - **One arm per session** for rapid feedback loops.
   - **5-minute hard cap per experiment:** Ask explicit user permission before running anything expected to take longer than 5 minutes.
   - **Zero serial Python loops on hot compute paths:** Never bottleneck GPUs or CPUs on Python loops—use native GPU kernels (CUDA/Triton), batched tensor ops, or compiled native code (C++/Rust).

## Repository Map

| Path | Role | Read First |
|---|---|---|
| `prototypes/` | **Downloadable prototypes & reproduction recipes** (`3B`, `5.9B`, `6B` specialists, `99.5%`-cut Micro-Jev, `CARVE_YOUR_OWN.md`) | `prototypes/README.md` |
| `labs/decomposition/hyperlab/` | **Primary active lab:** 6B/3B M5 cores, `smorgasbord/`, `trace_study/`, OBS/Schur solvers, arena, vector geometry & CPU falsification | `labs/decomposition/hyperlab/AGENTS.md` |
| `labs/decomposition/` | Shared evaluation suites (`V1–V12`), fast engine, neuron-tree utilities, `avengers_results/` | `labs/decomposition/AGENTS.md` |
| `labs/unified_smooth_lab/` | Pure-BF16 GPU promotion & verification (`U1–U23`, `35B -> 2.96B -> 38M`) | `labs/unified_smooth_lab/AGENTS.md` |
| `labs/local_mac_lab/` | Local M5 cold-verification runtime, Pillar-2 lab, and tokenizer kit | `labs/local_mac_lab/AGENTS.md` |
| `demos/` | Visual explainers (`topia-minus`) and Week 1–3 build-in-public check-ins | `demos/AGENTS.md` |
| `archive/` | Completed past research eras (read-only unless explicitly asked) | `archive/AGENTS.md` |

## Preservation Git Tags

- `legacy/cale-runtime` — Pre-cleanup `main` with the earlier Gemma 3n local inference runtime (`cale/`, `apps/`, `llama/`, `nest/`, `web/`).
- `archive/pre-cleanup-2026-12-23` — Full pre-reorg snapshot with all original legacy `.md` logs.
- `archive/kimi-tree-geometry-core` — 18 unique commits from the Kimi K3.1 Pro 93L tree core branch.
- `archive/phase3-e2e-distill-parked` — Parked Phase 3 AdamW distillation draft.

## Fast Verification Commands (Pure CPU, No GPU Required)

```bash
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/test_hyperlab_cpu.py
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/test_fast_obs_cpu.py
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/cpu_falsify_theory.py --self-test
```

## Local AWS GPU Workstation

If `AWS_LOCAL.md` / `AWS_SETUP.md` are present locally (gitignored), read them before launching any AWS GPU runs.

## 5 Starter Prompts for Newcomers

1. *"Explain in plain English how the 3B and 6B Reasoning Cores are carved from Qwen4-35B without any gradient training, and why this project bans KL divergence."*
2. *"Walk me through what works today in the 3B (`labs/unified_smooth_lab/`) and 6B (`labs/decomposition/hyperlab/`) cores—and where they still stumble."*
3. *"Show me what the vector-geometry side-quest (`vector_reasoning_cloud.py` and `cpu_falsify_theory.py`) is testing and how it compares to the 6B core."*
4. *"I have [describe your machine/GPU]—what is the fastest self-test or experiment I can run right now?"*
5. *"Brainstorm 3 clean-sheet geometric ideas to shrink the working 6B core below 3B without losing multi-step tool use."*
