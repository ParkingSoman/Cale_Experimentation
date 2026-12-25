# HyperLab (6B & 3B Core Lab + Vector Geometry)

This is our **main active playground** for carving small Reasoning Cores out of `Qwen4-35B` in seconds on a Mac (`MLX`)—with pure-CPU self-tests so anyone can verify the math without special hardware.

See the [10B trace selection study](trace_study/RESULTS.md) for the controlled comparison of Python, deduction, counterexamples, mixed demonstrations and general explanations.

## Headline Result: The Working `5.9B–6B` Core

- **`P0` (`5.90B`, Zero-Overfit Flat `32K`, zero training, zero runtime hacks):** Sets a new **`9/12` auto / `10/12` real** record on multi-turn coding/tool tasks (`V1–V12`: `3/3` Search, `2/2` Epistemic, `V10+V12`), `1/6` on unseen `X1–X6`, and **`0/6`** trivia leaks.
- **`P1` (`5.90B`, `P0` + Pivot-Weighted On-Policy `L00–23`):** Eliminates **all `<think>` repeat loops across `V1–V12` (`0/12`)**, scoring **`8/12` auto / `10/12` real** and solving **`V9`, `V10`, and `V12`** together (plus `V11` unit tests passing).
- **`P3` (`5.90B`, `P0` + Tight-Ridge On-Policy `L00–23`):** Sets a new **`2/6`** record on unseen cross-pillar holdout `X1–X6` (`X3` + `X5` clean `eos`, up from `0/6` on `T0`/`M5b`).
- **`R2_FullH_a05` (`5.90B`, Standalone Prototype on Hugging Face):** Sets a **`3/6`** unseen cross-pillar holdout record on `X1–X6` (`3/3` error recovery), `9/12` (`11/12` standalone `B=12`) on `V1–V12`, and `0/6` trivia leaks.
- **`M1f` (`6.03B`, confidence sensor):** Uses a zero-rebuild removed-neuron sensor (`AUROC = 1.00`) to flip `3/6` held-out trivia questions into honest *"I don't know"* answers.

## Download the 5.9B Prototype Checkpoint (Apple Silicon MLX)

> **Early prototype — not final:** Still prone to `<think>` loops and rough edges, shared so you can test and build on it without downloading the 35B parent.

```bash
hf download parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX --local-dir qwen4-5.9b-core
cd qwen4-5.9b-core
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py "Compute (17 * 29) - 43 step by step, then state the final integer." --max-tokens 256 --stats
```

Export your own standalone bundle from any `hyperlab_packed_v1` checkpoint with `export_standalone_6b.py`.

## Current Exploratory Side-Quest: Vector Geometry

For fun (and to see if we can push past `6B` down to `<3B`), we're also testing whether pure 1D/3D vector directions isolate a "reasoning cloud" without pruning neurons (`vector_reasoning_cloud.py`) and trying to falsify our own theories on CPU (`cpu_falsify_theory.py`).

## Poke At It Right Now (Pure CPU)

```bash
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/test_hyperlab_cpu.py
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/cpu_falsify_theory.py --self-test
```

## Running on Mac Studio (M5 Max)

See [MAC_STUDIO_GUIDE.md](MAC_STUDIO_GUIDE.md) for the warm daemon, Studio caches, unified `B=44` eval, and copy-paste commands.
