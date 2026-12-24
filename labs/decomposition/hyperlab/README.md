# HyperLab (6B & 3B Core Lab + Vector Geometry)

This is our **main active playground** for carving small Reasoning Cores out of `Qwen4-35B` in seconds on a Mac (`MLX`)—with pure-CPU self-tests so anyone can verify the math without special hardware.

## Headline Result: The Working `6B` Core

- **`T0` (`6.03B`, zero training):** Passes **`8/12`** multi-turn agentic coding/tool tasks (`V1–V12`) with **`0/6`** memorized trivia leaks.
- **`M5b` (`6.11B`, geometry-purified merge):** Ties our **`15/18`** Read/Write/Tool-Trust microscope record and is the first `6B` core to solve both multi-step math (`V9`) and nested CSV joins (`V10`) cleanly.
- **`M1f` (`6.03B`, confidence sensor):** Uses a zero-rebuild removed-neuron sensor (`AUROC = 1.00`) to flip `3/6` held-out trivia questions into honest *"I don't know"* answers.

## Current Exploratory Side-Quest: Vector Geometry

For fun (and to see if we can push past `6B` down to `<3B`), we're also testing whether pure 1D/3D vector directions isolate a "reasoning cloud" without pruning neurons (`vector_reasoning_cloud.py`) and trying to falsify our own theories on CPU (`cpu_falsify_theory.py`).

## Poke At It Right Now (Pure CPU)

```bash
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/test_hyperlab_cpu.py
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/cpu_falsify_theory.py --self-test
```
