# Decomposition Engine & `<3B` Avengers Pipeline

This folder is the **shared engine room** underneath [`hyperlab/`](hyperlab/README.md) and home to our earlier Apple-Silicon **`<3B` Reasoning Core** ("Avengers") builds.

## What Lives Here

- **Multi-turn agentic evaluation (`nt_caveman_eval.py`):** Our `V1–V12` real-world playground suite (math, coding, file reading, CSV joins, web/tool use, and trap questions) plus transcript inspection utilities.
- **Fast MLX execution (`fast.py`, `nt_fast_engine.py`):** Runs `Qwen4-35B` and carved sub-models locally on Apple Silicon with consecutive n-gram loop detection (`repeat_loop_k=8`).
- **`<3B` Avengers core builders (`nt_avengers_build.py`, `nt_clean_sub3b.py`):** Carved `2.96B–2.99B` cores (`av8`, `av10`) that passed `5/6` controlled microscope probes and executed multi-turn CSV/calculator tools locally without gradient training.
- **Neuron-tree plumbing (`tree_*.py`, `rung_*.py`):** Earlier layer-by-layer decomposition tools kept here because `hyperlab/` imports core utilities from them.

**Where to start:** For new work, head straight into [`hyperlab/`](hyperlab/README.md). Come here when you need to inspect or edit the shared evaluation suites or MLX runner.
