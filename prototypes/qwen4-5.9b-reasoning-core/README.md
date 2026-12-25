# Prototype: Qwen4-35B-A3B → `5.90B` Reasoning Core (MLX)

> **Story Role (Act 1 — Reasoning Core Anchor):** Our latest standalone zero-SGD multi-turn reasoning core (`R2_FullH_a05`, `5.90B`, `87.5%` of routed MoE neurons deleted, untouched 40-layer backbone + SSD-mmap PLE). Early research prototype — solves real multi-step coding, search, and error recovery with zero gradient training, but still loops on harder prompts.

## Weights on Hugging Face (Standalone — No 35B Parent Needed)

- **Download:** [`parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX)
- **Footprint:** `~9.6 GiB` resident RAM (fits on 16 GB Apple Silicon Macs; `12.8 GB` 4-bit PLE table stays mmap'd on SSD), `~22.7 GB` total disk, `52–60 tok/s` greedy decode on M5 Max.

```bash
hf download parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX --local-dir qwen4-5.9b-core
cd qwen4-5.9b-core
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py "Compute (17 * 29) - 43 step by step, then state the final integer." --max-tokens 256 --stats
```

## Audited Benchmarks (`0` SGD, `0` KL Divergence)

| Suite | `5.90B` (`R2_FullH_a05`) | `35B` Teacher | Notes |
|---|---:|---:|---|
| Multi-turn coding & tool use (`V1–V12`) | **`8/12`–`9/12`** (`11/12` standalone `B=12`) | `11/12` | Solves Search, Epistemic, Code repair (`V11`) |
| Unseen cross-pillar holdout (`X1–X6`) | **`3/6`** (`X3, X4, X5`) | `6/6` | `3/3` error recovery; first 6B solve of `X4` |
| 3-Axis Microscope (`Read / Write / Trust`) | `12/18` (`4/6/2`) | — | |
| Held-out trivia leaks (`HT1–HT6`) | **`0/6` leaks** | leaks | Still rambles instead of cleanly saying *"I don't know"* (backbone limit) |

## Exact Reproduction

See [`reproduce.sh`](reproduce.sh) — runs the exact zero-SGD OBS build (`m5_recovery_dagger_lab.py`), multi-turn evaluation (`hyper_arena.py`), and standalone MLX export (`export_standalone_6b.py`) from [`labs/decomposition/hyperlab/`](../../labs/decomposition/hyperlab/README.md).
