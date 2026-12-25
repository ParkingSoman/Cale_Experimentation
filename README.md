# Cale Experimentation

> **MIT-Licensed Open-Source Research Lab** — Fork it, tinker with it, or use our best ideas. See [`LICENSE`](LICENSE).

Can you carve a small, fast **Reasoning Core** straight out of a giant open-weight model (`Qwen4-35B`) with **zero gradient training (zero SGD)**—keeping real thinking and tool use while stripping out memorized trivia?

Instead of training from scratch or chasing KL divergence, we compute geometric cuts directly from weights and activations.

## What Actually Works (ish) Today

- **`<3B` Reasoning Core (`2.96B`, pure BF16):** Runs cold on Apple Silicon (`26.2 tok/s`), leaks **`0/13`** trivia facts, and solves multi-step reasoning tasks ([`labs/unified_smooth_lab/`](labs/unified_smooth_lab/README.md), [`labs/decomposition/`](labs/decomposition/README.md)).
- **`6B` Reasoning Core (`5.90B–6.11B`, MLX):** Zero-SGD prototype passing `9/12` (`11/12` standalone `B=12`) on `V1–V12`, `3/6` on unseen `X1–X6`, and `0/6` trivia leaks ([`labs/decomposition/hyperlab/`](labs/decomposition/hyperlab/README.md)).
- **Try the Early Prototype Checkpoint (Apple Silicon MLX, no 35B parent needed):** [`parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX) *(early research prototype — not final, still loops on harder prompts! `~9.6 GiB` RAM, `~22.7 GB` disk with SSD-mmap PLE).*
- **Vector Geometry (exploratory side-quest):** Testing whether pure 1D/3D direction subspaces isolate a "reasoning cloud" without pruning neurons ([`labs/decomposition/hyperlab/`](labs/decomposition/hyperlab/README.md)).

## Repo Map

- [`labs/`](labs/README.md) — **Active research** (3B & 6B cores, pure-BF16 GPU proofs, vector geometry).
- [`demos/`](demos/README.md) — Visual explainers (`topia-minus`) and Week 1–3 check-ins.
- [`archive/`](archive/README.md) — Earlier completed research eras.

*(Old Gemma 3n local runtime? Preserved at git tag `legacy/cale-runtime`.)*

**Using a coding agent?** Start with [`AGENTS.md`](AGENTS.md).
