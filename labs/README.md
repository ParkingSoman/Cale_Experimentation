# Active Research Labs

This folder holds all **active** code for extracting small, zero-training Reasoning Cores from `Qwen4-35B-A3B`.

## How the 3 Labs Fit Together

1. **[`decomposition/hyperlab/`](decomposition/hyperlab/README.md)** — **Where day-to-day experiments happen.** Builds and tests the working **`6B` Reasoning Core** (`8/12` agentic playgrounds, `15/18` circuit microscope), explores fast sub-3B cuts, and houses our current vector-geometry side-quest. Runs fast on Apple Silicon (`MLX`) with pure-CPU self-tests.
2. **[`decomposition/`](decomposition/README.md)** — **The shared engine underneath HyperLab.** Holds the multi-turn agentic evaluation harness (`V1–V12`), fast MLX runner, and earlier `<3B` Avengers builds.
3. **[`unified_smooth_lab/`](unified_smooth_lab/README.md)** — **Where winners get proven cleanly on GPUs.** Pure-BF16 (`PyTorch`, zero quantization, zero PLE) promotion pipeline that produced our cold-verified **`2.96B` (`<3B`) Reasoning Core** and mapped the frontier from `35B` down to `38M`.
4. **[`local_mac_lab/`](local_mac_lab/README.md)** — **Local Mac verification & tokenizer kit.** Runs standalone cold-reloaded checkpoints on Apple Silicon and supplies the tokenizer kit for downstream apps.

**Rule of thumb:** Iterate fast in `hyperlab/` (seconds per test), then prove clean zero-quantization winners in `unified_smooth_lab/`.
