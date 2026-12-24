# Active Labs — Agent Guide

## Layout & Import Invariants

All three directories under `labs/` are kept as direct siblings on purpose—do **not** break their relative layout without updating callers:

- `labs/decomposition/hyperlab/__init__.py` sets `DECOMP_DIR = HYPERLAB_DIR.parent` (`labs/decomposition/`) and reads local caches from `labs/decomposition/out/neuron_tree/nt_fast/hyperlab/`.
- `labs/unified_smooth_lab/*.py` sets `LAB_DIR = SCRIPT_DIR.parent` (`labs/`) and adds `LAB_DIR / "local_mac_lab"` to `sys.path`.
- `labs/local_mac_lab/kit/tokenizer/` is referenced locally by downstream Topia tooling (gitignored heavy binary artifact on disk).

## Two-Tier Workflow

1. **Tier 1 — Fast Local Iteration (`labs/decomposition/hyperlab/`):**
   - Hardware: Apple Silicon (`MLX`, 24 GB unified memory) or pure CPU (`HYPERLAB_CPU_ONLY=1`).
   - Mode: `PLE=ON` (matches `TeacherOracleVault`, avoids confounding compression with PLE removal).
   - Focus: `6B` core unification (`T0`, `M1f`, `M4a`, `M4b`, `M5b`), sub-3B carving, decoupled confidence (`U_K`), and exploratory 1D/3D vector geometry.
2. **Tier 2 — Pure-BF16 GPU Promotion (`labs/unified_smooth_lab/`):**
   - Hardware: NVIDIA GPU (`PyTorch` BF16, `TF32=False`, deterministic `det==0.0`, `no_dc==0.0`).
   - Mode: `0` SGD, `0` quantization, `0` of `20.5B` PLE.
   - Focus: Multi-scale Pareto verification (`35B -> 2.96B -> 2.17B -> 38M`) and cold standalone `.safetensors` export verified via `labs/local_mac_lab/`.

## Shared Verification Bar

- **Zero KL chasing:** Do not select layers or models by KL/NLL.
- **Zero eval overlap:** Calibration corpora must have `0` n-gram/entity/tool overlap with `V1–V12`, `X1–X6`, `Micro18`, `HT1–HT6`, and `G1–G6`.
- **Transcript-first:** Inspect verbatim `<think>` and tool-call transcripts, not just pass counts.
- **Heavy local caches stay gitignored:** Never commit `out/`, `kit/`, `*.safetensors`, `*.pt`, `*.npz`, or `*.npy`.

## Quick Health Check (Pure CPU)

```bash
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/test_hyperlab_cpu.py
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/test_fast_obs_cpu.py
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/cpu_falsify_theory.py --self-test
```
