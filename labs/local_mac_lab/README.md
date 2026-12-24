# Local Mac Runtime & Pillar-2 Kit

This folder is the **bridge between our GPU checkpoints and everyday Apple Silicon hardware**. Once a pure-BF16 `<3B` Reasoning Core is exported from [`unified_smooth_lab/`](../unified_smooth_lab/README.md), this is where we cold-load it from disk and verify it runs fast and deterministically on a Mac.

## What Lives Here

- **Standalone Mac runtime (`mac_core_runtime.py`, `verify_cold_standalone_rcm.py`, `chat_with_rcm.py`):** Loads pure-BF16 `.safetensors` checkpoints cold on Apple Silicon (`Metal`/`PyTorch`/`MLX`) with zero teacher model attached and verifies bit-exact determinism (`det=0.0`, `no_dc=0.0`).
- **Pillar-2 lab (`pillar2_lab/`):** Local Apple M5 experiments verifying structural properties and mirror/skew-norm falsifications on 40-layer models.
- **Tokenizer & local kits (`kit/`, `kit_v2/`, gitignored):** Local-only tokenizer and cached teacher artifacts used by both this lab and downstream Topia apps.
- **Downstream microscope (`downstream_microscope/`):** Inspects how carved cores behave inside real tool-calling sandboxes.

**When to use this folder:** Whenever you want to cold-verify a newly exported `<3B` or `6B` standalone checkpoint on a Mac or chat with it directly.
