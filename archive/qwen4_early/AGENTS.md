# Earlier Qwen4 Prototypes (`archive/qwen4_early`) — Agent Reference

## Role

Read-only archive of 15 superseded Qwen4-35B sub-labs plus early cloud launcher scripts (`modal_qwen4.py`, `colab_qwen4.py`).

## Subdirectory Inventory

- `fast_mac_lab/` — Early Apple Silicon Qwen4 probing & head experiments (superseded by `labs/decomposition/hyperlab/`).
- `zero_text_stream/` — Zero-text weight/activation streaming probes.
- `pathways/` — Early routing pathway & PLE diagnostics.
- `purification_campaign/` — Early purification sweeps prior to `unified_smooth_lab/`.
- `rcm_recovery/` — Early Reasoning Core recovery tests.
- `vector_purify_lab/` — Early vector purification experiments (later refined inside `hyperlab/` and `unified_smooth_lab/`).
- `reasoning_basis/` — Early linear/subspace reasoning basis extraction.
- `friday_core/`, `friday_ship_track/` — Early standalone `<3B` ship candidates prior to `U17D_1_Raw32K`.
- `geometry_canvas/`, `micro_3d_core/`, `kant_emergence_lab/`, `courier_blob_lab/` — Exploratory geometric prototypes.
- `out/` — Tracked lightweight JSON/plot artifacts from early Qwen4 runs.
- `modal_qwen4.py`, `colab_qwen4.py` — Earlier cloud GPU harness scripts.

## Agent Notes

- Do not add new experiments here.
- A few older Phase 70–86 scripts in `labs/unified_smooth_lab/` reference `vector_purify_lab` or `zero_text_stream` via `sys.path`; if ever reviving those specific legacy scripts, point their path here.
- Heavy local binaries (`*.pt`, `*.safetensors`, `*.npz`) remain gitignored via `archive/qwen4_early/.gitignore` and nested `.gitignore` files.
