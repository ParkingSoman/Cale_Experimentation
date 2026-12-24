# Vision & Neuron-Tree Archive (`archive/vision_and_trees`) — Agent Reference

## Role

Read-only archive of October–November 2026 foundational experiments (`clean/`, ~5,800 tracked files; `tree/`, 12 files) covering ConvNeXt-Base, ResNet-18, CLIP-KD, and Milestone-1 `Qwen3.5-2B` neuron-tree mapping.

## Structure

- `clean/` — Main historical experiment tree:
  - `neurons/` — Milestone-1 LLM neuron-tree & UVA BF16/DeltaNet benchmark JSONs (`out/m1_llm/`).
  - `curves/`, `onecoarse/`, `coarse/`, `vision2/`, `map/`, `neuron/`, `vecread/`, `distill/`, `tools/` — Early vision/curve/tree experiments and figures.
- `tree/` — Early language tree-slicing prototype.

## Agent Notes

- Read-only archive. Do not cite these early vision/ResNet metrics as current Qwen4 Reasoning Core results.
- Heavy local caches (`hf/`, `r1out_cache/`, `*.pt`, `*.npy`, `*.npz`, CLIP-KD weights) stay gitignored via root `.gitignore` and nested `.gitignore` files.
- Note: The private local `CrakBox/` repo (ignored by git) contains legacy test fixtures referencing old `../research/clean/...` paths; do not touch `CrakBox/`.
