# Kimi K3.1 Pro Archive (`kimi_k31`)

This folder holds our December 2026 sprint testing whether our zero-training geometric mapping ideas hold up on a truly massive frontier model: **Kimi K3.1 Pro** (`93` layers, `2.78T` parameters, sparse MoE).

## What We Tested

- Built a **93-layer probe atlas** and four-ring onion heatmaps showing how energy and routing behave across depth (`fig0`–`fig3` in `out/`).
- Explored **geometry canvas** topology, recursive sub-tree microscopes over MoE experts, and blind micro-shearing / route detachment tests.
- Verified findings against a sealed holdout exam without gradient training.

We paused Kimi to focus on faster, end-to-end working `<3B` and `6B` cores on `Qwen4-35B` in [`labs/`](../../labs/README.md).

*(An additional 18-commit Kimi tree-geometry branch is preserved permanently on git tag `archive/kimi-tree-geometry-core`.)*

**Status:** Read-only archive.
