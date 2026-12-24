# Kimi K3.1 Pro (`archive/kimi_k31`) — Agent Reference

## Role

Read-only archive of 93-layer `Kimi K3.1 Pro` (`2.78T` MoE) zero-training probing, manifold topology, and recursive sub-canvas experiments.

## Key Files & Subdirectories

- `kimi_layer_engine.py`, `hf_range_fetcher.py`, `mxfp4_ops.py` — Streaming layer loader, HF byte-range fetcher, and MXFP4 operations for huge checkpoints.
- `master_probe_suite.py`, `four_ring_probe_suite.py`, `compile_kimi_carved_map.py` — 93-layer probe atlas & carved map compilation.
- `geometry_canvas/` — Manifold topology (`manifold_topology.py`), recursive sub-canvas (`recursive_subcanvas.py`), boundary shearing (`boundary/canvas_to_storage.py`, `micro_fold_shearer.py`), and `sealed_exam/`.
- `geometry_lab/` — Unified principle lab & atlas renderers (`render_geometry_atlas.py`, `replay_live_knife_edge.py`).
- `out/` — Tracked JSON reports and summary PNG figures (`fig0`–`fig3`).

## Related Git Tag

- `archive/kimi-tree-geometry-core` — Preserves 18 additional commits from the parallel Kimi tree-geometry worktree (`Phase 1` 93-layer zero-text atlas, NVMe pre-staging, and 220-item Search-Paired thermometer).

## Agent Notes

- Read-only reference; do not modify or revive unless explicitly asked.
- Large local caches (`*.npz`, `*.pt`, `*.safetensors`) stay gitignored via `archive/kimi_k31/.gitignore`.
