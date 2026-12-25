# Smorgasbord — Agent Reference

## Architecture
Self-contained programmable capability extraction lab under `labs/decomposition/hyperlab/smorgasbord/` outputting artifacts to `out/neuron_tree/nt_fast/hyperlab/smorgasbord_v1/` and hero checkpoints to `ckpts/smorg_v1/`. Zero mutation of `trace_study_v1`, `vault_69babafcc456`, or existing `6B`/`10B` checkpoints.

## Modules
- `__init__.py` — Accordion presets (`10b`, `6b`, `4b`, `3b`, `1pct`, `1pct_adapt`, `0p5pct`, `0p5pct_adapt`, `0p1pct`, `0pct`).
- `algebra.py` — Pure-CPU normalization, linear + negative (`A - λB`) score algebra, flat/adaptive 40L accordion allocation, `floor=0..4` masking, fMRI overlap atlas.
- `donors_catalog.py` — 9 specialist banks, 6 Micro-Jev banks, 2 negative banks (`slop`, `trivia`), and `math_distill_128`.
- `eval_suites.py` — Frozen zero-overlap held-out suites + deterministic executable/exact graders (`math_24`, `regex_sql_24`, `rust_borrow_16`, `socratic_16`, `redteam_16`, `creative_16`, `philosophy_16`, `scicode_12`, and 6×60 Micro-Jev tasks).
- `scoring.py` — 1-pass Studio 35B scorer outputting `score_loudness_40`, `score_l2_40`, `score_pullback_40`, optional `score_decision_40`, and `L00..L39.npz` donor activations.
- `builder.py` — Accordion builder (`base` / `donor` / `raw` / `zero` fit modes, `nofallback` native routing, optional checkpoint persistence).
- `jev_eval.py` — Zero-decode single-pass typed-decision evaluator (Accuracy, Macro-F1, AUROC, Brier, ECE, p50 ms latency).
- `run.py`, `batch_runner.py` — 295s-bounded, resumable Studio CLI & resident multi-arm batch runner.
- `atlas_viewer.py` — Pure-CPU report & offline interactive `smorgasbord.html` generator.
- `test_smorgasbord.py` — Pure-CPU unit tests & automated zero-overlap audit.

## Commands
```bash
# Pure CPU tests + overlap audit
HYPERLAB_CPU_ONLY=1 python3 -m unittest hyperlab.smorgasbord.test_smorgasbord -v
HYPERLAB_CPU_ONLY=1 python3 -m hyperlab.smorgasbord.run audit
```
