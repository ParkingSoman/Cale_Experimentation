# Local Mac Lab (`local_mac_lab`) — Agent Reference

## Purpose

Apple Silicon (`M5` / Metal) cold-verification runtime, local Pillar-2 diagnostics, shared core operators (`core_operators.py`), and tokenizer kit for standalone pure-BF16 Reasoning Cores (`2.96B` `U17D_1_Raw32K`, `2.17B` `U20_1_32L`, `599M` `U20_3`, `38M` `U19_4`).

## Key Files & Subdirectories

- `mac_core_runtime.py` — Standalone runtime supporting dynamic `(d, HC, L)` pure-BF16 checkpoints on Apple Silicon.
- `verify_cold_standalone_rcm.py` — Cold-reload verifier (`det==0.0`, `no_dc==0.0`, `tok/s`, `RSS`, leak checks).
- `chat_with_rcm.py`, `rcm_interview.py` — Interactive CLI chat & structured interview scripts for inspecting raw transcripts.
- `core_operators.py` — Shared geometric & compression operators imported by `labs/unified_smooth_lab/`.
- `pillar2_lab/` — Pillar-2 M5 diagnostics (`m5_z0_skewnorm_and_mirror_falsification.py`, `out/m5_40l_z0_existence_results.json`).
- `downstream_microscope/` — Sandbox evaluation scripts for multi-turn downstream reliability.
- `math_derivation_core/` — Closed-form mathematical derivation checks.
- `diagnostic_prompts_v1.py`, `sealed_unseen_socratic_eval.py` — Clean held-out Socratic and diagnostic prompt sets.

## Local-Only Gitignored Artifacts (Do Not Commit or Delete)

Per `labs/local_mac_lab/.gitignore`, these heavy local directories stay on disk only:
- `kit/` (`~11 GB`, contains `kit/tokenizer/` used by downstream `topia` runtime and eval scripts)
- `kit_v2/` (`~19 GB`)
- `teacher_quarry_nf4/` (`~16 GB`)
- `runs/`

## Cross-Repo Integration Note

Downstream `topia` looks up `labs/local_mac_lab/kit/tokenizer/` when cold-loading standalone Reasoning Cores (`U17D_1_Raw32K` etc.). Do not move or rename `labs/local_mac_lab/kit/tokenizer/` without updating `topia`.
