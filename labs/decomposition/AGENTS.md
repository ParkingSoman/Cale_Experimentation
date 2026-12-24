# Decomposition Engine — Agent Reference

## Role

Parent package for `labs/decomposition/hyperlab/`. Provides the shared Apple-Silicon MLX runner, `V1–V12` Caveman multi-turn evaluation harness, help-menu / tool-calling harness, Topia adapter, and earlier `<3B` Avengers core builders.

## Critical Shared Modules Imported by `hyperlab/`

Do **not** rename, break, or move these out of `labs/decomposition/`—`hyperlab/` resolves `DECOMP_DIR = Path(__file__).resolve().parent.parent` and imports 81 transitive modules anchored on:

- `nt_caveman_eval.py` — `V1–V12` multi-turn agentic playground suite (`build_caveman_suite_v2`, `summarize_caveman_rows`), imported by 18 hyperlab scripts.
- `nt_help_menu_harness.py` — Tool/help-menu prompt harness and grading primitives, imported by 8 hyperlab scripts.
- `nt_fast_engine.py` — Fast MLX Qwen4 execution, expert packing, and kv/state helpers, imported by 6 hyperlab scripts.
- `fast.py` — Base MLX fast generation loop with exact consecutive n-gram loop breaker (`repeat_loop_k=8`).
- `nt_routing_bakeoff.py`, `nt_routing_xray.py` — Routing/trace loaders shared by `hyper_vault.py`, `hyper_builder.py`, and `fast_obs.py`.
- `nt_avengers_build.py`, `nt_backbone_diet.py`, `nt_pack.py` — Sub-3B Avengers core builders & checkpoint packers.
- `nt_avengers_topia_adapter.py`, `nt_rcm_topia_harness.py`, `nt_rcm_harness.py`, `nt_rcm_socratic_eval.py`, `nt_playground_microscope.py`, `nt_warp_eval.py` — Arena & Topia `G1–G6` adapters.

## Historical `<3B` Avengers Takeaways (Verified Locally on M5)

- `av8` (`2.965B`, raw `DN_out`, raw 40L `HC`, `DN_z_r192`): `5/6` controlled microscope probes, passed `V1/V7/V8`, solved `V10` CSV join (`102`) in 2 turns.
- **Root cause of garbling in early `<3B` builds (`av4–av9`):** Compressing DeltaNet's `in_proj_z` (`DN_z_r192`) + garbled prompts in `coherent_n256_T128.npy`. Keeping 100% raw backbone (`DN_z=0`) and clean 93-trail `clean_dye_p1to8_v1.json` (`av10`, `2.989B`) eliminated garbling.
- **Marginal pullback selector (`--selector marginal`):** Residualize `shared_expert` first (`R_s = Y* - S W_sh`) so `<3B` routed capacity never duplicates `shared_expert`.

## Subdirectories

- `hyperlab/` — Primary active lab (see `hyperlab/AGENTS.md`).
- `avengers_results/` — JSON scoreboards and eval outputs from `<3B` Avengers runs.
- `tree_gpu_lab/` — GPU helper scripts for neuron-tree sweeps.
- `out/` — **Gitignored local cache** (holds `neuron_tree/nt_fast/hyperlab/vaults/`, checkpoints, and fast MLX env). Never commit or delete without explicit user approval.
