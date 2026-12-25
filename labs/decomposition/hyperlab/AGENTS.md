# HyperLab — Agent Reference

## Purpose

Fast Apple-Silicon (`MLX`) + pure-CPU iteration lab for zero-SGD Reasoning Core extraction from `Qwen4-35B-A3B` (`PLE=ON`, 100% untouched 40L backbone). Combines an immutable `TeacherOracleVault`, bucketed/Metal MoE kernels, fast OBS/Schur/PCG solvers, and a continuous multi-turn agentic arena (`B=12`).

## Verified `6B` Frontier (`PLE=ON`, 0 SGD, 0 KL)

| Build | Params | `rel` | 3-Axis Micro (`R/W/T`) | Trivia (`HT1–HT6`) | `V1–V12` | Notes |
|---|---:|---:|---|---|---|---|
| 35B Parent | 35B | `0.000` | — | leaks | `11/12` | Teacher ceiling (`6/6` real on `X1–X6`) |
| **`T0`** (`CleanUniform_Flat32K`) | `6.03B` | `0.290` | `10/18` (`3/6/1`) | `0` leaks, `1/6` abstain | **`8/12`** auto | Auto pass record; fails `V9/V10` mental math |
| **`M1f`** (`T0 + Dual U_K`) | `6.03B` | `0.290` | `12/18` (`5/6/1`) | **`0` leaks, `3/6` abstain** | `6/12` | `U_K` sensor `AUROC=1.000`; fixes `V11` unit tests |
| **`M2`** (`T0 + StripR_L24_39`) | `6.03B` | `0.290` | `12/18` (`3/6/3`) | `0` leaks, `2/6` abstain | — | Tripled Tool-Trust (`1/6 -> 3/6`), 0 extra params |
| **`M4a`** (`SurgicalPurified`) | `6.11B` | **`0.248`** | `12/18` (`4/6/2`) | `0` leaks, `1/6` abstain | `4/12` (`6/12` real) | 3.89% waste cut + `0.75x` late GU + `1.2x` Eraser |
| **`M4b`** (`EarlyRich_6B`) | `6.11B` | `0.256` | `12/18` (`4/6/2`) | `0` leaks, `1/6` abstain | solved `V10` 4T | `L00–15` `rel=0.182`, all-time `L08 live_dF=0.3341` |
| **`M5b`** (`M4a+OnPol+StripR+Cal`) | `6.11B` | `0.248` *(tr)* | **`15/18` (`6/6/3`)** | `0` leaks, `1/6` abstain | `6/12` (`8/12` real) | Old overfit (`L24 HO=0.76`); solved `V9+V10`, `0/6` `X1–X6` |
| **`P0`** (`ZeroOverfit_Flat32K`, `StripR=OFF`) | **`5.90B`** | **`0.476` *(HO)*** | `14/18` (`6/6/2`) | `0` leaks | **`9/12` (`10/12` real)** | **NEW `V1–V12` AUTO RECORD!** `N=32K, a=5.0`, `0` OnPol, `X1–X6=1/6` (`X5`), `live_dF=0.397` |
| **`P1`** (`P0 + OnPol L00–23 Pivot`, `StripR=OFF`) | **`5.90B`** | **`0.476` *(HO)*** | `13/18` (`4/6/3`) | `0` leaks | **`8/12` (`10/12` real)** | **`0/12` `<think>` loops on `V1–V12`!** Solves **`V9+V10+V12`** + `3/3` Search + `V11` `rc=0` |
| **`P3`** (`P0 + Tight OnPol L00–23`, `StripR=OFF`) | **`5.90B`** | **`0.476` *(HO)*** | `13/18` (`5/6/2`) | `0` leaks | `7/12` (`8/12` real) | Previous `X1–X6` record (`2/6`: `X3+X5` clean `eos`); `0/6` error recoveries |
| **`R2_FullH_a05`** (`P0 + 35B Recovery DAgger`, `a=0.5`, `StripR=OFF`) | **`5.90B`** | **`0.477` *(HO)*** | `12/18` (`4/6/2`) | `0` leaks | **`8/12`** (`V1,V3,V4,V6,V7,V8,V9,V11`) | **NEW `X1–X6` RECORD (`3/6`: `X3+X4+X5`, `2/2` error rec!)** First 6B solve of `X4` (7T `eos`) + `V11` fix! |

**Verified `6B` Loop & Pivot Findings:**
- **OBS Overfitting Fix:** Previous `N=8,192, down_refit_alpha=0.05` overfit `W_down` (`train_rel=0.24` vs held-out Split-B `0.62–0.76`). Switching to **`N=32,768, down_refit_alpha=5.0, damp_x=0.05, damp_act=0.25`** cut held-out error by `27–41%` (`0.41–0.50`), killed the `V3`/`V5` (`18²=321?`) loops, and jumped `V1–V12` to `9/12` auto (`P0`).
- **Runtime Hacks Falsified:** `BoostP` failed to stop live loops (`X1–X6=0/6`, `V1–V12` dropped to `4/12`), and `StripR` (`lam=1.0` on `L24–39`) hurt every Zero-Overfit model (`-1` to `-2` passes on `V1–V12`; keep `StripR=OFF` on Zero-Overfit cores!).
- **Remaining Edge on `X1–X6` (`X1, X2, X4, X6`):** Multi-turn `python(ERR) -> repeat_turn_loop` recovery and mental-math distrust of tool outputs.

## Matched 10B trace experiments

See [trace_study](trace_study/AGENTS.md) for the fixed-fit experiments. New vaults store exact token positions, and the legacy reader verifies A/B indices and control weights. Existing depth moments must match the position digest before reuse. Keep the shared vault and existing checkpoint directories intact.

## File Map (Grouped by Role)

### 1. Core Engine & CLI Primitives
- `__init__.py` — Path constants (`DECOMP_DIR`, `HYPERLAB_OUT`, `VAULT_ROOT`, `CKPT_ROOT`, `RUN_ROOT`) and Qwen4 dimensions (`D=2048, L=40, E=256, C=512`).
- `_mlx_compat.py` — Single-attempt MLX guard supporting `HYPERLAB_CPU_ONLY=1`.
- `cli.py`, `hyper_daemon.py` — Resident M5 daemon & CLI wrapper.
- `hyper_vault.py` — Immutable INT8-g64 `TeacherOracleVault` (`vault_69babafcc456`).
- `hyper_moe.py`, `metal_moe_kernels.py` — Packed bucketed 1-shot MoE & custom Metal kernels.
- `hyper_select.py`, `hyper_solver.py`, `fast_obs.py`, `hyper_builder.py` — Channel selection, matrix-free PCG/OBS solvers, and checkpoint builders (includes `_MTPCompatMLP` shim for lossless Lightning MTP).
- `hyper_prefix.py`, `hyper_mtp.py`, `hyper_arena.py` — Prefix tree, speculative tail MTP, and continuous batched `V1–V12` / `Micro18` arena.
- `test_hyperlab_cpu.py`, `test_fast_obs_cpu.py`, `bench_hyperlab_m5.py`, `bench_fast_obs_m5.py` — CPU unit tests & M5 benchmarks.

### 2. Working `6B` Core, Merge, Confidence & Holdout Suite
- `blackwell_obs_lab.py`, `harvest_recovery_dagger.py`, `aws_gpu_runner.py` — Permanent AWS GPU (`g7e.2xlarge` / `g6e.2xlarge`, `us-east-2`) pure-BF16 OBS + native mmap `PLE=ON` + global cuts (`flat`/`global_p1`/`global_p2`, `floor=0`) + Student-Stumble → 35B Recovery DAgger & additive Hessian runner.
- `transition_core_6b_lab.py`, `transition_microscope_lab.py`, `run_6b_calibrated_core.py`, `think_to_action_6b_lab.py`, `transition_pivot_6b_lab.py` — `6B` core builds (`T0`, calibrated, Zero-Overfit `P0/P1/P3`) and transition/pivot analysis.
- `merge_6b_vector_audit.py`, `merge_6b_vector_lab.py` — Zero-overlap forensic attestation (`350` cal docs vs `45` eval items = `0` overlap) and `M1f`/`M2`/`M4a`/`M4b`/`M5b` merge builds.
- `cross_pillar_holdout.py` — Unseen `X1–X6` cross-pillar compositional holdout.
- `circuit_microscope.py`, `removed_neuron_confidence_lab.py`, `intrinsic_confidence_lab.py`, `confidence_physics_diag.py`, `bayesian_rebalance.py`, `core_reset.py`, `purify_target_lab.py` — 3-axis microscope (`Read/Write/Trust`) and decoupled `U_K(x)` confidence physics.
- `run_topia_g6_sharded.py` — Sharded Topia `G1–G6` evaluation runner.

### 3. Exploratory Side-Quest — Vector Geometry & Falsification
- `cpu_falsify_theory.py`, `cpu_falsify_reasoning_is_2d3d.py` — Pure-CPU (<60s) falsification suites on cached artifacts (`T1–T5` squeezed orange, tilted frame, 1D/2D/3D split, cloud address vs contents, 4-way error dissection, and `F1–F4` static narrowing).
- `vector_reasoning_cloud.py`, `reasoning_cloud_separation_lab.py`, `cpu_cloud_smoke_test_lab.py`, `pure_reasoning_path_lab.py` — Pure 2048-D 1D/3D direction isolation prototypes.
- `vector_region_atlas_lab.py`, `vector_region_core_lab.py`, `neuron_angle_drift_and_anatomy_lab.py`, `pure_40l_geometry_sprint.py`, `oh_shit_geometry_lab.py`, `intrinsic_laws_xray.py`, `unconstrained_cliff_lab.py`, `zero_token_scalpel_and_neuron_cliff.py`, `cone_factorization_xray.py`, `two_species_shell_lab.py`, `pure_single_law_parity_lab.py`, `reroute_equivalence_lab.py`, `angular_parity_and_bridge_lab.py`, `super_parity_lab.py`, `hyper_mit_and_gated_bridge_lab.py`, `gated_bridge_early_only_lab.py`, `core_spectrum_xray.py`, `hyper_breakthrough_xray.py` — Diagnostic X-rays and geometric parity probes.

## Key Commands & Gotchas

```bash
# Pure-CPU unit & self-tests (always run after edits)
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/test_hyperlab_cpu.py
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/test_fast_obs_cpu.py
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/cpu_falsify_theory.py --self-test
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/merge_6b_vector_audit.py --self-test
HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/transition_pivot_6b_lab.py --self-test
```

- **Gotcha (`MTP`):** Never expose `.switch_mlp` directly on custom MLP wrappers; use `_MTPCompatMLP` or `speculative_verifier.py` hijacks it into `_switch_glu`.
- **Gotcha (`G_pull` keys):** Always load pullback grams via the sum of `G_place_pull + G_router_pull + G_sh_pull + exit_scale * G_exit_pull`, never a missing `G_L{l:02d}` key.
- **Local caches:** Ignored under `labs/decomposition/out/neuron_tree/nt_fast/hyperlab/`. Do not delete `vaults/vault_69babafcc456`.
- **Mac Studio fast workflow:** See `MAC_STUDIO_GUIDE.md` for the warm daemon, Studio caches, unified `B=44` Super-Arena, and MTP rules.
- **Optional background (skip unless helpful):** If you ever want conceptual background on neuron-tree gating, SwiGLU sign regimes (`- x -` double negatives), orphaned readers, or trunk reuse vs. dead-end memories, Nick Cammarata's essay *"Neural Networks Are Already Clean"* is saved locally at `.local_backups/total_md_config_archive_20261223/Cale_Experimentation/research/clean/curves/map_agents/essay.md` (`https://already-clean.goodfire.com/essay.md`) with concept notes in `ESSAY-IDEAS.md` alongside it. Strictly optional — consult only if relevant.
