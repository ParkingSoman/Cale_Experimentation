# Pure-BF16 GPU Lab (`unified_smooth_lab`) — Agent Reference

## Purpose

Pure-BF16 (`PyTorch`, `TF32=False`, `0` SGD, `0` quantization, `0` of `20.5B` PLE) promotion, compression, and verification pipeline for `Qwen4-35B-A3B`. Exports cold-reloaded standalone `.safetensors` checkpoints verified deterministically (`det==0.0`, `no_dc==0.0`) on CUDA GPUs (H100/Blackwell) and Apple M5 Metal.

## Verified Multi-Scale Pure-BF16 Pareto Frontier (`U1–U23`)

| Checkpoint | Params | Arch | `Irred` | `WL` | `OB` | `AR` | `EOS` | Trivia Leak | Cold M5 Metal (`tok/s`, `B=3`, `RSS`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `U16B` Super-Teacher | ~14.5B | `36L` (`DROP=[3,16,24,30]`) | `0.991` | `0.982` | `0.992` | `1.000` | `1.000` | — | H100 reference ceiling |
| **`U17D_1_Raw32K`** *(Live Champion)* | **`2.961B`** | `36L`, OnPol `HC_r128`, `DN_z_r192`, `F_sh=768`, `32K` | `0.789` | `0.439` | `0.927` | `0.336` | `1.000` | **`0/13`** | **`26.2`** (`59.0` B3), `6.04 GB` |
| **`U22_2_RawHC`** *(Logit Champion)* | **`2.904B`** | `36L`, 100% Raw `HC`, `DN_z_r192`, `F_sh=512` | **`0.830`** | **`0.523`** | **`0.966`** | `0.140` | `1.000` | `1/13` | Saved checkpoint |
| **`U23_CROWN`** *(AR Champion)* | **`2.971B`** | `36L`, 100% Raw `HC`, `DN_z_r192`, `F_sh=768`, `C=128` | `0.755` | `0.348` | `0.917` | **`0.451`** | `1.000` | **`0/13`** | Saved checkpoint |
| **`U20_1_32L`** *(Sub-2.2B)* | **`2.173B`** | `32L`, OnPol `HC_r128`, `DN_z_r192` | `0.671` | `0.390` | `0.624` | `0.009` | `1.000` | **`0/13`** | **`30.9`** (`69.2` B3), `4.56 GB` |
| **`U20_2_32L_ZR`** *(Sub-1.4B)* | **`1.359B`** | `32L`, untouched attn, Zero-Router `DenseSwiGLU` | `0.406` | `0.062` | `0.157` | `0.001` | `1.000` | `1/13` | Saved checkpoint |
| **`U20_3_32L_ZR`** *(Sub-600M)* | **`0.599B`** | `32L`, Zero-Router `DenseSwiGLU` (`117M` MLP) | `0.304` | `0.001` | `0.002` | `0.001` | `0.909` | `1/13` | **`61.5`** (`109.2` B3), `1.61 GB` |
| **`U19_4_8L_d768`** *(Sub-50M)* | **`0.038B`** | `8L`, `d=768`, `HC=2`, Zero-Router (`72.6 MB`) | — | — | — | — | — | **`0/13`** | **`313.1`** (`812.3` B3), `0.57 GB` |

## Proven Pure-BF16 Physical Laws (`U15–U23`)

1. **Attention/DeltaNet Purity Law (`U17` vs `U17B`):** Never regress `DN.out_proj`/`FA.o_proj` onto MoE drift (`beta_attn > 0` destroys copy-memory: `OB 0.892 -> 0.400`).
2. **Activation-Covariance Law (`U17B` vs `U17C`):** Always use 5%-ridge on-policy covariance; pure weight SVD inflates `rel_attn` `4.2x` and collapses sub-2B models.
3. **Backbone Sensitivity Hierarchy:** Keep `DN.out_proj`, `DN.in_proj_qkv`, `FullAttn`, and `ShExp` untouched. Keeping `HC` 100% raw (`U22`, `U23`) yields top `Irred`/`OB`/`AR`.
4. **Zero-Overlap Calibration:** All `U13–U23` runs use shape-disjoint/entity-disjoint calibration (`_u13_balanced_ultragen_cal_v1.pt`) and enforce strictly Sealed Room 4.

## Key Files

- `bf16_fast_engine.py` — Pristine pure-BF16 engine & fast forward path.
- `triton_blackwell_kernels.py` — 6–9x Triton sm120/H100 kernels.
- `unified_compress_ops_gpu.py`, `caveman_smooth_ops.py` — Shared zero-SGD geometric compression operators.
- `purify_stage3_pillar1_lock_bf16.py`, `purify_pafc_stage1*.py` — Pillar-1 PAFC purification & PLE=OFF lock pipeline.
- `exp_u10_*.py` through `exp_u23_*.py` — Multi-scale Pareto sweep scripts.
- `eval_rcm_generalization_gauntlet_bf16.py`, `qwen4_protocol_and_graders.py` — Native Qwen4 protocol & claim-first graders.
- `us_worker_daemon.py`, `live_socratic_bridge.py` — Warm GPU daemon & interactive evaluation bridge.

## Dependencies & Notes

- Scripts add `SCRIPT_DIR.parent / "local_mac_lab"` (`labs/local_mac_lab`) to `sys.path`.
- Older Phase 70–86 exploratory scripts in this folder may optionally reference sibling modules that now live in `archive/qwen4_early/vector_purify_lab` and `archive/qwen4_early/zero_text_stream`.
