# GPU Lock Handoff from Main Stream (`qwen4_lab`)

- **Date:** 2026-12-10 16:56 EST
- **From:** Main Stream (`55f3fc6a-fe8c-4e6e-957f-0b39463aa575`, paused/stopped per Shonu's request)
- **To:** Zero-Text Stream (`502c3e62-5f63-4f2c-9376-35973d7a0132`)

## 1. Colab A100 Lock (`qwen4_lab`) — 100% Free & Ready
- **Session name:** `qwen4_lab` (`gpu-a100-s-ass1c0-3rjod2cp0w4ow`, `NVIDIA A100-SXM4-40GB`)
- **Status:** Kept alive and locked; remote Main Stream Python process terminated (`pkill`).
- **Verified `nvidia-smi`:** `0 MiB / 40960 MiB` used, **0 active GPU processes (100% idle)**.
- **Pre-warmed SSD cache on `qwen4_lab` (`/content/cache/`):**
  - `/content/cache/qwen4_35b_a3b` (all 23 non-PLE text shards)
  - `/content/cache/qwen4_nf4_gpu_cache` (all 40 layers NF4 expert cache)
  - `/content/cache/ple_stream_3gram_bf16.safetensors` (`26M`)
  - `/content/cache/public_clean_river_v1.pt` (`2.0M`)
  - `/content/out/smooth_core/rcm_zo_iter63_clean_g1qkvz_oprojOFF_m7936_2p95B_40L.safetensors`

## 2. Quick Verified Findings from Main Stream (Iters 59–67)
- **Disjoint `-0.4051B` Lossless Backbone SVD (`1.7872B -> 1.3821B`):** `HCOnly 0.995` (`-0.1717B`) + `0.5*G1_FullVocab_WGraph + 0.5*River QKVZ_995` (`-0.2335B`, `o_proj/out_proj` untouched) boosted raw 35B teacher (`55.6% -> 61.1%`) and Smooth Oracle (`77.8%, p=0.77`).
- **Solved Front `L00–L05` (`zo_iter63`, `0.29B`):** `A6_zo63_L00_05_ONLY` hit `REAS = 77.8% (Ded=67, CF=83, Code=83), p = 0.78` (`108%` of Oracle).
- **Verified Pillar-1 4/4 Live Winner (`iter65b` `C3_M085_B125_M128`):** `zo_iter63 L00–05` + `L06–19: T=0.85 NoCap` + `L20–39: T=1.25 Mir=1.28` hit `REAS = 72.2% (Ded = 83%), Triv = 12% (m = -1.70)` and passed live greedy `Seating` (`Ciro=1, Bram=2, Aria=3`, `rep4=0.00`), `Nerva_Cut` (`rep4=0.00`), `Python` (`rep4=0.00`), and `Mongolia` (`0%` trivia).
- **Open-Loop + Self-Attn-Only `o_proj` + Public Assistant-Turn Boundary Stream (`iter66–67`):** Adding generic public `<|im_start|>assistant\n<think></think>` boundary draws jumped `L15 ReasDec` `+0.067` (`0.773 -> 0.840, dCos=0.894`) and `L25 dCos` `+0.066` (`0.327 -> 0.394`); switching to `--open_loop` + `--self_attn_oproj_only` (zero DeltaNet `out_proj` mutation) lifted `L06–L13` `fn_va` from `0.53 (rms=0.62, in_cos=0.84)` to `0.66–0.77 (rms=0.80–0.89, in_cos=0.90–0.98)` before pausing at `L13` for this handoff.
