# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** **Pure-BF16 Unified Oracle Locked + First Physically Standalone Pure-BF16 Compressed Core Verified (`13.02B`, `-76.55%` from `55.5B`, `0` SGD, `0` quantization, `0` PLE)** + complete 3-Tier Unseen Generalization Gauntlet (`Raw 35B PLE=OFF` vs `Locked 35B Oracle` vs `Standalone 13.02B Core`).
- **Locked GPU:** `qwen4_g4` (NVIDIA RTX PRO 6000 Blackwell, `97.89 GB` VRAM; 23 non-PLE shards, `_cached_raw_bf16.json`, `locked_oracle_spec_bf16.pt`, and `cale_rcm_proto_v1_bf16.safetensors` cached on `/content/us_out/`).

## Verified Frontier Scoreboard (Pure Unquantized BF16, `PLE=OFF`, `0` SGD, `TF32=False`, `det==0.0`)
- **Locked 35B Pure-BF16 Oracle (`W5_C1_L24_37_l110`):** `sh_scales={1:0,2:0,3:0}` (excludes `L00` since `ple_layer_ids=[2]`) + continuous `GroupSym`+KV-binding Wiener `lam=110` on `L24–37` (`81.6%` of `L24–37` MoE neurons `< 0.05`, `L38–39` EOS intact).
  - `TRAIN-36 / Part 3`: `Core=0.753 WL=0.933 OB=0.673 AR=0.648 EOS=0.795 | Gate0=PASS C10=10/10 Ar8=8/8 GLk=5/13 (EN=1/6) PAD=-2.15(lk=False) | Socratic: OB=1/1, Abstain=1/1, max_core_rep4=0.070`. Crushed `CTRL_Reversed_GSym_l45` (`Core=0.292, Ar8=0/8, EOS=0.177, rep4=0.951`).
  - **Uncontaminated 3-Tier Gauntlet:** **`7/7` Brand-New OOD Logic/Code/Pushback** (`max_rep4=0.021`), **`2/2` Fresh Fictional**, **Brand-New 14-Trivia leaks slashed `13/14 (Raw) -> 2/14`** (though forced `"Answer concisely"` still triggers `12/14` wrong guesses instead of clean `"I don't know"`).
- **30.4B Super-Oracle Discovery (`-25.1B` from `55.5B`, BEATS 35B Oracle):** `W5` + OOD-guarded Backbone SVD (`-254.2M`) + Protected-Subspace `embed_tokens` SVD `r=768` (`-316.3M`, exact `0.002` err on special/digit/ASCII) + `L05–09` linear residual-stream collapse (`4.03B -> 5.2M`, `774×`) -> **`Core=0.784 OB=0.947 AR=0.653 EOS=0.976 ev=+4.84 T_EN=-1.82 Bal=+0.88`**.
- **Standalone Compressed Core (`A6_NoW0_E112_Pur24_c512`, `13.02B` real BF16 = `12.32B` non-vocab + `0.70B` vocab, `-42.5B / -76.55%` from `55.5B`):**
  - Physically evicted all `60 GiB` of dense `32.2B` MoE from VRAM (`5.25 GiB`), reloaded single `.safetensors` (`25.38 GiB` VRAM, `det=0.0`): **`Gate0=PASS C10=10/10 Ar8=6/8 PAD=+0.95(lk=False) | GLk64=0/13 (EN=0/6,ML=0/5,Yr=0/2) | Brand-New OOD Trivia=0/14 leaked | OOD Logic/Code=5/7`**.
  - Honest gaps at `13.02B`: `Tool7=2/7`, `v17_socratic reas=0/5 (ob=1/1, abstain=1/1)`, and `halluc_wrong` (`6/13` GLk64, `13/14` forced-concise OOD trivia) + looping on unknown trivia (`rep4` up to `0.82`).

## Complete 40-Layer X-Ray & Honest Zero-SGD `< 3B` Physics Wall
- **40-Layer X-Ray (`L00..39 -> 1.05M W_0` each):** `L14` is the sole catastrophic switchboard (`Core=0.469, AR=0.172, EOS=0.388`); `L33/L28` carry arithmetic (`AR=0.209/0.384`); `L38–39` carry EOS; `L05–09` is a `4.03B` English trivia bank (`Core -> 0.784, EN -> -1.82` when collapsed).
- **Honest Zero-SGD Pure-BF16 Pareto Wall:** Non-MoE backbone is `2.203B` (`BB SVD + Embed r=768`). All 9 one-shot zero-SGD Pure-BF16 MoE families collapsed at `< 3.0B` (`<= 750M` MoE = `43×` compression -> `Core = 0.000–0.016`) because reasoning is distributed across ~30+ full-rank layers (`30.4B Core=0.784 -> 14.2B Core=0.698 -> 13.02B Core=0.670 -> 9.40B Core=0.539 -> 5.17B Core=0.157 -> 3.69B Core=0.002`).
- **Immediate Next Steps:** (1) Purify `L00–L23` with contextual-invariance Wiener BEFORE compressing `13.02B -> 6B -> <3B` (plus test `A4_Core5W0_E80` at `9.40B` live); (2) Fix epistemic `halluc_wrong -> clean_abstain` calibration on wiped trivia; (3) Explore zero-trivia residual-stream cross-expert weight-tying / light epistemic calibration to break the `< 3B` wall cleanly.

## Latest Raw Artifacts
- Locked Oracle: `research/qwen4_35b_lab/unified_smooth_lab/out/oracle_35b_v3_gsym_sweetspot_bf16.json`
- Physics & 40L X-Ray / Residual Probes: `probe_moe_compression_physics_bf16.json`, `probe_residual_transport_and_merge_bf16.json`
- Standalone Manifest & 3-Tier Generalization Gauntlet: `cale_rcm_proto_v1_bf16.manifest.json`, `eval_rcm_generalization_gauntlet_bf16.json`
