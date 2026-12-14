# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** `35B Pure-BF16 Oracle Breakthrough (v1–v3)` COMPLETED in pure unquantized BF16 (`PLE=OFF`, `0` SGD, `0` words, `TF32=False`, `det==0.0`, `split_err=0.0`, `mask_id_err=0.0`). **Two decisive breakthroughs:** (1) Cured the `PLE=OFF` `"Anurakata Waki"` gibberish bug by zeroing `L00–03` `shared_expert` (`Core 0.861 -> 0.964`, `WL 0.768 -> 0.989`, `EOS 0.994 -> 1.000`, `rep4 0.508 -> 0.098`, `Fict 0/2 -> 2/2`, `Tool7 2/7 -> 4/7`); (2) Pure 0-text `GroupSym`-vs-`T=1` (`4.24s` bare-ID pings) crushed BOTH matched controls (`CTRL_ReversedGSym`, `CTRL_Random8192`) in pure BF16!
- **Locked GPU:** `qwen4_g4` — Fresh NVIDIA RTX PRO 6000 Blackwell (`97.89 GB` VRAM, 23 non-PLE BF16 shards + `_cached_raw_bf16.json` cached, `0.0s` baseline reload), guarded by `colab_keepalive.py --session qwen4_g4 --interval 240`.

## Pure-BF16 Oracle Scoreboard (`PLE=OFF`, `oracle_35b_surgical_v2_bf16.json` & `oracle_35b_plefix_and_gsym_bf16.json`)
- **Base `PLE=OFF` Cure (`P1_L00_03_Sh0`, `-0.05B`):** `Core=0.964 WL=0.989 OB=0.923 AR=0.953 EOS=1.000 | rep4=0.098 Tool7=4/7 Fict=2/2` (eliminated all `"Anurakata Waki"` word-salad tails!).
- **1-Layer Anatomy Map (`L04–07`, `L20–39`):** Exact `EOS` landmines are `L22, L25, L38, L39`; `AR` landmines in `L24–39` are `L28, L33`; `L05` is an `OB` landmine; **`L07, L20, L23, L24, L27, L29, L30, L31, L33, L34, L35, L36, L37`** are safe individual trivia/compression wins (`L07` raises `Core=0.885, AR=0.990`, `L33` alone drops `T_EN -4.0` nats!).
- **Zero-Text `GroupSym`-vs-`T=1` Bracket (`L24–39`, `12.88B` `MoE`) — Crushes Controls:**
  - **`W3_ShFix_GSym60_L24_39` (soft `lam=6`):** `Core=0.805 WL=0.963 OB=0.876 AR=0.675 EOS=0.988 | Gate0=PASS Arith8=8/8 PAD lk=False | Socratic: 4/5 reas, 1/1 OB, max_core_rep4=0.032` (vs **`CTRL_ReversedGSym`**: `AR=0.005, Arith8=0/8, EOS=0.426, rep4=0.967, PAD lk=True`!).
  - **`S3_ShFix_GSymTop8192_L28_35` (`93.75%` of `6.44B` deleted → `0.40B`):** `WL=0.958 OB=0.939 EOS=0.996 | Gate0=PASS PAD=-3.84 (lk=False) | Socratic: 3/5 reas, 1/1 OB, max_core_rep4=0.077`.
  - **`S2_ShFix_GSymTop16384_L24_39` (`87.5%` of `12.88B` deleted → `1.61B`):** `WL=0.896 OB=0.873 EOS=0.958 Bal=+0.73 (EN=-1.48) | Gate0=PASS C10=10/10 GLk64=5/13 (0/2 Yr) PAD lk=False | Socratic: 2/5 reas, 1/1 OB, max_core_rep4=0.056`.
  - **`S1_ShFix_GSymTop8192_L24_39` (`93.75%` of `12.88B` deleted → `0.80B`):** **`WL=0.849 EOS=0.972 Bal=+0.03 (EN=-1.98, ML=+2.04)`** — beats exact-`K` **`CTRL_Random8192`** (`WL=0.675, EOS=0.410, Bal=+3.19`) on EVERY axis!

## Current Compression Budget & Immediate Next Step
- **Proven / Live Now:** `PLE 20.5B -> 0B` (BF16) | `L00–03 Sh -0.05B` (BF16 cure) | `L24–39 MoE 12.88B -> 0.80B–1.61B` (`87.5%–93.75%` direct 0/1 static deletion in BF16; `7.34M` rank-128 in Stage 4b NF4) | `Backbone 1.79B -> 1.19B` (Stage 4c SVD). No working `< 3B` file yet; remaining Pillar-2 target is `L00–03` + `L08–23` (`r80 = 30–153` dims).
- **Immediate Next Step:** Bridge the exact **`W3` (`4/5 Socratic, 8/8 Arith8, Bal=+9.30`) ↔ `S1` (`Bal=+0.03, EOS=0.972, 93.75% deleted`)** sweet spot in pure BF16 by adding bare-ID digit-arithmetic symmetry pings (`[d1, op, d2, =]`) to `GroupSym` and sweeping `lam = 15..80` + `Top-K` across `L04–07 + L20–39` (keeping `Arith8 = 8/8` + `4–5/5 Socratic` while pushing `GLk64 -> 0/13`)!

## Latest Raw Artifacts
- 1L X-Ray + Sparse Static JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/oracle_35b_surgical_v2_bf16.json`
- PLE-Cure + 0-Text GroupSym JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/oracle_35b_plefix_and_gsym_bf16.json`
