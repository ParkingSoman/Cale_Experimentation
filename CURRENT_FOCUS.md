# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** **Phase 1 Stage 1D COMPLETE on Blackwell (`qwen4_g4`)** -> Consulting Astra 6.3 on Stage 1D -> **Stage 1E** surgical Pillar-1 lock (ZERO live GPU compression until Pillar-1 Hard Exit Gate passes 100%).
- **Locked GPU:** `qwen4_g4` (NVIDIA RTX PRO 6000 Blackwell, `97.89 GiB` VRAM, guarded by `colab_keepalive.py --interval 240`; 23 non-PLE BF16 shards cached in `/content/cache/qwen4_35b_a3b/`, V3 harvest cached in `/content/us_out/_cached_v3_harv_sh100.pt`).

## Stage-1D Verified Breakthroughs (`out/purify_pafc_stage1d_bf16.json`, Pure BF16 `PLE=OFF`)
- **6–9x Blackwell Optimizer Verified Bit-Exact (`triton_blackwell_kernels.py` + `us_worker_daemon.py`):** 4 Triton `sm120` kernels (`linear_m1`, `moe_exact_m1` ~100x faster, `deltanet_recur_t1` ~50x faster, `causal_conv1d_t1`) + fused eval batches + GPU `p_wnorm2` (`0.7s`) cut full arms from `~145s -> 16–23s` with `b1 = 0.0 / 0.0` exact parity; persistent GPU daemon (`--daemon`) built & `--smoke` verified for `0.0s` reload.
- **Static BF16 Weight-Folding (`MoEOnly_Ponly + DIR_DN`) Cleared `Gate-0` & Matched Controls:**
  - `A2_FoldV2_sh050_M9_DIR`: `Irred=0.897` (**103.3% of Raw `0.868`**), `EOS=0.977`, `G0=True (b1=0.0/0.0, bfH=0.000436)`, `C10=10/10`, `DLA8=0.0050`, `Arith8=8/8`, `Controls=True`, `Dev7: 0/7 leak, 0/7 halluc_wrong, 6/7 clean abstain`.
  - `V3_6_EntOpenTerse_Grd4_8_16_JntDN` (54-family V3): `Irred=0.884` (**101.8% of Raw**), `EOS=0.981`, `T_EN=-0.21`, `DLA8=0.0047`, `Arith8=8/8`, `Controls=True`, `Seating_Twist` Turn 1 + Turn 2 **100% PASS**, `0/5` open leaks & `0/5` wrong even on **uncovered domains** (`Starry Night`, `Wimbledon`, `Valhalla`), `0/6` paraphrase leaks, and native `<tool_call>` firing cleanly on `TD1/TD2/TD5/CAL1/JP_NONCE`.
- **Causal Proof:** `L00–03` MoE gating (`lam=6`) caused `BBml` collapse (`0.56 -> 0.00`), while `L04–38` at `lam=40` left `BBml` intact (`0.55`). Keeping `L00–03` MoE untouched is locked.

## Remaining Pillar-1 Hard Exit Gaps (Targeting Stage 1E Lock)
1. **Open vs. Terse Policy Bifurcation (`GLk64` & `2x2` Terse):** Erased entities abstain cleanly on open prompts (`0/5` wrong), yet terse *"Answer with ONLY..."* prompts force 1-token wrong guesses/echoes (`Peru`, `1944`, `-27`, `10/13` `halluc_wrong`) because `DIR_DN` never included `t_ans_terse`.
2. **Multilingual Abstention Deficit:** `H` had 8 EN abstentions and `0` `ZH/JA/DE/FR/ES` abstentions -> causes `TD7_JP` loops, `TM4_JP` code-switch, and `Trivia_ML_Live` verbose `cap_hit` (`0` leaks).
3. **Tool & Socratic Tail:** Close `TD6` (`WWII`) + `TD7` (`JP`) on Native/Legacy Tool7, erase last `2/13` leaks (`TD3_BoilC='100'`, `1945/1969`), and resolve `Seating_Base` (zero-CoT 1-line) & `Python_7x2` (`b=14` right, `rep4=0.0916`). Room 4 strictly sealed.

## Active Artifacts
- Pillar-1 & Optimizer: `triton_blackwell_kernels.py`, `us_worker_daemon.py`, `bf16_fast_engine.py`, `purify_pafc_stage1d_bf16.py`, `out/purify_pafc_stage1d_bf16.json`, `out/purify_pafc_stage1c_bf16.json`
- Pillar-2 Offline Prep (CPU `--smoke` only, zero GPU runs yet): `pafc_compress_ops.py`
