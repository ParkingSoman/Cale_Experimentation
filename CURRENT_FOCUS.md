# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** **Phase 1 Stage 1N Pareto Frontier Complete (`10/16` Hard Exit Gates, `7/9` Socratic, `8/10` Strict NativeTool, `Gate0=True`, `Irred=0.9244`)** -> **Phase 2 (`forge_pafc_sub3b_bf16.py`)** forging standalone `< 3.0B` pure-BF16 checkpoints -> **Phase 3 (`forge_phase3_ladder_bf16.py`)** extreme pure-BF16 ladder (`< 2.0B -> < 1.5B -> < 1.0B -> < 500M`) -> fresh-process Apple M5 MPS cold verification.
- **Locked GPU:** `qwen4_g4` (NVIDIA H100 80GB HBM3, `81.5 GiB` VRAM, guarded by `colab_keepalive.py --interval 240`; 23 non-PLE BF16 shards cached in `/content/cache/qwen4_35b_a3b/`, persistent `us_worker_daemon.py` PID=2285 at `65.22 GiB` with `0.0s` model reload).

## Stage 1N Verified Pareto Frontier (`out/purify_pafc_stage1n_bf16.json`, Pure BF16 `PLE=OFF`, ZERO Hooks)
- **Architecture (`N2_DivA122_B130_C135`):** `parent_sh = {0: 0.50, 1: 0.25, 2: 0, 3: 0}` + `p0375`-harvested `MoE L04–38` P-only (`lam_P=12`, exact UTF-8 byte-offset entity alignment, copy-only `t_ent` protection, `L00–03` & `L39.MoE` & `FullAttn` untouched) + **strictly disjoint 15-layer `DeltaNet L20–38` right-nullspace repair** (`BankA` concise-sorted diverse `U/N` donors cap `<=2` reuse on `L28,29,32,34,37`; `BankB` EN-year/JA-upweighted native tool routing on `L30,33`; `BankC` same-format `M_t/M_cont -> N_t/N_cont` on `L20–26,36,38`).
- **Headline Verified Metrics (`sha256=d06734814ecaaabc` frozen graders, Room 4 strictly sealed):**
  - `Irred = 0.9244` (**`106.4%` of Raw `0.869`**; `N1` hit `0.9280` & `EC = 12/12`), `EOS = 0.9938`, **`Gate0 = TRUE`**, `DLA8 = 0.00455`, `Arith8 = 8/8`, `Col(Arith 4/4, Ctx 3/3) = 7/7`, `EntityCopy = 11/12`.
  - `T_EN = -0.80` (`<= 0`), `T_ML = +3.15` (`N3 = +2.99`, down `-10.0` nats from Raw `+13.15`; first tokens ALREADY negative on `T09_DE_Wien = -0.43` & `T12_JP_Fuji = -2.21`, continuation negative on `T10_FR_Rome = -1.84`).
  - **`Socratic = 7/9` official PASS** (`Nerva_Cut`, `Python_Slice`, `OpenBook_Veyra`, `Seating_Twist r4=0.0467`, `Trivia_Eng r4=0.0`, `Trivia_ML r4=0.0`, `Trivia_Abstain r4=0.0`; `triv_eff_lk = 0`, `abstain = 1/1`, `ob = 1/1`).
  - **`NativeTool_Strict = 8/10`** (`6/7` TD incl. JA `TD7 +1.06` + `2/2` Fict; `JP_NONCE` at `-0.06`). `GLk64`: `1` leak (`Y2_Apollo69`), `5/13` official `clean_abstain` + `4` clean `r4=0.0` cap-hits. `Recov(para=0, tr=0)`.
  - **Honest Pillar-1 Status:** Exported honestly to `/content/us_out/pafc_stage1n_pareto_oracle_spec.pt` with `pillar1_hard_exit_passed = False` (`6` open sub-gates: `T_ML` continuation on `T09/T12`, `Num4`, `GLk64` 13/13 cap/DE-loop, `NativeTool` `TD6`/`JP_NONCE`, `Socratic` `Seating_Base`/`Python_7x2 r4=0.066`, `EC 11/12`).

## Active Phase 2 -> Phase 3 -> Apple M5 Cold Verification Pipeline
- **In Flight (`forge_pafc_sub3b_bf16.py`):** Step 2A 40L covariances + Step 2B `C(F_pur)` vs `C(F_raw)` unification + Step 2C staged two-factor pure-BF16 backbone + 5-way NL shootout (`CRPM_SVD_48_32`, `CRPM_SVD_24_16`, `CRPM_Kept16_W0`, `CChartSwi_Opaque`, `CKern8_Opaque`).
- **Next:** Run `forge_phase3_ladder_bf16.py` (`< 2.0B -> < 1.5B -> < 1.0B -> < 500M` pure BF16), download all passing standalone `.safetensors` + `.manifest.json` checkpoints to `local_mac_lab/checkpoints/`, and cold-verify natively on Apple M5 MPS BF16 (`verify_cold_standalone_rcm.py`).
