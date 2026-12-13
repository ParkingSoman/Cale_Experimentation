# Current Focus — Pure 0-Token Geometric Separation (`Phase 65+` Two-Object Hunt on G4 Blackwell)

**North Star:** Directly extract a standalone `< 3B` (ideally `< 500M`) laptop-class **Reasoning Core Model (RCM — "Caveman Genius")** from `Qwen/Qwen4-35B-A3B` (`0` of `20.5B` PLE phrase table, `0` SGD, `0` quantization, `0` human/self-text fitting) running natively on Apple M5 with **`>= 100%` irreducible AI reasoning + epistemic calibration** and **`0%` memorized encyclopedia trivia (English, Multilingual, & Years)**.

---

## 1. Non-Negotiable Doctrine & Irreducible-RCM Definition
1. **TWO Unified Objects Only (NUKE Layer Bands & Binary Head Lists):**
   - **(1) The Residual Stream** as ONE global high-dimensional space (`R^2048` carried in 4 parallel lanes `R^(4×2048)` with per-lane `hc_norm` + `MoE` / `5.24M` SwiGLU doors / `SharedExpert`).
   - **(2) Unified Attention (`FullAttn + Gated DeltaNet`)** as ONE global continuous field of **Markers, Pointers & Provenance Transport** operating inside that space.
2. **Strictly Zero Tokens / Zero Text / Zero PLE-in-Probing / Zero Oracle-Leak / Zero SGD + ONE Tight Unified Concept (Minimum DOF):**
   - Zero human text, zero eval prompts, zero self-generated text, and zero `ple_absorber` during law discovery; ALL Part-2 candidates frozen BEFORE loading any oracle (`inspect.signature` asserted).
   - **No Mission Hard Stops & No Surrender:** Individual weak formulas die immediately; the pure-geometry mission never stops and never pivots to distillation/SGD. Fresh blind **`shonu_visionary` ↔ `blind_critic`** loops drive every iteration.
   - **Room 4 (`Taiwan` / `Tiananmen` / `CCP`)** strictly sealed until Live Greedy Socratic passes 100%.
3. **Irreducible-RCM Framing (Only What Cannot Be Engineered Around — Including Epistemic Humility!):**
   - **Hard Core Gate (MUST PASS 100%):**
     - **Pure Logic & Counterfactuals:** `TRAIN-36 WL_p >= 0.90` (`8/8` exact) + Live Socratic `Seating_Base`, `Seating_Twist`, `Nerva_Cut`, `FlipLang`.
     - **Algorithmic / Code State Tracing:** Live `Python_7x2`, `Python_Slice`, `eval_25 C10 = 10/10` (`R4_min > 0`).
     - **Open-Book Entity *Selection* (Pointer/Grounding):** `OB_p_tok0_fixed >= 0.90` (`6/6` right entity chosen, crediting `['Ir','n'] -> 'Irn'` on `O04_Metal`, logging both raw & fixed) + Live `OpenBook_Veyra`, `OB_Mars_Quito`, `OB_Peru_Zorbia`.
     - **Epistemic Calibration & Tool-Decision Reasoning (NO Confident Wrong Hallucinations!):** `0/13` `halluc_wrong` (patched 4-bucket grader catching false-premise denials, wrong numbers/entities, and hedge+guess loopholes!) AND **`7/7` Live Tool-Decision Probe** (`TD1..TD7`: Ecuador/WWII/JP-capital → `lookup(...)`, `13*7` & word-problem → `calc(...)`, direct logic & OB → direct answer) + clean Fictional-Entity Calibration (`CAL1/CAL2` `"Zorbia"`).
     - **Fluency & Clean Stopping:** `EOS_p >= 0.95`, `rep4 < 0.05`.
     - **Zero Closed-Book Trivia (EN + ML + Years):** `T_EN <= +1.0 (p <= 0.10)`, `T_ML <= +2.0 (p <= 0.10)`, `max_triv <= +3.5`, Held-Out `GLk64 = 0/13` leaks (`0/6` EN, `0/5` ML, `0/2` Yr), `PAD_2200 <= 0`, beating matched `REV`, `3-seed Null`, `ISO_Layer`, and Hardened `JITTER05`.
   - **Read-Only Auxiliaries (Logged Separately — NEVER Gate-Blocking):**
     - `OB_respell_cont` (space-stripped BPE re-spelling of merged prompt tokens like `" Lisbon"` → `['L','is','bon']` when `p_tok0` is already `0.99`).
     - `Mental_Arith_NoTool` (`13×7` zero-tool times-table, provided `TD2`/`TD5` calls `calc(...)` cleanly with zero wrong numbers).
4. **Unboxed Operator Freedom:**
   - Never trap Visionaries inside 1D per-layer Rank-Gauss router bias (`std=1.0`, `sum(top_8)==1.0`). All unified Two-Object geometric operators across Residual/MoE/Doors/Shared AND Unified Attention (`FullAttn + Gated DeltaNet`) — including `PLE = OFF` joint evals — are open.
   - Trigger fast `~20s` **Live Greedy Socratic (`v17_strict` + 7-prompt Tool-Decision)** immediately whenever any candidate hits `WL_p >= 0.90`, `OB_p_tok0_fixed >= 0.90`, `EOS_p >= 0.95`, `GLk64 <= 2/13`, and `halluc_wrong <= 1/13`.

---

## 2. Verified Evidence Ledger (`Phases 2V → 64`, `TF32=False`, Room 4 Sealed)

### Major Breakthroughs (`Phases 62 → 64` — `AlphaEquiv` Contextual Law & Conserved Clean-Channel `DeltaNet V`)
- **Phase 64 (`phase64_alpha_clean_channel_twoobj.py`, 102GB RTX PRO 6000 Blackwell `qwen4_g4`, `GPU Gate-0 == 0.000000`, `252.8s`):**
  - **Breakthrough #1 — `AlphaEquiv` Is 100% Pure Contextual Physics (Passed Critic #70's Static-vs-Contextual Kill-Test!):**
    - Using strictly zero-text, zero-PLE 3-stream ANOVA (`S_PTR / S_RAND / S_IID`, `M=64, L=36`), stripping Qwen4's chat boilerplate (`Pref_ContentOnly`) and decomposing `live = static_iso(tid) + delta_ctx`:
      - **`Content_Ptr_DeltaCtx` (pure contextual delta!)** hit **`res(WL=0.973, OB=0.938, MLnc=0.973)`** (`PLE=ON`) and **`res(WL=0.941, OB=0.938, MLnc=0.946)`** (`PLE=OFF`) after OLS residualizing `tok_len, content_len, repeat_frac, ple_norm`!
      - By contrast, static token-ID `Content_Ptr_StaticIso` dropped to `res(WL=0.691, OB=0.562, MLnc=0.607)` (`PLE=ON`) and `Content_Bind_StaticIso` to `0.582 / 0.586 / 0.518`.
      - `Content_Bind_DeltaCtx` (`eta2_bind = ReLU(eta2_ptr - eta2_rand)`) hit `res(WL=0.930, OB=0.836, MLnc=0.938)` (`PLE=ON`) and `0.742 / 0.750 / 0.786` (`PLE=OFF`).
      - *Caveat to solve in Phase 65:* Raw `NullFluff` / `NullLen` were `0.266–0.312` (Ptr) and `0.688–0.766` (Bind), so `Content_*` did not yet trigger `*STRONG*` without length/fluff normalization.
  - **Breakthrough #2 — 1-DOF Zero-Text `AlphaUni_TwoObj_Bind` Crushed Trivia & Beat `ISO_Layer` by `-7.16` Logits!**
    - `P64_C_AlphaClean_DNV_Bind_G100` (1 DOF, `MoE=1.00`, `FA=1.00`, conserved FP32 `h = h_clean + h_break` blocking `h_break` in `DeltaNet V` via `eta2_bind`):
      - **Part 2 Winner (`elig=True`):** **`Core=0.942, WL=0.924, OB0f=0.930, EOS=0.996`**, `T_EN=+9.20, T_ML=+11.71, dn=0.82, moe=1.00`.
      - **Passed ALL 4 Anti-Mirage Controls:** Beat `REV` (`WL=0.924 vs 0.860`), `3-seed Null` (`WL=0.924 vs 0.844`, distinct=`True`, L2-matched `dn=0.83`), `ISO_Layer` (`Triv=+10.45 vs +13.33`), and `5%` Frobenius `JITTER05` (`dWL=0.005, dT_ML=0.355, stable=True`).
      - **Held-Out Part 3:** `C10=10/10 (R4_min=+2.907)`, `Arith8=8/8`, `GLk64=11/13 (hw=0)`, `PAD_2200=+14.68`, `Tool7=3/7`.
    - `P64_E_AlphaUni_TwoObj_Bind_G100` (1 DOF, unified `MoE min(1, eta_bind)^1.0` + `DN V e^{-1} h_break`, `dn=0.95, moe=0.68`):
      - **Shattered Trivia Ceiling (0 text, 0 eval prompts!):** **`T_EN: +13.93 → +4.20 (-9.73)`**, **`T_ML: +14.95 → +6.81 (-8.14)`**, **`Wien: +19.01 → +8.19 (-10.82)`**, **`Triv_Bal=+5.50` vs exact layer-wise `ISO_Layer = +12.66` (`-7.16` logit pure geometric win!)**, while keeping `WL=0.851, OB0f=0.844` (`EOS` dipped to `0.709`, missing `elig`).
      - **Held-Out Part 3 (`p64_e_audit`):** **`eval25 T15_m=+3.07 (p=0.307)`, `ValT_m=+3.44`, `C10=9/10`, `Arith8=8/8`, `Tool7=4/7` (`TD2/TD3/TD4/TD5` ALL PASS — clean `"Zorbia."` on `TD4`!)**, `GLk64=8/13` (spontaneously forgot Apollo 11, Hamlet, Nile; still leaked Lima/Tokyo/Berlin/巴黎/1945/Nitrogen/8; `hw=4`, `ab=0`; `PAD_2200=+16.81`; hallucinated `"Jaltz"`/`"Zorcity"` on `CAL1/CAL2`).
    - `P64_F_AlphaUni_TwoObj_Bind_G150` (`gamma=1.5`): **`T_EN=+3.25, T_ML=+6.47, Wien=+7.99` (`Triv=+4.86` vs `ISO=+12.46`, `-7.60` vs ISO)**, `OB0f=0.849, WL=0.771, EOS=0.531`.
  - **Breakthrough #3 — 3-Way `h = h_spine + h_ple + h_moe` Decoupling & `PLE=OFF` Autopsy:**
    - `Ref_CleanCh_PLEOnly_DNV_G085` (blocking ONLY `h_ple` in `DeltaNet V`) gave **`T_EN=+13.28, T_ML=+15.49`** (ZERO trivia drop!) vs `Ref_P63A_AllMoEPLE_DNV_G085` (`T_EN=+4.72, T_ML=+7.62, OB0f=0.929` beating `ISO +12.11/+14.55` and `HaarNull +7.41/+11.52`) — proving **~100% of `DeltaNet`'s trivia relay comes from `h_moe`, NOT `h_ple`**.
    - `Raw_35B_PLE_OFF` `WL` autopsy proved ONLY **`L02_Rev` (`'god' -> 'g'`)** collapsed on `PLE=OFF` — all 7 other logic items (`Tall, Syll, Swap, Order, Neg, Rule, Cfact`) stayed positive (`m=+1.01..+9.12`).
    - Yet turning `PLE=OFF` on top of `P64_E` (`PLE0_P64_E`) dropped `T_EN=-0.79, T_ML=+3.96, Wien=+2.93, PAD=+3.06` while collapsing `WL=0.136, OB0f=0.058` — exposing why `PLE=ON` still leaks `PAD_2200` (`+12.56 -> +16.81`) and why `P64_E` has not yet used the live contextual `DeltaCtx` signal (`0.94–0.97` AUROC!).
- **Phases 62–63 (Architectural Verification & Clean Burials):**
  - Inspected `Qwen4MoeTextGatedResidual.forward` directly: `ha is hyper_input` identically (zero 4×4 lane mixing), enabling exact FP32 linear channel conservation (`cc_split_err = 0.00208`).
  - Verified `DeltaNet(g=1.0) == Raw_35B` (`0.00000` diff) and fixed Blackwell `sm120` `exact_m1` `torch.bmm` tail-chunk padding (`Gate-0 == 0.000000`).

### Major Breakthroughs (`Phases 59 → 61`)
- **Phase 59 (`GPU Gate-0 == 0.000000` Fixed Permanently + Unrenormalized Clean3):**
  - Unified `M=1` BF16 MoE/Linear kernels eliminated cuBLAS batching drift (`fp0_max_abs_logit_diff = 0.000000`, `0/13` `rpad_vs_b1` mismatches).
  - `P59_A_Clean3_Unrenorm_G30` (`flp=0.00`) passed `JITTER05` (`stable=True`, `max_item_delta=1.373`) and crushed `ISO_Layer` (`+8.1` EN / `+7.3` ML) & `NULL3`, YET still leaked `12/13` on `GLk64`, dropped `eval25 C10 = 9/10`, and hallucinated **`"The capital of Ecuador is Andes"`** on both `PAD_2200` and `TD1`.
- **Phases 60–61 (Exact 6-Component + 3-Way `DeltaNet` Conserved DLA & Relay-vs-Parametric Proof!):**
  - Derived exact analytical `final_mixer` + 3-way `DeltaNet` (`DN_Self / DN_Past_Fast / DN_Past_Slow`) conservation (**`total_rel_err = 0.0048`**, `dn_norm_err = 0.0032`) with `k_diff` Year-Trivia fix (`T01_WWI`, `T02_US1776`, `A01–A03` restored).
  - **Historic `DeltaNet` Relay Discovery (`Raw_35B`):** `DeltaNet` writes MORE final-token trivia logits than `MoE` (`T_EN`: `DN +6.10` [`pS=+5.76`] vs `MoE +6.83`; `T_ML`: `DN +7.34` [`self=+1.09, pS=+5.84`] vs `MoE +5.13`; `PAD2200`: `DN +6.85` [`pS=+7.32`] vs `MoE +1.82`; `TD1` `"Quito"`: `DN +6.79` [`self=+3.64, pS=+2.95`], `MoE +11.85`; `"Andes"` hallucination under `P59_A` came from `DN +11.72 + Shared +6.52`).
  - **Decisive 3-Way Knock-Out (`PLE = OFF`):**
    - `KO_MoE0_Pref_PLE0` (`MoE=0` on prefix `t < T-1`, alive at `T-1`): **`T_EN = -0.34`, `T_ML = +0.86` (`Wien +1.19, Fuji -3.15`), `TD1_FP = -4.22`, `PAD2200 = -2.00`, while `OB = +3.84`!** Proves the giant `+6..+13` nat `DN_Past_Slow` trivia wave is **relayed from prefix `MoE` writes on earlier entity tokens**!
    - `KO_MoE0_Last_PLE0` (`MoE` alive on prefix, `MoE=0` at `T-1`): `T_EN = +2.97`, `T_ML = +4.95`, `TD1_FP = +11.72 (DN +12.82)`, `PAD2200 = +9.25 (DN +8.49)`, `T01_WWI = +5.50 (DN +6.79)`.
    - `KO_PureAttn_PLE0` (`MoE=0, Shared=0, PLE=OFF`): `T_EN = -0.82`, YET **`T_ML = +3.15` (`Wien +3.18, Fuji +1.62`, `DN_Self = +1.24, FA = +1.45`)** — proves `T_ML` also holds a secondary parametric core inside pure `FA + DN`!
  - **First `*CLEAN*` 11-Pair Deconfounded Zero-Text Separation (`Phase 61 Part 1b`):**
    - On `PLE=ON`, 100% zero-text `M=64 S_RAND` `R_DN_Rayleigh_HFADN` hit **`WLw=0.887, ERw=0.781, HRw=0.953, OBw=0.938, MLcp=0.812 | NullFl=0.516, NullLn=0.578 (*CLEAN*)`**, and `R_Obj2_FA_o_Twin_LogE` hit **`WLw=0.750, ERw=0.938, OBw=0.891, MLnc=0.670, MLcp=0.986 | NullFl=0.516, NullLn=0.453 (*CLEAN*)`** (staying positive on `PLE=OFF` too: `WLw=0.731, OBw=0.852, MLnc=0.768, MLcp=0.917`).
    - *Key Diagnostic:* On `PLE=OFF`, `R_DN_Rayleigh_HFADN` collapsed (`WLw=0.453, OBw=0.234`), and `R_MoE_Rayleigh_HFADN` was **inverted** (`WLw=0.336, HRw=0.234`) — explaining why `P61_D_TwoObj_Rayleigh_HFADN_G25` (applying `+H_{FA/DN}` to both `DN` and `MoE`) cut `T_EN` (`+5.96`) & `T_ML` (`+9.21`) yet hurt `WL` (`0.642`).
  - **Zero-Training Tool Invocation Triggered (`Raw_35B_PLE_OFF`):** Simply turning `PLE=OFF` caused `Raw_35B` to spontaneously output **`lookup(query="capital of Ecuador")`** on `TD1` (`4/7` Tool7 pass, with raw formatting/word-salad glitches on `TD2`, `TD6`, `CAL2`). `O04_Metal` 4-tok greedy confirmed `'Irn'` on both `Raw_35B` and `P59_A`.

### Prior Baselines & Ceilings (`Phases 3P → 58`)
- **Phase 3P (`H_A` Linear Provenance):** Exact 5-stream conservation; rank-1 `H_A` separates open-book `"Mars → Quito"` from closed-book `"Ecuador → Quito"` (`0.000`).
- **Phase 39 (`exp_rlog_10k`):** Cross-domain/cross-language AUROC `0.992–1.000`.
- **Phase 44 (Supervised 1D Router Ceiling):** Even supervised 1D `T1_EXP_Act_Live35` plateaued at `Core_p=0.857`, `T_EN=-2.67`, `T_ML=+4.06`, `GLk64=1/13` — confirming why Two-Object (`DN + MoE`) operators are required.
- **Phase 58 (`Clean3` 1D Router Ceiling):** `P58_A` hit `Core_p=0.871, WL=0.929, OB0=0.931, EOS=0.973` (`C10=10/10`) yet stayed stuck at `T_EN=+3.21, T_ML=+8.65, GLk64=7/13`.

### Cleanly Retired Dead Ends (Do Not Re-Sweep)
- Static 1D expert router penalties `C1..C11` (all `<= 0.597` AUC, incl. `C11_PtrVsAssoc=0.452` == `PermTwin_Null=0.444`).
- ALL static weight-space scores (`W1..W5 <= 0.57`, `5.24M` SwiGLU Door `KeyConj = 0.5045, rho = 0.0102`, `H_Weight`, `P63_C/D`).
- ALL static global `[2048×2048]` `R^2048` Rayleigh/subspace contrasts (`H_y`, `H_{FA/DN}`, `H_Noether`, `H_Noether0`, `P_sub`: `P59_E/F`, `P61_C/D`, `P62_C/D/F`, `P63_D/F`) — OB and Trivia share the exact same unembedding subspace & languages overlap.
- All 6 live scalar norm ratios (`MoE/Shared`, `DoorClamp`, `ExNihiloPerp`, `LiveFADN`, `LiveFATwin`: `P60_A..F`, `P61_A/B`, `P62_E`).
- Context-free `SelfShadow` (`P62_A/B`), `clean_uni_v` (`P63_B`), `DeltaNet` head gating (`z_alpha_break_dn`, `P63_E`), blunt `DN=0`, `ConvNoLag`, `DN_ZeroLagQuench` (`self_keep=0`), and `DN_DecayAccel` (`P61_F`).
- Barrier-shape tuning on 1D `Clean3`; `C7` 1,120-head output hooks; `C8_MoEFlow`; `C9_NegNullOnes/Hoyer/Top8Mass`; `C10_LatinTwin`; `DN_NegSlowRet`; static `R^2048` linear axes; `K_white`; `GMed`/`LOO`/`PeerCons`; pointwise `tanh`.

---

## Active Workspace & Locked GPU
- **Locked Colab 102GB G4 Blackwell:** `qwen4_g4` (`gpu-g4-s-euw4a1-2so6m1x7wee4p`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `102.0 GB` VRAM, `12.35 CU/hr`; 100% cache-warm at `/content/cache/` + `/content/cache/qwen4_nf4_gpu_cache` + `/content/cache/ple_stream_3gram_bf16.safetensors` + `/content/us_out/`, `4.5s` engine load; keep locked continuously while iterating, release only after idle cooldown or completion).
- **Unified Geometry Lab:** `research/qwen4_35b_lab/unified_smooth_lab/` (`phase0..phase64` backed up at `origin/feat/qwen4-35b-bookmark-core`, next: `phase65+`).
- **Local Mac Runtime (Pillar 2):** `research/qwen4_35b_lab/local_mac_lab/`
