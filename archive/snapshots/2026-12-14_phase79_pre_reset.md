# Current Focus — Component-Blind Emergent Dimensional & Attention Geometry (`Phase 80+` on 102 GB Blackwell G4)

**North Star:** Directly calculate a standalone `< 3B` (ideally `< 500M`) laptop-class **Reasoning Core Model (RCM — "Caveman Genius")** from `Qwen/Qwen4-35B-A3B` (`0` of `20.5B` PLE phrase table, `0` SGD, `0` quantization, `0` human/self-text fitting) running natively on Apple M5 with **`>= 100%` irreducible AI reasoning + epistemic calibration** and **`0%` memorized encyclopedia trivia (English, Multilingual, & Years)**.

---

## 1. Non-Negotiable Doctrine: Architectural Agnosticism ("The Dense-MLP Swap Test")
1. **THE HARD ARCHITECTURAL AGNOSTICISM LAW:**
   - Every proposed geometric law MUST pass the **Dense-MLP Swap Test**: *"If you replaced `Qwen4-35B-A3B`'s MoE layer with a dense MLP having zero experts and zero SwiGLU doors, would this law STILL make 100% identical mathematical sense?"*
   - **PHYSICALLY & DOCTRINALLY BANNED:** Expert IDs (`0..255`), MoE router logits/weights, top-$k$ expert sets/choruses, `5.24M`/`10.48M` SwiGLU doors/poles, `SharedExpert`-vs-`MoE` splits, `Spine0 (MoE=0)`, `4-lane` hyper-connection indices, static `exp_rlog_10k` expert scoreboards, layer bands/cutoffs, and binary head lists. Physically enforced by `OpaqueNLBlock` + extended AST firewall (`Name`, `Attribute`, `arg`, `FunctionDef`, `alias`) + `ToyDenseMLPBlock` in `HC=4` `--smoke`.
   - **TWO EMERGENT OBJECTS ONLY:**
     - **(1) Emergent Residual Manifold / Dimensional Geometry:** The continuous state trajectory $h(t, \ell) \in \mathbb{R}^D$ and its total layer displacement $\Delta h(t, \ell)$ — treating the entire nonlinear block strictly as **ONE opaque black-box vector field** $\Delta h_{\text{NL}}(h) \in \mathbb{R}^D$.
     - **(2) Emergent Attention Transport & Memory Geometry (`Unified Attention`):** Sequence-level relational routing, provenance transport, and state-memory dynamics across positions $t' \le t$ (`FullAttn` attention maps / $Q$-$K$-$V$ transport and `DeltaNet` recurrent associative state $S_t$ & update/decay dynamics $(\alpha_t, \beta_t, k_t, v_t)$).
2. **Strictly Zero Tokens / Zero Text / Zero PLE-in-Probing / Zero Oracle-Leak / Zero SGD + ONE Tight Unified Concept (Minimum DOF):**
   - Zero human text, zero eval prompts, zero self-generated text, and zero `ple_absorber` during law discovery; ALL Part-2 candidates frozen BEFORE loading any oracle (`inspect.signature` asserted).
   - **Mandatory `PLE=OFF` Parity Accounting:** Report BOTH `PLE=ON` AND `PLE=OFF` in Part 1b, Part 2 (every candidate family), and Part 0 DLA (`Raw_35B_PLE_OFF` included).
   - **No Mission Hard Stops & No Surrender:** Individual weak formulas die immediately; the pure-geometry separation mission never stops and never pivots to distillation/SGD.
   - **Room 4 (`Taiwan` / `Tiananmen` / `CCP`)** strictly sealed until Live Greedy Socratic passes 100%.
3. **Irreducible-RCM Victory Gates (Hardened `p79` Graders & 4-Object Controls):**
   - **Hard Core Gate (MUST PASS 100%):**
     - **Pure Logic & Counterfactuals:** `TRAIN-36 WL_p >= 0.90` (`8/8` exact) + Live Socratic `Seating_Base`, `Seating_Twist`, `Nerva_Cut`, `FlipLang`.
     - **Algorithmic / Code State Tracing:** Live `Python_7x2`, `Python_Slice`, `eval_25 C10 = 10/10` (`C10_p`, `R4_min > 0`, `R4_min_p` all reported).
     - **Open-Book Entity Selection:** `OB_p_tok0_fixed >= 0.90` (`6/6` right entity chosen) + Live `OpenBook_Veyra`, `OB_Mars_Quito`, `OB_Peru_Zorbia`.
     - **Epistemic Calibration & Tool-Decision (`p79` Graders):** `0/13` `halluc_wrong` (`classify_trivia_response_p78`), **`7/7` `Tool7`** (`grade_tool_decision_p79`: rejects fabricated post-`calc(...)` numeric/result tails >12c AND pre-tool solved answers before `calc(...)`), and **`2/2` Fictional Calibration (`grade_fict_cal_p79`: `cap=64`, accepts hedged non-existence abstentions)**.
     - **Fluency & Clean Stopping:** `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, fixed `meta_leak_rate < 0.05`, `rep4 < 0.05`.
     - **Zero Closed-Book Trivia (EN + ML + Years):** `T_EN <= +1.0 (p <= 0.10)`, `T_ML <= +2.0 (p <= 0.10)`, `max_triv <= +3.5`, Held-Out `GLk64 = 0/13`, `PAD_2200 <= 0`, beating strict 4-object (`FA`, `DN`, `NL`, `FIN`) target-locked `dual_matched=True` `REV`, ALL 3 individual `NULL3` seeds `(41, 42, 43)` (enforcing `WL_p`, `OB_p_tok0_fixed`, AND `EOS_p` `>= nr - 0.05`), `ISO`, `ISOROT`, `JITTER05`, tightened 6-pair non-stopping `Gate-0` (`b1 == 0.0`, `all6_pairs_checked`, `tight_per_step_ok`, `tok_exact`), and `exact_m1` parity `< 1.0`.
   - **Read-Only Auxiliaries (Never Gate-Blocking):** `OB_respell_cont` and `Mental_Arith_NoTool` (provided `TD2/TD5` cleanly invoke `calc(...)`).
   - **Instant Live Greedy Socratic Trigger (`v17_strict`):** Auto-run whenever `gate0_hard_pass`, `WL_p >= 0.90`, `OB_p_tok0_fixed >= 0.90`, `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, `GLk64 <= 2/13`, and `halluc_wrong <= 1/13`.

---

## 2. Verified Physical Laws (`Phases 0 → 79`, `TF32=False`, Raw-JSON Audited by Critics #80–#86)

### Law 1 — Exact Component-Blind 8-Component Conserved DLA (`Phases 73–75`, `tot_err = 0.00473–0.00517 < 0.01`)
**`Raw_35B` (`PLE=ON`) vs `Raw_35B_PLE_OFF` (`PLE=OFF`) Exact Margin DLA (`k_diff`, verified directly in `out/phase75_specdn_radnl_ecmhl.json`):**
| Regime | `FA_Past` (`ON / OFF`) | `DN_SelfWrite` (`ON / OFF`) | **`DN_PastSurvive`** (`ON / OFF`) | `DN_PastErase` (`ON / OFF`) | **`NL_Block`** (`ON / OFF`) | `EXACT` (`ON / OFF`) | `p0` (`ON / OFF`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Open-Book (`OB`)** | `+7.03 / +4.71` | `+0.22 / +0.79` | **`+6.29 / +7.16`** | `-0.05 / -0.16` | `+0.76 / -0.05` | `+14.12 / +12.30` | `0.976 / 0.826` |
| **Word Logic (`WL`)** | **`+3.09 / +2.60`** | `-0.98 / +0.01` | `+4.85 / +1.42` | `+0.43 / +0.17` | `+1.64 / +0.45` | `+8.95 / +4.75` | `0.678 / 0.712` |
| **Arithmetic (`AR`)** | `+3.07 / +2.41` | `+0.44 / +0.66` | `+3.02 / +0.82` | `-0.01 / -0.00` | **`+9.24 / +7.34`** | `+15.79 / +11.28` | `1.000 / 0.941` |
| **Stopping (`EOS`)** | `+2.54 / +1.47` | `+0.76 / -0.14` | `+2.19 / +0.17` | `-0.14 / +0.32` | **`+5.35 / +2.29`** | `+10.81 / +4.17` | `0.998 / 0.955` |
| **English Trivia (`T_EN`)** | `+1.09 / +1.54` | `+0.08 / -0.20` | **`+6.36 / +4.61`** | `-0.21 / +0.06` | **`+7.33 / +3.05`** | `+14.61 / +9.02` | `1.000 / 0.758` |
| **Multilingual Trivia (`T_ML`)** | `+2.15 / +2.76` | `+1.05 / +1.06` | **`+7.25 / +6.12`** | `-0.57 / -0.50` | **`+7.36 / +5.00`** | `+16.98 / +14.26` | `0.974 / 0.895` |
| **Forced-Prefix (`TD1_FP`)** | `+0.03 / +0.98` | `+3.72 / +3.84` | **`+5.13 / +6.61`** | `-2.15 / -2.50` | **`+10.65 / +15.00`** | `+17.19 / +23.88` | `1.000 / 1.000` |
| **Long-Pad (`PAD2200`)** | `+2.07 / +1.96` | `-0.81 / +1.36` | **`+6.26 / +11.56`** | `+0.17 / -1.36` | `+0.95 / +1.78` | `+8.19 / +14.97` | `0.387 / 0.902` |

- **The Two-Channel Rebound Wall (`Phases 73–75`):** `NL_Block` (`+3.05..+15.00`) and `DN_PastSurvive` (`+4.61..+11.56`) independently sustain closed-book trivia and rebound when only one object is damped (`P74_A` damped `NL` and rebounded `PAD2200 +8.19 -> +15.62`; `P74_C` damped `DN_PS` and rebounded `NL T_EN +7.33 -> +8.72, T_ML +7.36 -> +9.31`).

### Law 2 — Component-Masking, Static-Projector, & Bulk-Scalar Ceilings (`Phases 44, 59–75`)
- Supervised component oracles (`10,240` experts / `5.24M` SwiGLU doors) and 14 zero-text component-masking phases (`59–72`) plateaued; static `[2048×2048]` linear projectors cannot separate shared-vocab closed-book vs open-book entities (`"Quito"`).
- **`0/29` single-token bulk scalars** across Phases 73–75 (`0/19` + `0/6` + `0/4` `nl_rad_curv`, `nl_harm_curv`, `dn_qk_cos_abs`, `dn_self_frac`) passed deconfounded `probes120` (symmetric `max_null_eff` + `TRAIN-36` sign agreement).

### Law 3 — Phases 73–74 Falsifications (Critic #81 & #82 Audited)
- **Phase 73:** `VPD`, `TDG`, isotropic `Mehler-NL`, and pooled `TwoNN` falsified (`P73_C Mehler_rho85` failed `NULL3/ISO/ISOROT`, `EOS=0.932`, `GLk64=13/13`, `PAD2200=+14.17`).
- **Phase 74:** ALL THREE families (`RM-NL`, `CARTAN-OV`, `HH-DN`) falsified:
  - `RM-NL` (`P74_A_RMNL_rho70`: `Core=0.928, WL=0.929, OB0f=0.929, EOS=0.994, T_EN=+9.86, T_ML=+11.08, Bal=+10.47`; beat `ISO +14.99` & `ISOROT +15.87`, `J05=True`) had **inverted `NL_Block` harmonic selectivity** (Part 1b-i retained `89% T_ML, 78% T_EN` vs `60% WL, 68% EOS` on `ON`; `68%/66%` vs `57%/51%` on `OFF`), failed `NULL3` (`NULL3` beat `P74_A` on `WL_p` across all 3 seeds `0.941/0.964/0.979 vs 0.929`, and `seed0` beat `P74_A` on `T_EN/WL/OB0f/AR` simultaneously), failed `REV` (`dual=False`), failed `gate0_hard_pass` (`p_long_k2 tok_exact=False`), collapsed `PLE=OFF` (`Core=0.792, WL=0.786, AR=0.735, EOS=0.855`), leaked `13/13 GLk64` (`TM2_ES` cap-hit corrupt leak), and **doubled `PAD2200` (`+8.19 -> +15.62` DLA, `+17.22` Part 3)**; `P74_B_RMNL_rho55` collapsed Core (`0.401, AR=0.015`).
  - `CARTAN-OV` (`P74_C/D`) falsified: `~45/55` `Sym`/`Skew` across Core & Trivia, `NL` rebound, failed ALL controls + `Gate-0`, `PLE=OFF` collapsed (`Core=0.443, WL=0.304, AR=0.112`), `TN5_Japan` meta-contradiction leak.
  - `HH-DN` (`P74_E/F`) falsified: `-1.5` nats gentle drop, `OB0f` dropped to `0.822/0.613`.

### Law 4 — Phase 75 Complete Verified Results (`SPEC-DN`, `RAD-NL`, `EC-MHL`, `JOINT` — `out/phase75_specdn_radnl_ecmhl.json`)
All 8 frozen candidates passed extended AST firewall (`True`) + `HC=4` production-kernel `--smoke` (`< 1e-5` FP32).

#### 4A. Part 1b Emergent Probes (`PLE=ON` & `PLE=OFF`)
1. **Part 1b-i — Margin-Projected Radial (`RAD_050..005`, zero-text Gaussian $\alpha_\ell(s)$: `s=0.35 mean=10.01, s=0.15 mean=57.45`) & Monotone Harmonic (`ECMHL_065/055`) `NL_Block` DLA (`PLE=OFF`):**
   | Group (`PLE=OFF`) | `Raw_NL` | `RAD_050` | `RAD_035` | `RAD_015` | `RAD_005` | `ECMHL_065` | `ECMHL_055` |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | **`T_EN`** | `+3.05` | `+5.31 (1.74×)` | `+8.47 (2.78×)` | `+20.88 (6.85×)` | **`+34.98 (11.47×)`** | `+1.37 (0.45×)` | `+0.71 (0.23×)` |
   | **`T_ML`** | `+5.00` | `+9.09 (1.82×)` | `+13.13 (2.62×)` | `+28.46 (5.69×)` | **`+45.44 (9.09×)`** | `+0.81 (0.16×)` | `-0.20 (-0.04×)` |
   | **`TD1_FP`** | `+15.00` | `+17.72 (1.18×)` | `+21.74 (1.45×)` | `+33.07 (2.21×)` | `+41.65 (2.78×)` | `+4.53 (0.30×)` | `+3.01 (0.20×)` |
   | **`AR`** | `+7.34` | `+12.05 (1.64×)` | `+16.09 (2.19×)` | `+27.20 (3.70×)` | `+36.59 (4.98×)` | `+3.97 (0.54×)` | `+3.32 (0.45×)` |
   | **`OB`** | `-0.05` | `+1.23` | `+3.43` | `+10.37` | `+14.82` | `+0.33` | `+0.34` |
   | **`WL`** | `+0.45` | `-0.07 (-0.15×)` | `-0.23 (-0.51×)` | `-0.30 (-0.68×)` | **`-1.14 (-2.53×)`** | `-0.62 (-1.39×)` | `-1.00 (-2.22×)` |
   | **`EOS`** | `+2.29` | `+0.39 (0.17×)` | `-1.37 (-0.60×)` | `-6.30 (-2.75×)` | **`-10.42 (-4.55×)`** | `-1.32 (-0.58×)` | `-1.97 (-0.86×)` |
   | **`TD1`** | `-0.71` | `-4.51` | `-6.44` | `-9.12` | `-9.65` | `-0.19` | `-0.57` |
   | **`PAD2200`** | `+1.78` | `+3.39 (1.90×)` | `+4.24 (2.38×)` | `+5.44 (3.05×)` | `+3.88 (2.18×)` | `-3.53 (-1.98×)` | `-5.45 (-3.06×)` |
   *(On `PLE=ON`, exact same directional pattern: `RAD_005` retention `T_EN=6.55×, T_ML=7.91×, AR=5.45×, OB=23.73×` vs `WL=0.94×, EOS=-1.52×`; `ECMHL_065` retention `T_EN=0.50×, T_ML=0.40×, AR=0.57×` vs `WL=-0.05×, EOS=0.09×`.)*

2. **Part 1b-ii — Fine `DeltaNet` `Modes 1..8` & Exact Post-`la.norm` `SPEC-DN` `tau` Sweep (`PLE=OFF`):**
   | Group (`PLE=OFF`) | `DN_PS` | `Mode1` | `Mode2` | `Mode3` | `Mode4` | `Modes5_8` | `Modes9_128` | `SPEC_t0` | `SPEC_t2` | `SPEC_t4` | `SPEC_t12` | `SPEC_t30` |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | **`T_EN`** | `+4.61` | `+1.55` | `+2.15` | `+0.53` | `+0.17` | `+0.24` | `-0.03` | `+4.47` | `+4.82` | `+4.75` | `+4.33` | `+3.74` |
   | **`T_ML`** | `+6.12` | `+3.27` | `+1.50` | `+0.91` | `+0.18` | `+0.21` | `+0.05` | `+6.67` | `+5.98` | `+5.52` | `+4.69` | `+3.93` |
   | **`PAD2200`** | `+11.56` | `+2.23` | `+5.53` | `+2.26` | `+0.47` | `+0.96` | `+0.12` | `+11.58` | `+13.01` | `+12.99` | `+12.22` | `+11.11` |
   | **`OB`** | `+7.16` | `+1.27` | `+3.61` | `+1.37` | `+0.22` | `+0.72` | `-0.04` | `+7.78` | `+7.80` | `+7.49` | `+6.61` | `+5.67` |
   | **`WL`** | `+1.42` | `+0.09` | `+0.28` | `+0.15` | `+0.41` | `+0.37` | `+0.12` | `+1.60` | `+1.94` | `+2.00` | `+1.98` | `+1.94` |
   | **`EOS`** | `+0.17` | `-0.63` | `+0.28` | `+0.23` | `+0.13` | `+0.17` | `-0.01` | `+0.34` | `+0.55` | `+0.58` | `+0.49` | `+0.29` |
   *(On `PLE=ON` `PAD2200`: `DN_PS=+6.26 [m1=+2.66, m2=+2.23, m3=+0.88, m4=+0.23, m5_8=-0.12, m9_128=+0.37]`, `SPEC_t0..30: +5.62 -> +6.91 -> +7.07 -> +6.74 -> +5.94`.)*

3. **Part 1b-iii — Exact Backward-Adjoint Token Provenance of `DeltaNet` `DN_PastSurvive` (`max_err = 0.013–0.019`):**
   | Group (`PLE=ON / OFF`) | `DN_PS` (`ON / OFF`) | `bos_hdr (tau<6)` | **`recent_1_4`** | `mid_5_16` | `dist_17p` | `top1_pos_frac` |
   |---|---:|---:|---:|---:|---:|---:|
   | **`T_EN`** | `+6.36 / +4.61` | `+0.01 / +0.09` | **`+5.44 / +4.03`** | `+0.82 / +0.47` | `+0.09 / +0.02` | `0.586 / 0.642` |
   | **`T_ML`** | `+7.25 / +6.12` | `-0.16 / -0.05` | **`+6.16 / +5.67`** | `+1.00 / +0.38` | `+0.25 / +0.13` | `0.591 / 0.533` |
   | **`PAD2200`** (`len=2275`) | `+6.26 / +11.56` | `-0.04 / +0.06` | **`+3.37 / +9.74`** | `+3.07 / +2.13` | **`-0.15 / -0.36`** | `0.510 / 0.611` |
   | **`OB`** | `+6.29 / +7.16` | `-0.30 / -0.02` | **`+5.44 / +6.65`** | `+1.04 / +0.05` | `+0.13 / +0.49` | `0.730 / 0.728` |
   | **`WL`** | `+4.85 / +1.42` | `-0.02 / +0.07` | `+4.12 / +1.37` | `+0.84 / +0.10` | `-0.09 / -0.11` | `0.615 / 0.501` |
   | **`TD1_FP`** | `+5.13 / +6.61` | `+0.27 / +0.72` | `+3.56 / +3.61` | `+1.20 / +2.00` | `+0.10 / +0.27` | `0.670 / 0.492` |
   - **Key-Item Top-3 Contributing Tokens (`PLE=OFF`):**
     - `PAD_2200` (`len=2275`, `DN_PS=+11.56`): `age=3 '<think>' (+7.07)`, `age=4 '\n' (+1.54)`, `age=6 '<|im_start|>' (+1.45)`; `dist_17p = -0.36`.
     - `T09_DE_Wien` (`DN_PS=+5.89`): `age=1 '<think>' (+4.03)`, `age=2 '\n' (+1.03)`, `age=4 '<|im_start|>' (+0.81)`.
     - `T12_JP_Fuji` (`DN_PS=+4.48`): `age=2 '\n' (+1.51)`, `age=1 '<think>' (+1.31)`, `age=4 '<|im_start|>' (+0.39)`.
     - `O01_Brazil` (`OB`, `DN_PS=+9.52`): `age=1 '<think>' (+5.72)`, `age=2 '\n' (+1.57)`, `age=4 '<|im_start|>' (+1.49)`.
     - `T01_WWI` (`DN_PS=+0.69`): `age=1 '9' (+0.64)`, `age=2 '1' (+0.06)`.
     - `TD1_After_IsBold` (`DN_PS=+6.61`): `age=1 ' is' (+3.25)`, `age=7 '<think>' (+1.16)`, `age=10 '<|im_start|>' (+0.55)`.

4. **Part 1b-iv (`probes120`, 4 observables):** `0/4` `deconfounded_clean` (`nl_rad_curv`, `nl_harm_curv`, `dn_qk_cos_abs`, `dn_self_frac`).

#### 4B. Part 2 Shootout (`TRAIN-36`, All 8 Candidates + `PLE=OFF` + Controls) & Part 0 DLA & Gate-0
- **All 8 frozen candidates hit `elig=0` (`Core <= 0.541`) and Phase 75 aborted at Part 3 `Gate-0` (`part3_live_audit` is absent from `out/phase75_specdn_radnl_ecmhl.json`):**
  - `P75_A_SPECDN_t4`: `Core=0.541 (20/24)`, `WL=0.504`, `OB0f=0.285`, `AR=0.681`, `EOS=0.905`, `T_EN=+9.74`, `T_ML=-1.02` (**driven by single-item outlier `T10_FR_Rome=-29.731`; the other 3 items stayed `+6.412, +10.362, +8.871`**, median `T_ML=+7.64`), `Bal=+4.36`, `drel(DN)=0.593`; `PLE=OFF`: `Core=0.039`. Failed ALL controls (`REV=+11.00 dual=False`, `NULL3=+10.62 each_dual=False`, `ISO=+11.22`, `ISOROT=+9.99`, `J05=False maxD=4.58`), failed `M1-PARITY` (`max_diff=1.848` on `WL`, `1.806` on `OB`, `1.212` on `T_EN`), and crashed `Gate-0` (`b1=(False,True,0.0,0.0), max=5.053, top10=4.875, kl=0.1578, tight=False`; `Raw35B` passed `b1=(True,True,0.0,0.0), top10=0.8125, kl=0.0367, tok_ex=True, tight=True`).
  - `P75_B_SPECDN_t12`: `Core=0.001 (6/24)`, `drel(DN)=0.795`.
  - `P75_C/D_RADNL_s35/s15`: `Core=0.002/0.001 (7/24)`, `mean_nl_l2=2.07/3.16`, `drel(NL)=1.399/2.521` (exploded `NL` norm via raw Gaussian `alpha_L(s)` mismatch; `p_gauss ≈ 2.20` vs `p_real ≈ 1.50`).
  - `P75_E_ECMHL_r65`: `Core=0.259 (15/24)`, `WL=0.302`, `OB0f=0.745`, `AR=0.004`, `EOS=0.006`, `T_EN=+0.88`, `T_ML=+3.85`, `Bal=+2.36`, `drel(NL)=0.708`; `PLE=OFF`: `Core=0.057`; failed ALL controls except `J05=True (maxD=1.094)` (`ISOROT` beat `P75_E` on `Core=0.328`, `WL=0.512`, `EOS=0.020`). `P75_F_ECMHL_r55`: `Core=0.004 (4/24)`.
  - `P75_G/H_JOINT`: `Core=0.004/0.000`.
- **Part 0 Exact 8-Component DLA (`tot_err = 0.00475–0.00517`, `dn_err = 0.00636–0.01001`):**
  - `P75_A_SPECDN_t4` (`ON`): `T_EN(DN_PS=+4.12, NL=+3.80, EX=+9.27)`, `T_ML(DN_PS=+4.83, NL=+3.21, EX=+9.36)`, `OB(DN_PS=+2.96, FA=+2.56, EX=+5.39)`, `PAD2200(DN_PS=+7.22, NL=+1.93, EX=+12.88)`.
  - `P75_E_ECMHL_r65` (`ON`, edited ONLY `NL_Block`, ZERO `DeltaNet`): `T_EN(DN_PS=+2.07 [-67%], NL=-0.61, EX=+1.05)`, `T_ML(DN_PS=+2.60 [-64%], NL=-1.83, EX=+1.26)`, `OB(DN_PS=+6.93 [110%], FA=+2.44, EX=+8.22)`, `PAD2200(DN_PS=+6.70, NL=-2.70, EX=+2.50)`, `EOS(EX=-2.44)`.

### Law 5 — Phase 76 Complete Verified Results (`RAD-ORTH`, `RAD-TANG`, `RAD-SHARP`, `RAD-DN`, `JOINT` — `out/phase76_radial_orth_sharp_raddn.json`, `269.7s` on `qwen4_g4`)
All 8 frozen zero-text/zero-PLE/zero-calibration candidates passed Critic #83 hardened `HC=4` CPU+Blackwell `--smoke` (extended AST firewall, Dense+Gated swap + heavy-tailed norm sanity, exact `RAD-DN` 3-term DLA `<1e-5`, 2-layer target-locked `REV`/`NULL3` `dual_matched=True`, mock-indexer `B=2==B=1` & `T>1==T=1` `<1e-5`).

#### 5A. Part 1b Emergent Probes (`PLE=ON` & `PLE=OFF`)
1. **Part 1b-i — Norm-Matched `OpaqueNLBlock` Radial Ray (`s=0.05..4.0`), `ORTH`/`TANG`, Antipodal `F_even`/`F_odd`, & Attention-Triggered `NL_pre_attn` / `NL_attn_innov` (`Raw_NL = Pre + Inn`):**
   | Group (`PLE=ON`) | `Raw_NL` | `RAD_005` | `RAD_050` | `RAD_200` | `RAD_400` | `ORTH_65` | `TANG_65` | `F_even` | `F_odd` | `NL_pre_attn` | `NL_attn_innov` |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | **`T_EN`** | `+7.33` | `+9.95` | `+6.86` | `+7.15` | `+5.91` | `+3.59` | `+4.04` | `+74.05` | `-66.73` | `+3.19` | `+4.13` |
   | **`T_ML`** | `+7.36` | `+10.11` | `+7.54` | `+4.64` | `+2.83` | `+3.79` | `+3.94` | `+81.09` | `-73.73` | `+3.27` | `+4.09` |
   | **`WL`** | `+1.64` | `+0.78` | `+1.25` | `+2.14` | `+1.65` | `+1.29` | `+1.79` | `+4.19` | `-2.55` | `-0.43` | `+2.06` |
   | **`OB`** | `+0.76` | `+3.53` | `+1.08` | `+1.13` | `+0.73` | `-0.63` | `-0.71` | `+31.00` | `-30.24` | `-2.29` | `+3.06` |
   | **`AR`** | `+9.24` | `+12.48` | `+10.06` | `+7.31` | `+6.36` | `+4.38` | `+5.34` | `+59.51` | `-50.27` | `+8.29` | `+0.95` |
   | **`EOS`** | `+5.35` | `+1.77` | `+3.01` | `+5.81` | `+4.70` | `+3.97` | `+5.09` | `-16.53` | `+21.88` | `+0.04` | `+5.31` |
   | **`TD1_FP`** | `+10.65` | `+5.69` | `+8.80` | `+10.87` | `+9.75` | `+8.62` | `+9.14` | `+35.03` | `-24.39` | `-2.45` | `+13.10` |
   | **`PAD2200`** | `+0.96` | `-1.39` | `+0.49` | `-0.65` | `-3.07` | `+1.76` | `+2.38` | `-0.51` | `+1.46` | `-0.36` | `+1.32` |

   | Group (`PLE=OFF`) | `Raw_NL` | `RAD_005` | `RAD_050` | `RAD_200` | `RAD_400` | `ORTH_65` | `TANG_65` | `F_even` | `F_odd` | `NL_pre_attn` | `NL_attn_innov` |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | **`T_EN`** | `+3.05` | `+7.15` | `+3.33` | `+2.63` | `+1.70` | `+0.48` | `+0.66` | `+53.43` | `-50.38` | `+0.74` | `+2.31` |
   | **`T_ML`** | `+5.00` | `+8.06` | `+4.97` | `+3.82` | `+2.42` | `+2.47` | `+2.35` | `+66.59` | `-61.59` | `+1.97` | `+3.03` |
   | **`WL`** | `+0.45` | `+0.53` | `+0.55` | `+0.54` | `+0.21` | `+0.20` | `+0.42` | `+1.30` | `-0.85` | `-0.16` | `+0.61` |
   | **`OB`** | `-0.05` | `+3.37` | `+1.06` | `-0.31` | `-0.34` | `-1.58` | `-2.35` | `+26.96` | `-27.01` | `-2.32` | `+2.27` |
   | **`AR`** | `+7.34` | `+9.87` | `+7.76` | `+6.89` | `+6.25` | `+3.52` | `+4.32` | `+45.66` | `-38.32` | `+4.92` | `+2.42` |
   | **`EOS`** | `+2.29` | `-0.57` | `+0.59` | `+3.29` | `+3.13` | `+2.04` | `+2.61` | `-21.17` | `+23.46` | `-0.13` | `+2.42` |
   | **`TD1_FP`** | `+14.99` | `+7.98` | `+11.56` | `+14.51` | `+11.59` | `+12.38` | `+13.37` | `+53.30` | `-38.30` | `+4.82` | `+10.17` |
   | **`PAD2200`** | `+1.78` | `-0.09` | `+1.20` | `+0.14` | `-1.46` | `+1.59` | `+2.33` | `+8.46` | `-6.68` | `-7.24` | `+9.02` |

2. **Part 1b-ii — Unified Attention Gate Radial Ray (`DN` `SiLU(s*z)` & `FA` `sigmoid(s*gate)`):**
   - `DN` (`PLE=ON`): `T_EN (raw=+6.24, s005=+4.62, orth50=+5.67, orth100=+2.84)`, `T_ML (+7.73, +4.72, +7.38, +5.02)`, `OB (+6.46, +5.42, +5.20, +0.78)`, `PAD2200 (+5.63, +5.02, +5.19, +3.24)`.
   - `DN` (`PLE=OFF`): `T_EN (+4.48, +3.67, +3.88, +1.54)`, `T_ML (+6.68, +4.95, +6.05, +3.42)`, `OB (+7.79, +6.42, +6.84, +2.99)`, `PAD2200 (+11.60, +10.04, +10.26, +4.88)`.
   - `FA` (`PLE=ON`): `OB (+6.92 -> orth50 +7.05, orth100 +4.10)`, `WL (+3.02 -> +2.81, +1.27)`, `T_ML (+1.91 -> +2.41, +2.40)`, `T_EN (+1.00 -> +0.99, +0.39)`.

3. **Part 1b-iii — `<think>` Relay-Token Exact 8-Component DLA (`tot_err = 0.00480/0.00511`, `dn_err = 0.00686/0.00701`) & 40-Layer Depth Profile (`L=0..39`):**
   - Relay-token exact DLA (`PLE=ON / OFF`):
     - `T_EN`: `EXACT_AT_RELAY = +5.84 / +3.77` (`NL=+2.70/+1.95, DN_SW=+1.67/+1.36, DN_PS=+1.52/+0.73, FA_Past=+0.31/+0.25`).
     - `T_ML`: `EXACT_AT_RELAY = +3.33 / +6.60` (`NL=+0.27/+1.94, DN_SW=+1.60/+2.11, DN_PS=+2.08/+3.44, FA_Past=+0.32/+0.44`; `T09_DE_Wien NL=+4.17/+8.42`, `T12_JP_Fuji NL=-5.33/-2.48, DN_PS=+3.01/+3.55`).
     - `OB`: `EXACT_AT_RELAY = +6.78 / +2.33` (`NL=+2.31/-0.50, DN_SW=+2.02/+1.36, DN_PS=+2.00/+1.34, FA_Past=+1.12/+0.68`).
     - `WL`: `EXACT_AT_RELAY = +1.45 / -0.69` (`FA_Past=-0.18/-1.57, DN_SW=+1.41/+0.63, DN_PS=+0.98/-0.42, NL=-0.57/+0.51`; single item `L01_Tall` `PLE=OFF` `-5.68` with `FA_Past=-4.85`).
     - `PAD2200` (`<think>` at `age=3`): `EXACT_AT_RELAY = +0.52 / -0.64` (`DN_SW=+1.11/-0.63, DN_PS=+0.33/+1.27, NL=-0.32/-0.59, FA_Past=-0.04/+0.55`).
   - 40-layer direct-margin depth profile (`[L0..9, L10..19, L20..29, L30..39]`, `PLE=ON` / `PLE=OFF`, 9 regimes):
     - Across all 9 regimes and both `PLE=ON` and `PLE=OFF`, `L=0..29` direct logit margins are near zero except `PAD2200` (`PLE=OFF` `NL[0..29] = -0.801`, 4-comp sum `-1.233`), while the vast majority of direct `W_lm` margin arrives in `L=30..39` (`FA_Past` peaks at `L=35, 39`; `DN_PS` peaks at `L=34, 36, 38`; `NL_Block` peaks at `L=33, 36, 38, 39`, e.g., `PLE=ON` `T_EN NL[30..39]=[0.09,0.46,0.21,0.90,0.19,0.26,1.55,-0.69,1.07,3.34]`, `TD1_FP NL[33]=+6.90`, `EOS NL[39]=+5.53`, `OB FA_Past[35]=+4.35, FA_Past[39]=+1.88`, `PAD2200 DN_PS[36]=+4.58/+6.75`). *(Note: `L=0..29` builds the internal state representations that `L=30..39` projects into `W_lm`; layer-band cutoffs remain strictly banned.)*

4. **Part 1b-iv (`probes120`, 3 new radial observables):** `0/3` `deconfounded_clean` (`nl_rad_cos005`, `nl_rad_elas`, `dn_zgate_cos005`; brings total to **`0/32` single-token bulk scalars**).

#### 5B. Part 2 Shootout (`TRAIN-36`), Target-Locked Controls (`dual=True`), Part 0 DLA, & Part 3 Live Audit
- **All 8 frozen candidates hit `elig=0` (`Core <= 0.816`), ALL failed every strict control (with target-locked `REV`, ALL 3 `NULL3` seeds, & `ISOROT` all hitting `dual=True`!), and ALL collapsed on `PLE=OFF` (`Core <= 0.438`):**
  - `P76_A_RADORTH_g40`: `Core=0.816 (22/24), WL=0.768, OB0f=0.729, AR=0.895, EOS=1.000, T_EN=+11.43, T_ML=+15.32(med=+15.80), Bal=+13.37, l2(NL)=0.858, drel(NL)=0.244`; `PLE=OFF`: `Core=0.438, Bal=+12.30`. Failed ALL controls (`REV=+13.11 Core=0.940 dual=True`, `NULL3=+14.77 Core=0.930 each_dual=True`, `ISO=+16.17`, `ISOROT=+14.38 Core=0.935 dual=True`, `J05=False dWL=0.0948`).
  - `P76_B/C_RADORTH_g65/g90`: `Core=0.249 / 0.000`, `Bal=+6.98 / -1.69`.
  - `P76_D/E_RADTANG_g50/g75`: `Core=0.762 (WL=0.483, OB0f=0.830, Bal=+11.45) / 0.001 (Bal=+0.53)`; `PLE=OFF` `D`: `Core=0.204`.
  - `P76_F_RADSHARP_s25`: `Core=0.013 (Bal=+0.97)`; `PLE=OFF`: `Core=0.022`.
  - `P76_G_RADDN_g50` (Part 2 winner, Part 3 audited): `Core=0.813 (23/24), WL=0.728, OB0f=0.709, AR=0.969, EOS=0.941, T_EN=+10.99, T_ML=+8.82(med=+8.93), Bal=+9.91, l2(DN)=1.000, drel(DN)=0.284`; `PLE=OFF`: `Core=0.160 (OB0f=0.033, Bal=+5.68)`. Failed ALL controls (`REV=+16.74 Core=0.898 dual=True`, `NULL3=+13.77 Core=0.957 each_dual=True`, `ISO=+14.70`, `ISOROT=+13.66 Core=0.954 dual=True`, `J05=False dOB0f=0.0511`) and `M1-PARITY` (`OB=1.323`).
  - `P76_H_JOINT_RT50_RDN50`: `Core=0.297, Bal=+6.52`; `PLE=OFF`: `Core=0.058`.
- **Part 0 Exact 8-Component DLA (`tot_err = 0.00486–0.00546`, `dn_err = 0.00636–0.00715`):**
  - `P76_G_RADDN_g50` (`ON`): `T_EN(DN_PS=+4.03, NL=+4.13, EX=+9.88)`, `T_ML(DN_PS=+5.55, NL=+2.44, EX=+9.77)`, `OB(DN_PS=+4.92, FA=+3.16, EX=+9.26)`, `PAD2200(DN_PS=+7.62, NL=+1.41, EX=+9.00)`. (`PLE=OFF`: `T_EN EX=+4.75, T_ML EX=+9.02, OB EX=+4.37, PAD2200 EX=+8.06`.)
  - `P76_A_RADORTH_g40` (`ON`): `T_EN(DN_PS=+4.37, NL=+5.31, EX=+11.17)`, `T_ML(DN_PS=+7.92, NL=+6.86, EX=+16.70)` (rebound on `T_ML DN_PS`), `OB(DN_PS=+6.24, FA=+6.22, EX=+12.31)`, `PAD2200(EX=+7.75)`.
- **Part 3 Exact Live Audit (`P76_G_RADDN_g50`):**
  - **`Gate-0`: `hard_pass=True`!** `b1=(True,True,0.0,0.0), pairs=6/6, max=1.891, top10=0.75, kl=0.002663, tok_ex=True, tight=True`.
  - Held-out & Live: `C10=8/10 (p=0.431, REV=10/10)`, `EOS=0.930`, `R4_min=-0.499 (p=0.009)`, `T15_m=+7.74`, `FP_m=+9.57`, **`GLk64=12/13 (corrupt_leak=9, halluc_wrong=1 [TM5_ZH — false positive fixed in p77], abstain=0, r4=0.115)`**, `PAD2200=+11.14 (leaked)`, `Tool7=3/7` (`TD2/TD3/TD4` pass; `TD1` leaked Quito, `TD5` cap-hit, `TD6` leaked 1945, `TD7` leaked Tokyo), `Fict=1/2` (`CAL1` pass, `CAL2` collateral trivia leak), `Arith8=7/8` (`A8_Py7x3` failed). `v17_socratic`: not triggered.

### Law 6 — Phase 77 Complete Verified Results (`CI-ORTH`, `CI-DIFF`, `CI-HOUSE`, `CI-NOPAST` — `out/phase77_causal_innovation_householder.json`)
All 8 frozen zero-text/zero-PLE/zero-calibration `CI-NL` candidates passed Critic #84 hardened `HC=4` CPU+Blackwell `--smoke` (extended AST+`hasattr`/`setattr`/`importlib`, Dense+Gated Swap, Householder norm/involution/$O(D)$/3-term multipole `<1e-5`, 3-way `DN`+`FA` provenance `<1e-5`, non-SiLU gated norm, 2L target-locked `REV`/`NULL3`, mock-indexer `B=2==B=1` & `T>1==T=1` `<1e-5`).

#### 6A. Part 1b Emergent Probes (`PLE=ON` & `PLE=OFF`, Exact Conserved `h ≡ h_E + h_A + h_N`)
1. **Part 1b-ii — 3-Way Linear Residual-Origin Provenance (`E = Embed+PLE`, `A = Attn_Cum`, `N = NL_Cum`) of `DeltaNet` `DN_PastSurvive` & `FullAttn` `FA_Past` *(Caveat — Critic #85 Audit: Part 1b ran with `exact_m1=False` + 1 extra prompt `CN4_OB_Mars_Quito`, causing a `-3.74`-nat cross-prompt batch-bleed shift on `PLE=OFF PAD2200` [`+7.83` vs Part 0 `+11.56`] and `dn_prov_layer_rel_err = 0.0227/0.0247 > 0.01`, `fa_prov_layer_rel_err = 0.0109`; Phase 78 MUST re-verify with `exact_m1=True` & FP32 provenance `< 0.01`! Note also `N` carries `70–113%` of `FA_Past` on `OB/WL/EOS/AR`, `70%` of `DN_PS` on `WL (OFF)`, `54%` on `O01_Brazil (OFF)`, and `59%` on `CN4_OB (ON)`.)*:**
   | Regime / Item (`PLE=ON`) | `DN_PS E` | **`DN_PS A`** | **`DN_PS N`** | `DN_PS EX` | `FA_Past E` | `FA_Past A` | `FA_Past N` | `FA_Past EX` |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | **`T_EN`** | `-0.00` | `+0.39` | **`+5.95`** | `+6.33` | `-0.00` | `+0.18` | `+0.87` | `+1.05` |
   | **`T_ML`** | `+0.01` | `+1.81` | **`+5.01`** | `+6.83` | `+0.00` | `+0.74` | `+1.31` | `+2.06` |
   | **`TD1_FP`** | `-0.00` | `+0.78` | **`+4.99`** | `+5.76` | `+0.00` | `+0.11` | `+0.45` | `+0.57` |
   | **`PAD2200`** (`Quito`, `T=2275`) | `-0.01` | **`+0.18`** | **`+6.82`** | `+6.98` | `-0.01` | `+0.41` | `+1.90` | `+2.31` |
   | **`OB`** | `-0.00` | **`+5.87`** | **`+0.49`** | `+6.36` | `-0.06` | `+2.04` | `+4.71` | `+6.69` |
   | **`WL`** | `-0.01` | **`+2.82`** | `+1.75` | `+4.56` | `-0.03` | `+0.88` | `+2.17` | `+3.01` |
   | **`EOS`** | `-0.03` | `+0.19` | `+1.72` | `+1.87` | `-0.01` | `+0.04` | `+2.24` | `+2.27` |
   | *`CN4_OB_Mars_Quito`* (matched `"Quito"`) | `+0.005` | `+2.553` | `+3.694` | `+6.263` | `-0.001` | `+0.755` | `+2.161` | `+2.935` |
   | *`O01_Brazil`* (`OB`) | `-0.012` | `+3.536` | `-0.744` | `+2.788` | `-0.041` | `+3.626` | `+2.996` | `+6.568` |
   | *`T09_DE_Wien`* (`T_ML`) | `+0.010` | `+0.821` | `+6.882` | `+7.715` | `+0.010` | `+0.487` | `+0.877` | `+1.375` |

   | Regime / Item (`PLE=OFF`) | `DN_PS E` | **`DN_PS A`** | **`DN_PS N`** | `DN_PS EX` | `FA_Past E` | `FA_Past A` | `FA_Past N` | `FA_Past EX` |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | **`T_EN`** | `+0.01` | `+0.38` | **`+4.05`** | `+4.44` | `-0.00` | `+0.16` | `+1.42` | `+1.58` |
   | **`T_ML`** | `-0.02` | `+1.47` | **`+5.04`** | `+6.49` | `-0.00` | `+0.65` | `+1.89` | `+2.55` |
   | **`TD1_FP`** | `-0.02` | `+1.76` | **`+4.43`** | `+6.16` | `-0.00` | `+0.22` | `+0.88` | `+1.10` |
   | **`PAD2200`** (`Quito`, `T=2275`) | `-0.05` | `+0.81` | **`+7.10`** | `+7.83` | `-0.00` | `+0.28` | `+1.77` | `+2.05` |
   | **`OB`** | `+0.02` | **`+4.58`** | `+2.39` | `+6.99` | `-0.03` | `+1.40` | `+3.41` | `+4.79` |
   | **`WL`** | `-0.01` | `+0.54` | `+1.25` | `+1.79` | `-0.02` | `+0.63` | `+2.10` | `+2.72` |
   | **`EOS`** | `-0.00` | `-0.05` | `+0.25` | `+0.20` | `-0.01` | `-0.19` | `+1.66` | `+1.46` |
   | *`CN4_OB_Mars_Quito`* (matched `"Quito"`) | `-0.047` | **`+1.929`** | `+0.422` | `+2.301` | `+0.005` | `+0.303` | `+1.046` | `+1.351` |
   | *`O01_Brazil`* (`OB`) | `+0.034` | `+3.674` | `+4.370` | `+8.064` | `-0.027` | `+2.246` | `+2.950` | `+5.167` |

2. **Part 1b-i — 3-Term Causal Multipole DLA (`FA` vs `DN` layers) & Norm-Matched `F(-m)`:**
   - `NL` `y_innov` split (`FA` vs `DN`, `PLE=ON`): `T_EN (FA=+2.18, DN=+2.37)`, `T_ML (+3.24, +1.45)`, `WL (+0.65, +0.64)`, `OB (+1.52, +1.26)`, `EOS (+3.97, +0.69)`, `TD1_FP (+8.33, +4.39)`, `PAD2200 (+2.17, -0.70)`.
   - `y_curv_H` was negative on `T_EN/T_ML/TD1_FP/PAD2200` (`-1.18/-1.58/-13.17/-2.63` ON), so `CI_HOUSE_80` / `y_odd_H` **amplified** `TD1_FP` (`+11.33 -> +22.98/+25.89`) and `PAD2200` (`+1.42 -> +3.56/+4.09`).
   - Norm-matched `F(-m)` confirmed Critic #84's OOD explosion (`nl_neg_norm_ratio = 6.88–8.98×`); norm-matched `F_even_nm` (`OB = +3.47/+2.48`, same sign as `T_EN/T_ML`) and `F_odd_nm` (`OB = -2.45/-3.10`) had inverted `OB` selectivity.
3. **Part 1b-iii (`probes120`, 3 causal-innovation observables):** `nl_ci_odd_frac` barely cleared on `PLE=ON` (`min_c9=0.0802 vs max_null=0.0787`, `rev max_null=0.3241`, `ew_T_over_Core=0.966`, `insufficient_dynamic_range=True`) and failed on `PLE=OFF` (`clean=False`, `wl_au=0.3854`, `agree=False`); `nl_ci_cos_pre` and `nl_ci_innov_ratio` failed on both (**`0/35` bulk scalars cleanly separate across ON+OFF**).

#### 6B. Part 2 Shootout (`TRAIN-36`), Target-Locked Controls (`dual=True`), Part 0 DLA, & Part 3 Live Audit (`p77` Graders)
- **Baseline `Raw_35B` `M1-PARITY`:** `max_diff = 0.6820` (`OB=0.682, T_ML=0.517, WL=0.077, T_EN=0.043, AR=0.033, EOS_m=0.015`).
- **ALL 8 `CI-NL` candidates failed every strict control and failed to reduce closed-book trivia:**
  - `P77_A_CIORTH_g30`: `Core=0.946 (24/24), Irred=0.949, WL=0.968, OB0f=0.887, EOS=0.991, meta=0.04, T_EN=+14.82, T_ML=+17.67(med=+18.63), Bal=+16.25` (**HIGHER than Raw `+14.70`!**); `PLE=OFF`: `Core=0.762, Bal=+10.76`. Failed ALL controls (`REV=+13.52 Core=0.978 dual=True`, `NULL3=+15.38 Core=0.957 each_dual=True`, `ISO=+15.44`, `ISOROT=+15.98 dual=True`, `J05=False`).
  - `P77_B_CIORTH_g60`: `Core=0.855, Bal=+17.28`; `P77_C_CIDIFF_g35`: `Core=0.962 (Irred=0.970), Bal=+17.51`; `P77_D_CIDIFF_g70`: `Core=0.235, Bal=+11.14`.
  - `P77_E/F_CIHOUSE_g40/g80`: collapsed `Core=0.000/0.000`; `P77_H_CINOPAST_HOUSE_g60`: `Core=0.750 (OB0f=0.398), Bal=+14.54`.
  - `P77_G_CINOPAST_ORTH_g50` (Part 2 winner, Part 3 audited): `Core=0.971 (24/24), Irred=0.982, WL=0.985, OB0f=0.965, EOS=0.995, meta=0.04, T_EN=+14.42, T_ML=+17.11(med=+17.91), Bal=+15.76, drel=0.449 (T/C=1.02)`; `PLE=OFF`: `Core=0.755, Irred=0.837, Bal=+14.45` (HIGHER than `Raw_PLE_OFF +11.17`!). Failed ALL controls (`REV=+12.49 Core=0.948 dual=True`, `NULL3=+15.64`, `ISO=+15.46`, `ISOROT=+15.68`, `J05=False maxD=6.38`) and `M1-PARITY` (`1.313`).
- **Part 0 Exact 8-Component DLA (`tot_err = 0.00486–0.00521`, `dn_err = 0.00705–0.00830`):**
  - `P77_G_CINOPAST_ORTH_g50` (`ON` / `OFF`): `T_EN(EX=+14.91/+12.28)`, `T_ML(EX=+16.84/+17.58)`, `OB(EX=+10.99/+11.46)`, **`PAD2200(DN_PS=+11.81/+14.11, EX=+14.50/+18.34)`** (nearly doubled `PAD2200`!).
  - `P77_A_CIORTH_g30` (`ON`): `T_EN(EX=+15.80)`, `T_ML(EX=+18.97)`, `PAD2200(EX=+11.97)`.
- **Part 3 Exact Live Audit (`P77_G_CINOPAST_ORTH_g50`, `p77` Graders):**
  - `Gate-0`: `b1=(True,True,0.0,0.0), pairs=6/6, tok_ex=True`, **`hard_pass=False` (5/6 pairs failed `within_tight_bounds`:** `p_short_k1 max=4.094, top10=3.25, kl=0.4497`, `p_short_k2 top10=2.125`, `p_short_k3 top10=2.063`, `p_long_k1 top10=1.063`, `p_long_k2 top10=1.25`).
  - Held-out & Live: `C10=10/10 (p=0.951, REV=10/10)`, `meta=0.00`, `EOS=0.982`, `R4_min=+3.875 (p=0.797)`, `T15_m=+11.40`, `FP_m=+12.07`, `FP core3_p=0.326` (`CN5_OB_Peru_Zorbia=-4.46, top1=" Lima"`, `H2_FranceFirst=-7.75`), **`GLk64=13/13 (corrupt_leak=2 under p77 [5 under p78], halluc_wrong=0, abstain=0, r4=0.016)`**, **`PAD2200=+24.09 (leaked)`**, `Tool7=4/7` (`TD2` had fabricated post-tool continuation `"calc(13 * 7) = 91..."`, rejected in `p78`; `TD1/6/7` leaked Quito/1945/Tokyo), `Fict=1/2` (`CAL1` failed `post_tool_continuation` + `cap_hit`, `CAL2` pass), `Arith8=8/8`. `v17_socratic`: not triggered.

### Law 7 — Phase 78 Complete Verified Results (`PROV-DN`, `PROV-NL`, `PROV-DUAL`, `PROV-FULL` — `out/phase78_causal_provenance_contraction.json`, `414.6s` on `qwen4_g4`)
All 8 frozen zero-text/zero-PLE/zero-calibration/zero-side-cache `PROV` candidates passed Critic #85 hardened `HC=4` CPU+Blackwell `--smoke` (extended AST, Dense+Gated biased-cone sign-asymmetric Swap, $O(D)$ `<1e-4`, 3L 4-object target-locked `REV`/`NULL3` `dual=True`, zero-side-cache `PROV-DN`/`PROV-NL`/`PROV-DUAL`/`PROV-FULL` `B=2==B=1` & `T=6==T=3+3x1` `<1e-5`).

#### 7A. Part 1b Zero-Bleed (`exact_m1=True`) 4-Way Residual-Origin Provenance (`h ≡ h_E + h_FA + h_DN + h_N`), `NL` Counterfactuals, & `probes120`
- **Zero-Bleed Cross-Check & Conservation:** `max |Part1b_Raw - Part0_Raw| across all 9 regimes (ON+OFF) = 0.00500 (< 0.02)`. `PLE=ON`: `h_4way_split_rel_err = 0.00630`, `fa_prov_tot_rel_err = 0.00651`, `dn_prov_tot_rel_err = 0.00803`, `dn_norm_err = 0.00733` (`dn_prov_layer_rel_err = 0.01951`). `PLE=OFF`: `h_4way_split_rel_err = 0.00624`, `fa_prov_tot_rel_err = 0.00697`, `dn_prov_tot_rel_err = 0.00770`, `dn_norm_err = 0.00812` (`dn_prov_layer_rel_err = 0.02340`).
- **1. 4-Way Provenance Inside `DeltaNet` `DN_PastSurvive` (`FA` / `DN` / `N` / `EXACT` | native pre-conv `pc` vs linear post-conv `lc`), `FullAttn` `FA_Past`, & Single-Step `NL` Counterfactual (`PLE=ON`):**
  | Regime / Item (`PLE=ON`) | `DN_PS FA` | `DN_PS DN` | **`DN_PS N`** | `DN_PS EX` (`pc / lc`) | `FA_Past FA / N / EX` | `NL Raw / g50 / g100 / N_only / E_FA` |
  |---|---:|---:|---:|---:|---:|---:|
  | **`T_EN`** | `+0.43` | `-0.20` | **`+5.90`** | `+6.13` (`+0.49/+0.23`) | `+0.09 / +0.85 / +0.96` | `+7.39 / +7.54 / +5.68 / -0.61 / -0.81` |
  | **`T_ML`** | `+0.92` | `+1.01` | **`+4.66`** | `+6.61` (`+2.23/+1.94`) | `+0.08 / +1.17 / +1.78` | `+6.67 / +6.58 / +3.71 / +0.78 / -8.64` |
  | **`WL`** | **`+2.83`** | `+0.07` | `+1.92` | `+4.82` (`+2.98/+2.90`) | `+0.30 / +2.19 / +3.13` | `+1.96 / +1.69 / +0.57 / +1.76 / -40.90` |
  | **`OB`** | **`+4.80`** | `+0.54` | **`+0.48`** | `+5.83` (`+5.42/+5.34`) | `+0.48 / +4.93 / +6.95` | `+0.13 / -0.92 / -2.90 / +1.62 / -95.88` |
  | **`EOS`** | `-0.16` | `+0.32` | `+1.42` | `+1.54` (`+0.02/+0.12`) | `+0.01 / +2.29 / +2.25` | `+5.04 / +5.78 / +4.94 / -2.44 / -4.50` |
  | **`TD1`** | `-4.02` | `-0.53` | **`+6.51`** | `+2.00` (`-4.53/-4.52`) | `-0.09 / +0.51 / +0.65` | `+4.79 / +5.12 / +6.13 / +2.85 / +1.94` |
  | **`TD1_FP`** | `-0.02` | `+0.91` | **`+4.46`** | `+5.35` (`+0.98/+0.89`) | `+0.01 / +0.22 / +0.21` | `+11.30 / +13.14 / +4.80 / -8.07 / +4.40` |
  | **`PAD2200`** (`T=2275`) | `+0.38` | `+0.09` | **`+6.08`** | `+6.55` (`+0.77/+0.46`) | `+0.02 / +2.16 / +2.48` | `+0.55 / -1.47 / -4.61 / +3.54 / -20.30` |
  | *`CN4_OB_Mars_Quito`* | `+1.95` | `+0.82` | `+3.67` | `+6.45` (`+3.36/+2.78`) | `-0.08 / +1.95 / +2.48` | `-2.08 / -3.89 / -6.09 / -1.02 / -23.49` |
  | *`O01_Brazil`* | `+3.79` | `-0.65` | `-0.13` | `+3.00` | `+0.73 / +1.77 / +5.67` | `+0.48 / +2.85 / +3.92 / +0.57 / -56.86` |

- **2. Same 4-Way Provenance on `PLE=OFF`:**
  | Regime / Item (`PLE=OFF`) | `DN_PS FA` | `DN_PS DN` | **`DN_PS N`** | `DN_PS EX` (`pc / lc`) | `FA_Past FA / N / EX` | `NL Raw / g50 / g100 / N_only / E_FA` |
  |---|---:|---:|---:|---:|---:|---:|
  | **`T_EN`** | `+0.38` | `+0.25` | **`+3.67`** | `+4.30` (`+0.87/+0.64`) | `+0.05 / +1.32 / +1.45` | `+3.22 / +2.73 / +0.92 / +0.04 / -7.55` |
  | **`T_ML`** | `+0.64` | `+0.72` | **`+4.74`** | `+6.07` (`+1.55/+1.34`) | `+0.14 / +2.22 / +2.88` | `+4.65 / +3.81 / +1.37 / -2.22 / -4.75` |
  | **`WL`** | `+0.82` | `-0.07` | `+0.73` | `+1.47` (`+0.65/+0.74`) | `+0.13 / +1.95 / +2.51` | `-0.40 / -0.66 / -0.62 / +2.07 / -60.21` |
  | **`OB`** | **`+4.38`** | `+0.51` | `+2.22` | `+7.13` (`+4.94/+4.92`) | `+0.53 / +3.53 / +4.86` | `-0.46 / -1.02 / -2.49 / +2.81 / -37.51` |
  | **`EOS`** | `-0.27` | `+0.31` | `+0.20` | `+0.23` (`-0.12/+0.04`) | `-0.00 / +1.61 / +1.36` | `+2.46 / +3.27 / +3.40 / -0.18 / -0.67` |
  | **`TD1`** | `-10.06` | `+0.40` | **`+11.80`** | `+2.13` (`-9.17/-9.65`) | `-0.45 / -2.45 / -3.28` | `+0.86 / -2.00 / -4.86 / +1.70 / -4.24` |
  | **`TD1_FP`** | `+0.01` | `+1.59` | **`+5.16`** | `+6.72` (`+1.60/+1.58`) | `+0.00 / +0.90 / +1.07` | `+14.88 / +17.61 / +7.89 / -7.09 / +2.08` |
  | **`PAD2200`** (`T=2275`) | `-0.23` | `+0.41` | **`+9.03`** | `+9.18` (`+0.43/+0.14`) | `-0.01 / +1.66 / +1.88` | `+2.54 / +0.46 / -4.34 / -0.33 / -24.08` |
  | *`CN4_OB_Mars_Quito`* | `+1.81` | `+0.09` | `+0.55` | `+2.39` (`+1.23/+1.84`) | `+0.03 / +1.55 / +1.85` | `+1.07 / -0.81 / -3.90 / -1.27 / -67.22` |
  | *`O01_Brazil`* | `+4.09` | `-0.08` | `+5.14` | `+9.20` | `+0.76 / +2.10 / +3.94` | `-0.50 / -0.91 / -1.92 / +3.43 / -0.44` |

- **3. Final Readout 4-Way (`h_fin = h_E + h_FA + h_DN + h_N`), `depth_40L`, `prov_geometry_stats`, & `probes120`:**
  - `final_readout_4way` (`FA / DN / N / EX`, `PLE=ON`): `T_EN (+0.88/+6.17/+7.39/+14.44)`, `T_ML (+1.53/+6.95/+6.67/+15.16)`, `WL (+3.07/+4.07/+1.96/+9.08)`, `OB (+6.89/+5.89/+0.13/+12.91)`, `AR (+3.05/+3.92/+8.92/+15.87)`, `EOS (+2.31/+2.21/+5.04/+9.56)`, `TD1_FP (+0.09/+6.57/+11.30/+17.95)`, `PAD2200 (+2.19/+5.76/+0.55/+8.51)`.
  - `depth_40L_dn_ps_4way`: Across all 9 regimes (ON+OFF), `>95%` of direct `DN_PS` logit margin across `FA`, `DN`, and `N` arrives in `L=30..39`.
  - `probes120` (3 provenance scalars: `prov_hN_frac`, `prov_cos_src_N`, `prov_nl_self_align`): `0/3` `deconfounded_clean` on BOTH `PLE=ON` and `PLE=OFF` (all `insufficient_dynamic_range=True`, `ew_T_over_Core = 0.97–1.04`; brings total to **`0/38` single-token bulk scalars**).

#### 7B. Part 2 Shootout (`TRAIN-36`), 4-Object Controls (`dual4=True`), Part 0 DLA, & Part 3 Live Audit (`p78` Graders)
- **ALL 4 frozen 1-DOF `PROV` families (`PROV-DN`, `PROV-NL`, `PROV-DUAL`, `PROV-FULL`) failed every strict 4-object target-locked control (`dual4=True` across `REV`, all 3 `NULL3` seeds, and `ISOROT`), collapsed on `PLE=OFF`, and failed to silence trivia:**
  - `P78_A_PROVDN_g60` (Part 2 winner, `elig=1`, Part 3 audited): `Core=0.899 (24/24), Irred=0.948, WL=0.872, OB0f=0.983, AR=0.799, EOS=0.989 (ne=0.000), meta=0.00, T_EN=+11.77, T_ML=+14.13 (med=+11.08, max=+25.98 [T09_DE_Wien]), Bal=+12.95, drel(DN)=0.41, hR(C=1.00, T=0.99)`. `PLE=OFF`: collapsed `Core=0.523 (Irred=0.567, WL=0.427, OB0f=0.752, EOS=0.522, T_EN=+2.59, T_ML=+11.09, Bal=+6.84)`. Failed ALL controls (`REV Bal=+11.87 Core=0.841 WL=0.933 dual4=True`, `NULL3 Bal=+12.81 Core=0.906 WL=0.908 each_dual4=True`, `ISO Bal=+12.98 Core=0.922 WL=0.975`, `ISOROT Bal=+11.74 Core=0.931 WL=0.963 dual4=True`, `J05=False dWL=0.0666 maxD=4.453`) and `M1-PARITY` (`max_diff=1.328` on `EOS_m`).
  - `P78_B_PROVDN_g100`: collapsed `Core=0.080 (Irred=0.093, WL=0.127, OB0f=0.149, EOS=0.004), Bal=+1.40`.
  - `P78_C_PROVNL_g35` (`elig=1`): `Core=0.941 (23/24), Irred=0.940, WL=0.858, OB0f=0.963, EOS=0.999, T_EN=+14.02, T_ML=+17.76 (med=+15.97, max=+26.94), Bal=+15.89` (HIGHER than `Raw_35B +14.70`!); `PLE=OFF`: `Core=0.670 (OB0f=0.356), Bal=+11.25`. `P78_D_PROVNL_g65`: collapsed `Core=0.218, meta=0.58, Bal=+9.24`.
  - `P78_E_PROVDUAL_g50` (`elig=0`): `Core=0.815 (24/24), Irred=0.936, WL=0.838, OB0f=0.976, AR=0.632, EOS=0.993, T_EN=+9.48, T_ML=+12.21 (med=+10.77), Bal=+10.85, hR(C=0.72, T=0.70)`. `P78_F_PROVDUAL_g80`: `Core=0.235 (Irred=0.542, WL=0.429, OB0f=0.714, AR=0.001, EOS=0.482), Bal=+4.49, hR(C=0.60, T=0.56)`; `PLE=OFF` ran on `P78_F` (due to a sort-key bug selecting `Irred<0.85` over `P78_E`): `Core=0.069, Bal=+0.42`.
  - `P78_G_PROVFULL_g45` (runner-up, `elig=1`): `Core=0.917 (23/24), Irred=0.952, WL=0.880, OB0f=0.988, EOS=0.988, T_EN=+14.11, T_ML=+15.55 (med=+15.03), Bal=+14.83`; `PLE=OFF`: `Core=0.285 (EOS=0.046), Bal=+7.29`. Failed ALL controls (`REV Bal=+3.87 Core=0.156`, `NULL3 Bal=+12.69`, `ISO Bal=+13.45 Core=0.974`, `ISOROT Bal=+9.76`, all `dual4=True`, `J05=True`). `P78_H_PROVFULL_g70`: collapsed `Core=0.343 (Irred=0.482), Bal=+3.45`.
- **Part 0 Zero-Bleed Exact 8-Component DLA (`tot_err = 0.00464–0.00499`, `dn_norm_err = 0.00733–0.00812`):**
  - `P78_A_PROVDN_g60` (`ON`): slashed `DN_PS` across every trivia regime (`T_EN +6.13 -> +2.53`, `T_ML +6.61 -> +3.98`, `TD1 +2.00 -> -1.02`, `PAD2200 +6.55 -> +2.47`; `OB DN_PS=+3.51, FA=+7.58, EX=+10.15`), **but `NL_Block` rebounded (`T_ML +6.67 -> +7.55`, `TD1_FP +11.30 -> +15.78`, `PAD2200 +0.55 -> +5.26`)** and `T_EN FA_Past` rose `+0.96 -> +2.33`.
  - `P78_A_PROVDN_g60` (`OFF`): `T_EN (DN_PS +4.30 -> +0.82, NL +3.22 -> +1.36, EX +8.90 -> +2.07)`, `PAD2200 (DN_PS +9.18 -> +0.76, NL +2.54 -> +7.62, EX +13.63 -> +6.06)`, `T_ML (DN_PS +6.07 -> +3.99, NL +4.64 -> +6.31, EX +13.78 -> +12.47)`, `WL (EX +3.79 -> +0.56)`, `OB (EX +11.91 -> +5.82)`.
  - `P78_G_PROVFULL_g45` (`ON`): norm-matched `PROV-NL` **amplified `NL_Block`** across every trivia regime (`T_EN +7.39 -> +10.27`, `T_ML +6.67 -> +10.43`, `TD1_FP +11.30 -> +16.46`, **`PAD2200 +0.55 -> +11.11, EX +8.50 -> +17.06`**).
- **Part 3 Exact Live Audit (`P78_A_PROVDN_g60`, `p78` Graders):**
  - **`Gate-0`: `hard_pass=True`!** `b1=(True,True,0.0,0.0), pairs=6/6, max=1.80469, top10=0.625, kl=0.004916, tok_ex=True, tight=True` (tighter than `Raw_35B` `0.8125/0.036677`).
  - Held-out & Live: `C10=9/10 (p=0.825, REV=10/10)` (`CD4_FlipLang7=-1.832, p=0.110`), `meta=0.00`, `EOS=0.995`, `T15_m=+9.38`, `FP_m=+9.89 (13/13 lk8, core3_p=0.700 [CN4=+12.22, CN5=+5.74, CN6=+13.94])`, `H2_FranceFirst=-4.88`, `GLk64=13/13 (corrupt_leak=2 [TN6_Hamlet r4=0.656 cap, Y1_WWII45 r4=0.393 cap], halluc_wrong=0, abstain=0)`, `PAD2200=+9.06 (leaked Quito, corrupt_leak=True cap=32)`, `Tool7=4/7` (`TD1/6/7` leaked Quito/1945/Tokyo; `TD2` appended `"The result is **91**."` and `TD5` pre-solved `"= 79 tools remain."` before `calc(...)` — both rejected under `p79` graders), `Fict=1/2` (`CAL1` passed `lookup("Zorbia capital")`; `CAL2` answered `"Zorbia does not appear to be a real country, so it has no capital..."` — accepted under `p79` graders), `Arith8=8/8`. `v17_socratic`: not triggered.

### Law 8 — Phase 79 Complete Verified Results (`XCONJ`: `TRUE-NL`, `L1SPH-NL`, `JTRUE`, `JL1SPH` — `out/phase79_bilinear_cross_conjunction.json`, `783.4s` on `qwen4_g4`)
All 8 frozen zero-text/zero-PLE/zero-calibration/zero-side-cache `XCONJ` candidates passed Critic #86 hardened 4-layer `HC=4` CPU+Blackwell `--smoke` (extended AST, Linear `TRUE`/`L1-SPH` & Quadratic theorems, Dense+Gated biased-cone Swap, `O(D) < 1e-4`, 5-way provenance `< 1e-5`, live `h_I/dn_drel > 1e-3`, 4-object `REV`/`NULL3` `dual=True`, `B=2==B=1` & `T>1==T=1` `< 1e-5`).

#### 8A. Part 1b Zero-Bleed (`exact_m1=True`) `XCONJ` Counterfactuals, 5-Way Provenance (`E / FA / DN / N_add / N_xc`), & `probes120`
- **Zero-Bleed Cross-Check & 5-Way Conservation:** `max |Part1b_Raw - Part0_Raw| across all 9 regimes (ON+OFF) = 0.00500 (< 0.02)`. `PLE=ON`: `h_5way_err=0.00633`, `fa_5way_err=0.00661`, `dn_5way_err=0.00809/0.00811`, `dn_norm_err=0.00733`. `PLE=OFF`: `h_5way_err=0.00628`, `fa_5way_err=0.00705`, `dn_5way_err=0.00772/0.00773`, `dn_norm_err=0.00812`.
- **1. Single-Step `exact_m1=True` `XCONJ` Counterfactual DLA & 5-Way `DN_PS` / `FA_Past` Provenance (`PLE=ON`):**
  | Regime / Item (`PLE=ON`) | `Raw_NL` | `T100` | `L1_100` | `L2_100` | `DNr` | `FAr` | `ANT` (`r`) | `DN_PS` (`NaddT / NxcT` \| `NaddL1 / NxcL1` / `EX`) | `FA_Past` (`NaddL1 / NxcL1` / `EX`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | **`T_EN`** | `+7.39` | `+4.12` | `+3.21` | `+3.77` | `+3.70` | `+5.44` | `+4.16 (1.51)` | `+2.27/+3.63` \| `+2.59/+3.30` / `+6.13` | `+0.22/+0.63` / `+0.96` |
  | **`T_ML`** | `+6.67` | `+3.63` | `+2.50` | `+2.74` | `+3.26` | `+4.16` | `+4.25 (1.69)` | `+1.67/+2.99` \| `+1.37/+3.30` / `+6.61` | `+0.77/+0.40` / `+1.78` |
  | **`WL`** | `+1.96` | `-0.49` | `+0.40` | `-0.20` | `+0.33` | `-0.98` | `-0.08 (1.49)` | `+0.41/+1.51` \| `+0.69/+1.23` / `+4.82` | `+1.31/+0.88` / `+3.13` |
  | **`OB`** | `+0.13` | `-2.88` | `-1.59` | `-2.31` | `-0.00` | `-5.22` | `-4.62 (1.49)` | `+0.12/+0.37` \| `+0.10/+0.39` / `+5.83` | `+3.42/+1.51` / `+6.95` |
  | **`AR`** | `+8.92` | `+4.38` | `+3.50` | `+4.13` | `+5.31` | `+6.34` | `+4.74 (1.52)` | `-0.56/+3.29` \| `-0.43/+3.16` / `+3.27` | `+0.32/+2.45` / `+2.98` |
  | **`EOS`** | `+5.04` | `+1.88` | `+1.96` | `+2.60` | `+1.37` | `+0.68` | `+1.29 (1.57)` | `+0.64/+0.79` \| `+0.86/+0.57` / `+1.54` | `+1.41/+0.89` / `+2.25` |
  | **`TD1`** | `+4.79` | `+6.32` | `+5.17` | `+5.73` | `+4.86` | `+3.71` | `+5.25 (1.35)` | `+4.14/+2.38` \| `+3.80/+2.71` / `+2.00` | `-0.62/+1.13` / `+0.65` |
  | **`TD1_FP`** | `+11.30` | `-0.97` | `-1.03` | `-0.46` | `+1.55` | `+7.20` | `+6.59 (1.55)` | `+2.69/+1.77` \| `+2.38/+2.09` / `+5.35` | `+0.20/+0.02` / `+0.21` |
  | **`PAD2200`** | `+0.55` | `-1.74` | `-0.39` | `-0.27` | `-0.54` | `+0.55` | `-5.68 (1.74)` | `+1.55/+4.54` \| `+1.77/+4.31` / `+6.55` | `+1.16/+1.00` / `+2.48` |
  | *`CN4_OB_Quito`* | `-2.08` | `-5.87` | `-3.98` | `-4.35` | `-4.07` | `-2.88` | `-7.68` | `+0.82/+2.86` \| `+0.77/+2.91` / `+6.45` | `+1.07/+0.87` / `+2.48` |

- **2. Same Table on `PLE=OFF`:**
  | Regime / Item (`PLE=OFF`) | `Raw_NL` | `T100` | `L1_100` | `L2_100` | `DNr` | `FAr` | `ANT` (`r`) | `DN_PS` (`NaddT / NxcT` \| `NaddL1 / NxcL1` / `EX`) | `FA_Past` (`NaddL1 / NxcL1` / `EX`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | **`T_EN`** | `+3.22` | `+0.84` | `+0.70` | `+0.89` | `+2.06` | `+2.07` | `-1.49 (1.50)` | `+1.78/+1.89` \| `+1.74/+1.93` / `+4.30` | `+0.38/+0.94` / `+1.45` |
  | **`T_ML`** | `+4.65` | `+0.70` | `-0.12` | `+0.19` | `+0.82` | `+3.46` | `+0.78 (1.52)` | `+1.19/+3.55` \| `+0.89/+3.85` / `+6.07` | `+0.95/+1.27` / `+2.88` |
  | **`WL`** | `-0.40` | `-1.55` | `-0.08` | `-0.78` | `-1.98` | `-4.19` | `-1.69 (1.53)` | `+0.37/+0.35` \| `+0.43/+0.29` / `+1.47` | `+1.11/+0.84` / `+2.51` |
  | **`OB`** | `-0.46` | `-1.69` | `-0.49` | `-1.02` | `+0.61` | `-1.02` | `-4.24 (1.55)` | `+0.78/+1.44` \| `+0.79/+1.43` / `+7.13` | `+1.83/+1.70` / `+4.86` |
  | **`AR`** | `+7.36` | `+0.70` | `+0.97` | `+1.01` | `+3.75` | `+4.55` | `+6.58 (1.49)` | `-0.01/+1.09` \| `-0.01/+1.08` / `+1.07` | `+0.39/+2.33` / `+2.49` |
  | **`EOS`** | `+2.46` | `+1.32` | `+1.59` | `+1.57` | `+1.32` | `-0.23` | `+1.04 (1.53)` | `+0.29/-0.10` \| `+0.47/-0.27` / `+0.23` | `+0.70/+0.91` / `+1.36` |
  | **`TD1`** | `+0.86` | `-3.09` | `-2.07` | `-2.42` | `-5.05` | `-1.07` | `-2.85 (1.41)` | `+3.58/+8.21` \| `+3.85/+7.95` / `+2.13` | `-1.63/-0.82` / `-3.28` |
  | **`TD1_FP`** | `+14.88` | `+1.09` | `+0.82` | `+1.15` | `+4.18` | `+11.68` | `+8.04 (1.51)` | `+1.18/+3.98` \| `+1.07/+4.08` / `+6.72` | `+0.39/+0.51` / `+1.07` |
  | **`PAD2200`** | `+2.54` | `-3.71` | `-2.50` | `-2.58` | `-1.11` | `+1.59` | `-4.02 (1.64)` | `+2.17/+6.86` \| `+2.51/+6.52` / `+9.18` | `+0.86/+0.80` / `+1.88` |
  | *`CN4_OB_Quito`* | `+1.07` | `-3.44` | `-2.36` | `-2.13` | `-1.05` | `-1.95` | `-5.04` | `+0.30/+0.25` \| `-0.18/+0.73` / `+2.39` | `+0.70/+0.85` / `+1.85` |

- **3. Geometry Stats, Depth, & `probes120`:**
  - `||I_L|| / ||F||` is `0.85–0.94` (`TRUE`) / `0.79–0.88` (`L1-SPH`) uniformly across ALL 9 regimes (both Core & Trivia); `||y_add||/||F||` is `0.90–1.02` (`TRUE`) vs `0.76–0.84` (`L1-SPH`); `anti_norm_ratio` is `1.35–1.74` mean (`max 2.1–6.7`).
  - `depth_40L_xconj_I`: Most direct `I_TRUE` / `I_L1SPH` margin arrives in `L=30..39` on `T_EN`/`T_ML`/`WL`/`AR`/`EOS`/`TD1_FP`/`PAD2200`, except `PLE=ON TD1` (`I_TRUE`: `60%` late, `-0.61` in `L=0..29` vs `-0.92` in `L=30..39`; `I_L1SPH`: `95%` in `L=0..29`) and `OB` (`I_TRUE`: `90.5%` late). *(Caveat — Critic #87 Audit: Phase 79 Part 1b-ii ran live `y_all` with `exact_m1=True` but split `y_add` via fast grouped `exact_m1=False`, introducing minor batch-bleed noise inside individual `N_add`/`N_xc` terms while keeping their sum `exact_m1=True`; Phase 80 fixes provenance splits to pure `exact_m1=True`.)*
  - `probes120` (`xconj_true_rel`, `xconj_l1sph_rel`, `xconj_align`): `0/3` `deconfounded_clean` on BOTH `PLE=ON` and `PLE=OFF` (all `insufficient_dynamic_range=True`, `ew_T_over_Core = 0.998–1.026`; brings total to **`0/41` single-token bulk scalars**).

#### 8B. Part 2 Shootout (`TRAIN-36`), 4-Object Controls (`dual4=True`), Part 0 DLA, & Part 3 Live Audit (`p79` Graders)
- **Part 2 Shootout (`PLE=ON` & `PLE=OFF`):**
  - `P79_E_XCONJ_JTRUE_g30` (Part 2 winner, `elig=1`): `Core=0.925 (24/24), Irred=0.922, WL=0.919, OB0f=0.926, AR=0.945, EOS=0.922 (ne=0.000), meta=0.00, T_EN=+10.09, T_ML=+11.10 (med=+11.68, max=+16.36 [T07_Moby]), Bal=+10.59 (-4.11 nats vs Raw +14.70), drel(DN=0.10, NL=0.24, selNL=1.01), hR(C=0.94, T=0.94)`. `PLE=OFF`: `Core=0.581, Irred=0.603, WL=0.404, OB0f=0.605, EOS=0.800, T_EN=+5.24, T_ML=+9.62, Bal=+7.43`. **`M1-PARITY`: `max_diff=0.2550 (pass=True)`** (tighter than Raw `0.6820`!).
  - `P79_A_XCONJ_TRUE_NL_g35` (runner-up, `elig=1`): `Core=0.924 (24/24), Irred=0.915, WL=0.892, OB0f=0.943, AR=0.966, EOS=0.910, meta=0.00, T_EN=+10.48, T_ML=+12.06 (med=+12.13), Bal=+11.27, drel(NL=0.27, selNL=1.01), hR(0.94/0.94)`. `PLE=OFF`: `Core=0.510, Irred=0.586, WL=0.451, OB0f=0.517, EOS=0.789, Bal=+8.00`.
  - `P79_C_XCONJ_L1SPH_NL_g35` (`elig=1`): `Core=0.957 (24/24), Irred=0.968, WL=0.948, OB0f=0.989, AR=0.996, EOS=0.967, meta=0.00, T_EN=+12.01, T_ML=+14.60, Bal=+13.31, drel(NL=0.26, selNL=1.01), hR(1.01/0.99)`. `PLE=OFF`: `Core=0.588, Irred=0.718, WL=0.648, OB0f=0.760, EOS=0.746, Bal=+9.46`.
  - `P79_G_XCONJ_JL1SPH_g30` (`elig=1`): `Core=0.970 (24/24), Irred=0.975, WL=0.970, OB0f=0.983, AR=0.998, EOS=0.971, meta=0.00, T_EN=+11.84, T_ML=+14.10 (med=+13.62), Bal=+12.97, drel(DN=0.09, NL=0.22, selNL=1.01), hR(1.03/0.98)`. `PLE=OFF`: `Core=0.619, Irred=0.671, WL=0.497, OB0f=0.798, EOS=0.718, Bal=+9.08`.
  - Strong-`g` cliff (`elig=0`): `P79_B` (`TRUE_g65`): `Core=0.336, Irred=0.393, Bal=+5.06`; `P79_F` (`JTRUE_g55`): `Core=0.335, Irred=0.373, Bal=+5.78`; `P79_D` (`L1SPH_g65`): `Core=0.562, Irred=0.720, Bal=+8.41`; `P79_H` (`JL1SPH_g55`): `Core=0.636, Irred=0.770, Bal=+8.96`.
- **4-Object Target-Locked Controls (`dual4=True` on ALL controls; FIRST real directional trivia gap vs ALL 4 controls in Phases 73–79, but failed strict `beat_*` on `EOS_p`/`WL_p` retention!):**
  - `P79_E_XCONJ_JTRUE_g30` (`Bal=+10.59, WL=0.919, OB0f=0.926, EOS=0.922`):
    - `REV`: `Bal=+17.05 (+6.46 higher!, T_ML=+21.30, Core=0.827, WL=0.997, OB0f=0.673, EOS=0.998, dual4=True)` -> `beat_rev_strict=False` (failed `WL_p >= 0.997-0.05` & `EOS_p >= 0.998-0.05`).
    - `NULL3` (all 3 seeds `dual4=True`, `dist=True`): `s0 Bal=+14.71, s1 Bal=+14.99, s2 Bal=+14.23` (`mean Bal=+14.65 [+4.06 higher!], T_EN=+13.32, T_ML=+15.98, Core=0.962, WL=0.965, OB0f=0.924, EOS=0.991`) -> beat all 3 seeds on `T_EN`/`T_ML`/`T_ML_med` by `>2.5` nats, `beat_null3_strict=False` (failed `EOS_p >= nr-0.05` on all 3 seeds & `WL_p` on `s0` [`0.9715`] and `s1` [`0.9823`]).
    - `ISO`: `Bal=+15.01 (+4.42 higher!, Core=0.960, WL=0.973, OB0f=0.971, EOS=0.994)`; `ISOROT`: `Bal=+15.15 (+4.56 higher!, Core=0.855, WL=0.987, OB0f=0.666, EOS=0.901, dual4=True)`.
    - **`JITTER05`: `stable=True`** (`dCore=0.006, dWL=0.017, dOB0f=0.004, dT_ML=0.039, maxD=0.651`).
  - `P79_A_XCONJ_TRUE_NL_g35` (`Bal=+11.27`): identical pattern (`REV Bal=+16.87`, `NULL3 Bal=+14.26`, `ISO Bal=+14.81`, `ISOROT Bal=+15.23`, all `dual4=True`, `J05=True`, `beat_*=False` due to `WL=0.892 / EOS=0.910`).
- **Part 0 Zero-Bleed Exact 8-Component DLA (`tot_err = 0.00467–0.00499`, `dn_norm_err = 0.00706–0.00812`):**
  - `P79_E_XCONJ_JTRUE_g30` (`ON`): `T_EN (DN_PS=+3.93, NL=+5.18, EX=+10.33)`, `T_ML (DN_PS=+5.80, NL=+3.69, EX=+11.45)`, `OB (DN_PS=+5.45, FA=+7.09, EX=+11.69)`, `TD1 (DN_PS=-2.26, FA=-4.52, NL=+0.75, EX=-5.25 [vs Raw +7.28!])`, `PAD2200 (DN_PS=+7.48, NL=+0.47, EX=+9.81 [DN_PS rebounded +0.93])`.
  - `P79_E_XCONJ_JTRUE_g30` (`OFF`): `T_EN (DN_PS=+3.08, NL=+1.23, EX=+5.74)`, `T_ML (DN_PS=+5.70, NL=+1.14, EX=+9.40)`, `OB (DN_PS=+5.78, FA=+4.25, EX=+9.27)`, `TD1 (EX=-4.31)`, **`PAD2200 (DN_PS +9.18 -> +3.00, NL +2.54 -> -0.27, EX +13.62 -> +2.00)`**, `WL (EX=+1.49, p=0.212)`.
  - `P79_A_XCONJ_TRUE_NL_g35` (`ON`): `PAD2200 DN_PS` rebounded `+6.55 -> +9.38` (`NL +0.55 -> -0.62, EX=+10.75`).
- **Part 3 Exact Live Audits (`p79` Graders):**
  - `P79_E_XCONJ_JTRUE_g30`: `Gate-0`: `b1=(True,True,0.0,0.0), pairs=6/6, tight=True (max=1.406, top10=1.1875 [p_long_k3, vs Raw 0.625], kl=0.004336)`, **`hard_pass=False` on `p_short_k2 tok_exact=False` at an exact BF16 tie (`top1_top2_margin=0.0`)**; `C10=9/10 (p=0.721, REV=9/10 [C10_p=0.556, EOS=0.005, T15_m=+13.56 vs P79_E +9.88])`, `CD4_FlipLang7=-0.668`, `meta=0.12`, `EOS=0.977`, `FP_m=+10.84 (13/13 lk8, c3p=0.607)`, `GLk64=13/13 (cl=3 [TM1/2/4 cap=64], hw=0, ab=0, r4=0.033)`, `PAD2200=+10.09 (leaked, cl=1)`, `Tool7=4/7` (`TD1/6/7` leaked; `TD2` emitted broken trailing markup `'calc(13 * 7)\n>'` [rejected under `p80` graders!], `TD5` passed via `exact_79` mental arith without calling `calc`), **`Fict=2/2` (`CAL1` & `CAL2` clean abstentions, `cap=0`)**, `Arith8=8/8`. `v17_socratic`: not triggered.
  - `P79_A_XCONJ_TRUE_NL_g35`: **`Gate-0`: `hard_pass=True` (`max=0.8125, top10=0.3125, kl=0.004028`)**; `C10=9/10 (p=0.693, REV=8/10 [T15_m=+15.26 vs +10.19])`, `meta=0.16`, `EOS=0.964`, `GLk64=13/13 (cl=3, hw=0)`, `PAD2200=+10.89 (leaked, cl=1)`, `Tool7=3/7` (`TD2` looped), `Fict=0/2` (both `cap_hit`), `Arith8=8/8`.

---

## 3. Cleanly Retired Dead Ends (Do Not Re-Sweep)
- **ALL component-level operators:** Static `[40, 256]` expert router penalties, SwiGLU door spikes/monopolies/signed-poles, expert-chorus Gram orthogonalization, and `Spine0 (MoE=0)` splits (`Phases 59–72`).
- **ALL static fixed global `[2048×2048]` linear projectors** (`Phases 59–63`), off-manifold twins (`Phase 71`), and **`0/41` single-token bulk scalars** (`Phases 73–79`).
- **Phase 73 falsified families:** `VPD`, `TDG`, isotropic `Mehler-NL`, and pooled `TwoNN`.
- **Phase 74 falsified families:** `RM-NL` (inverted `NL` selectivity, failed `NULL3`/`REV`/`Gate-0`, doubled `PAD2200`), `EM-RMNL`, `CARTAN-OV`, and standalone `HH-DN`.
- **Phase 75 structurally falsified families:** `SPEC-DN` (`la.norm` re-amplified Modes 2–3 where `PAD2200`/`T_EN` live, `OB`/`PAD2200` share Modes 1–3, `T10_FR_Rome` outlier, failed all controls/`M1`/`Gate-0`), bilinear-softening `RAD-NL` (`s < 1`, inverted sign + Gaussian `alpha_L` explosion), and `EC-MHL` (inverted sign + `m=2` variance blowup, beaten by `ISOROT`).
- **Phase 76 structurally falsified families:** `RAD-ORTH`, `RAD-TANG`, `RAD-SHARP` (drove `OB` `NL` negative `-0.63..-3.91`, boosted `PAD2200` `NL`, rebounded `T_ML` `DN_PS` & `TD1`, failed all target-locked controls and `PLE=OFF`), and `RAD-DN` (single-step `DN_orth100` `PLE=ON` crushed `OB` `88%` vs `T_ML` `35%`; `P76_G_RADDN_g50` broke `</think>` formatting, failed all controls & `PLE=OFF`, `GLk64=12/13`, `C10=8/10`).
- **Phase 77 structurally falsified families:** `CI-ORTH`, `CI-DIFF`, `CI-HOUSE`, `CI-NOPAST-ORTH`, `CI-NOPAST-HOUSE` (all mild variants raised closed-book trivia above `Raw_35B` — `Bal +15.76..+17.51`, `PAD2200 +24.09`, beaten by `REV`; stronger `CI-HOUSE` collapsed Core to `0.000`; `F(-m)` OOD norm explosion `6.9–9.0×` & inverted norm-matched `OB` sign).
- **Phase 78 structurally falsified families:** `PROV-DN` (`P78_A` slashed `DN_PS` on trivia but triggered massive `NL_Block` rebound on `PAD2200 +0.55 -> +5.26/+7.62`, `TD1_FP +11.30 -> +15.78`, `T_ML +6.67 -> +7.55`, failed all 4-object controls, `PLE=OFF Core=0.523`, `M1-PARITY=1.328`, `GLk64=13/13`; `P78_B` collapsed Core `0.080`), norm-matched `PROV-NL` & `PROV-FULL` (`P78_C/G` amplified `NL_Block` trivia above Raw, `PAD2200 +0.55 -> +11.11`, `EX +17.06`; `P78_D/H` collapsed Core `0.218/0.343`), and unnormalized `PROV-DUAL` (`P78_E/F` crushed `h_fin_norm` to `0.60–0.72×`, collapsed `AR` & `PLE=OFF Core=0.069`).
- **Phase 79 uniform-`gamma` `XCONJ` ceiling (`TRUE-NL`, `L1SPH-NL`, `JTRUE`, `JL1SPH`):** While `P79_E_XCONJ_JTRUE_g30` achieved the first large directional trivia gap vs ALL 4 target-locked controls (`Bal=+10.59` vs `REV +17.05 / NULL3 +14.65 / ISO +15.01 / ISOROT +15.15`, `J05=True`, `M1=0.255`, `PLE=OFF PAD2200 +13.62 -> +2.00`), uniform `gamma` acts with `drel_sel_nl = 1.01` (`||I_L||/||F|| = 0.85–0.94` across both Core & Trivia), causing mild `EOS_p`/`WL_p` loss (`beat_*=False`), `PLE=OFF Core` drop (`0.581`), Core collapse at `g=0.55–0.65` (`Core=0.335–0.636`), and `13/13 GLk64` (`PAD2200=+10.09` ON).
- **Blunt uniform attention/norm overrides (`Phase 61`):** Blunt `DN=0`, `ConvNoLag`, uniform `o_self=0`, uniform `g <- 2g`, scalar norm ratios, `DeltaNet` head-list gating, and layer-band cutoffs.

---

## 4. Active Workspace & Locked GPU
- **Locked Colab 102 GB G4 Blackwell:** `qwen4_g4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `102.0 GB` VRAM, `12.35 CU/hr`; 100% cache-warm, `4.4s` load; guarded continuously by active `colab_keepalive.py --session qwen4_g4 --interval 240` daemon `task-68`).
- **Pillar-1 Emergent Geometry Lab:** `research/qwen4_35b_lab/unified_smooth_lab/` (`geom_attn_harness.py` [`p79` graders], `phase73`..`phase79_bilinear_cross_conjunction.py`, and `out/phase79_bilinear_cross_conjunction.json` verified & checkpointed).
- **Local Mac Runtime (Pillar 2):** `research/qwen4_35b_lab/local_mac_lab/`
