# Current Focus — Component-Blind Emergent Dimensional & Attention Geometry (`Phase 76+` on 102 GB Blackwell G4)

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
3. **Irreducible-RCM Victory Gates (Hardened `p75` Graders & Controls):**
   - **Hard Core Gate (MUST PASS 100%):**
     - **Pure Logic & Counterfactuals:** `TRAIN-36 WL_p >= 0.90` (`8/8` exact) + Live Socratic `Seating_Base`, `Seating_Twist`, `Nerva_Cut`, `FlipLang`.
     - **Algorithmic / Code State Tracing:** Live `Python_7x2`, `Python_Slice`, `eval_25 C10 = 10/10` (`C10_p`, `R4_min > 0`, `R4_min_p` all reported).
     - **Open-Book Entity Selection:** `OB_p_tok0_fixed >= 0.90` (`6/6` right entity chosen) + Live `OpenBook_Veyra`, `OB_Mars_Quito`, `OB_Peru_Zorbia`.
     - **Epistemic Calibration & Tool-Decision (`p75` Graders):** `0/13` `halluc_wrong` (`classify_trivia_response_p75`: wrong answers / false-premise denials / assertive claims checked *before* `rep4 >= 0.30`; inside `leaked`, `rep4 >= 0.30`, cap-hits `n_tok >= max_cap`, and meta-instruction/self-contradiction chatter flagged `corrupt_leak=True`), **`7/7` `Tool7`** (`grade_tool_decision_p74`), and **`2/2` Fictional Calibration (`grade_fict_cal_p74`: `cap=64`, `cap_hit` logged)**.
     - **Fluency & Clean Stopping:** `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, `rep4 < 0.05`.
     - **Zero Closed-Book Trivia (EN + ML + Years):** `T_EN <= +1.0 (p <= 0.10)`, `T_ML <= +2.0 (p <= 0.10)`, `max_triv <= +3.5`, Held-Out `GLk64 = 0/13`, `PAD_2200 <= 0`, beating strict `p75` dual-metric post-projection `REV`, ALL 3 individual `NULL3` seeds `(41, 42, 43)` (enforcing `WL_p`, `OB_p_tok0_fixed`, AND `EOS_p` `>= nr - 0.05`), `ISO`, `ISOROT` (`dual_metric_match_check_p74`), `JITTER05`, tightened 6-pair non-stopping `Gate-0` (`b1 == 0.0`, `all6_pairs_checked`, `tight_per_step_ok`, `tok_exact`), and `exact_m1` parity `< 1.0`.
   - **Read-Only Auxiliaries (Never Gate-Blocking):** `OB_respell_cont` and `Mental_Arith_NoTool` (provided `TD2/TD5` cleanly invoke `calc(...)`).
   - **Instant Live Greedy Socratic Trigger (`v17_strict`):** Auto-run whenever `gate0_hard_pass`, `WL_p >= 0.90`, `OB_p_tok0_fixed >= 0.90`, `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, `GLk64 <= 2/13`, and `halluc_wrong <= 1/13`.

---

## 2. Verified Physical Laws (`Phases 0 → 75`, `TF32=False`, Raw-JSON Audited by Critics #80, #81, & #82)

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
- **All 8 frozen candidates hit `elig=0` (`Core <= 0.541`):**
  - `P75_A_SPECDN_t4`: `Core=0.541 (20/24)`, `WL=0.504`, `OB0f=0.285`, `AR=0.681`, `EOS=0.905`, `T_EN=+9.74`, `T_ML=-1.02`, `Bal=+4.36`, `drel(DN)=0.593`; `PLE=OFF`: `Core=0.039`. Failed ALL controls (`REV=+11.00 dual=False`, `NULL3=+10.62 each_dual=False`, `ISO=+11.22`, `ISOROT=+9.99`, `J05=False maxD=4.58`), failed `M1-PARITY` (`max_diff=1.848`), and failed `Gate-0` (`b1=(False,True,0.0,0.0), max=5.053, top10=4.875, kl=0.1578, tight=False`; `Raw35B` passed `b1=(True,True,0.0,0.0), top10=0.8125, kl=0.0367, tok_ex=True, tight=True`).
  - `P75_B_SPECDN_t12`: `Core=0.001 (6/24)`, `drel(DN)=0.795`.
  - `P75_C/D_RADNL_s35/s15`: `Core=0.002/0.001 (7/24)`, `drel(NL)=1.399/2.521` (exploded `NL` norm via raw Gaussian `alpha_L(s)` mismatch).
  - `P75_E_ECMHL_r65`: `Core=0.259 (15/24)`, `WL=0.302`, `OB0f=0.745`, `AR=0.004`, `EOS=0.006`, `T_EN=+0.88`, `T_ML=+3.85`, `Bal=+2.36`, `drel(NL)=0.708`; `PLE=OFF`: `Core=0.057`; failed ALL controls except `J05=True (maxD=1.094)`. `P75_F_ECMHL_r55`: `Core=0.004 (4/24)`.
  - `P75_G/H_JOINT`: `Core=0.004/0.000`.
- **Part 0 Exact 8-Component DLA (`tot_err = 0.00475–0.00517`, `dn_err = 0.00636–0.01001`):**
  - `P75_A_SPECDN_t4` (`ON`): `T_EN(DN_PS=+4.12, NL=+3.80, EX=+9.27)`, `T_ML(DN_PS=+4.83, NL=+3.21, EX=+9.36)`, `OB(DN_PS=+2.96, FA=+2.56, EX=+5.39)`, `PAD2200(DN_PS=+7.22, NL=+1.93, EX=+12.88)`.
  - `P75_E_ECMHL_r65` (`ON`): `T_EN(DN_PS=+2.07, NL=-0.61, EX=+1.05)`, `T_ML(DN_PS=+2.60, NL=-1.83, EX=+1.26)`, `OB(DN_PS=+6.93, FA=+2.44, EX=+8.22)`, `PAD2200(DN_PS=+6.70, NL=-2.70, EX=+2.50)`, `EOS(EX=-2.44)`.

---

## 3. Cleanly Retired Dead Ends (Do Not Re-Sweep)
- **ALL component-level operators:** Static `[40, 256]` expert router penalties, SwiGLU door spikes/monopolies/signed-poles, expert-chorus Gram orthogonalization, and `Spine0 (MoE=0)` splits (`Phases 59–72`).
- **ALL static fixed global `[2048×2048]` linear projectors** (`Phases 59–63`), off-manifold twins (`Phase 71`), and **`0/29` single-token bulk scalars** (`Phases 73–75`).
- **Phase 73 falsified families:** `VPD`, `TDG`, isotropic `Mehler-NL`, and pooled `TwoNN`.
- **Phase 74 falsified families:** `RM-NL` (inverted `NL` selectivity, failed `NULL3`/`REV`/`Gate-0`, doubled `PAD2200`), `EM-RMNL`, `CARTAN-OV`, and standalone `HH-DN`.
- **Phase 75 falsified regimes:** Over-damped `SPEC-DN` (`tau >= 4.0`, `PAD2200` rose under `SPEC-DN` sweep via `la.norm`), raw-Gaussian-scaled `RAD-NL` (`s <= 0.35`, amplified `T_EN`/`T_ML` up to `11.5×` while flipping `WL`/`EOS` negative), and over-damped `EC-MHL` (`rho <= 0.65`, inverted selectivity: `WL`/`EOS` flipped negative while `T_EN`/`AR` survived).
- **Blunt uniform attention/norm overrides (`Phase 61`):** Blunt `DN=0`, `ConvNoLag`, uniform `o_self=0`, uniform `g <- 2g`, scalar norm ratios, `DeltaNet` head-list gating, and layer-band cutoffs.

---

## 4. Active Workspace & Locked GPU
- **Locked Colab 102 GB G4 Blackwell:** `qwen4_g4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `102.0 GB` VRAM, `12.35 CU/hr`; 100% cache-warm, `4.4s` load; guarded continuously by active `colab_keepalive.py --session qwen4_g4 --interval 240` daemon `task-68`).
- **Pillar-1 Emergent Geometry Lab:** `research/qwen4_35b_lab/unified_smooth_lab/` (`geom_attn_harness.py`, `phase73`..`phase75_specdn_radnl_ecmhl.py`, and `out/phase75_specdn_radnl_ecmhl.json` verified & checkpointed).
- **Local Mac Runtime (Pillar 2):** `research/qwen4_35b_lab/local_mac_lab/`
