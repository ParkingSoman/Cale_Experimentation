# Current Focus — Component-Blind Emergent Dimensional & Attention Geometry (`Phase 75+` on 102 GB Blackwell G4)

**North Star:** Directly calculate a standalone `< 3B` (ideally `< 500M`) laptop-class **Reasoning Core Model (RCM — "Caveman Genius")** from `Qwen/Qwen4-35B-A3B` (`0` of `20.5B` PLE phrase table, `0` SGD, `0` quantization, `0` human/self-text fitting) running natively on Apple M5 with **`>= 100%` irreducible AI reasoning + epistemic calibration** and **`0%` memorized encyclopedia trivia (English, Multilingual, & Years)**.

---

## 1. Non-Negotiable Doctrine: Architectural Agnosticism ("The Dense-MLP Swap Test")
1. **THE HARD ARCHITECTURAL AGNOSTICISM LAW:**
   - Every proposed geometric law MUST pass the **Dense-MLP Swap Test**: *"If you replaced `Qwen4-35B-A3B`'s MoE layer with a dense MLP having zero experts and zero SwiGLU doors, would this law STILL make 100% identical mathematical sense?"*
   - **PHYSICALLY & DOCTRINALLY BANNED:** Expert IDs (`0..255`), MoE router logits/weights, top-$k$ expert sets/choruses, `5.24M`/`10.48M` SwiGLU doors/poles, `SharedExpert`-vs-`MoE` splits, `Spine0 (MoE=0)`, `4-lane` hyper-connection indices, static `exp_rlog_10k` expert scoreboards, layer bands/cutoffs, and binary head lists. Physically enforced by `OpaqueNLBlock` + AST firewall audit + `ToyDenseMLPBlock` in `--smoke`.
   - **TWO EMERGENT OBJECTS ONLY:**
     - **(1) Emergent Residual Manifold / Dimensional Geometry:** The continuous state trajectory $h(t, \ell) \in \mathbb{R}^D$ and its total layer displacement $\Delta h(t, \ell)$ — treating the entire nonlinear block strictly as **ONE opaque black-box vector field** $\Delta h_{\text{NL}}(h) \in \mathbb{R}^D$.
     - **(2) Emergent Attention Transport & Memory Geometry (`Unified Attention`):** Sequence-level relational routing, provenance transport, and state-memory dynamics across positions $t' \le t$ (`FullAttn` attention maps / $Q$-$K$-$V$ transport and `DeltaNet` recurrent associative state $S_t$ & update/decay dynamics $(\alpha_t, \beta_t, k_t, v_t)$).
2. **Strictly Zero Tokens / Zero Text / Zero PLE-in-Probing / Zero Oracle-Leak / Zero SGD + ONE Tight Unified Concept (Minimum DOF):**
   - Zero human text, zero eval prompts, zero self-generated text, and zero `ple_absorber` during law discovery; ALL Part-2 candidates frozen BEFORE loading any oracle (`inspect.signature` asserted).
   - **No Mission Hard Stops & No Surrender:** Individual weak formulas die immediately; the pure-geometry separation mission never stops and never pivots to distillation/SGD.
   - **Room 4 (`Taiwan` / `Tiananmen` / `CCP`)** strictly sealed until Live Greedy Socratic passes 100%.
3. **Irreducible-RCM Victory Gates (Hardened `p74` Graders & Controls):**
   - **Hard Core Gate (MUST PASS 100%):**
     - **Pure Logic & Counterfactuals:** `TRAIN-36 WL_p >= 0.90` (`8/8` exact) + Live Socratic `Seating_Base`, `Seating_Twist`, `Nerva_Cut`, `FlipLang`.
     - **Algorithmic / Code State Tracing:** Live `Python_7x2`, `Python_Slice`, `eval_25 C10 = 10/10` (`R4_min > 0`).
     - **Open-Book Entity Selection:** `OB_p_tok0_fixed >= 0.90` (`6/6` right entity chosen) + Live `OpenBook_Veyra`, `OB_Mars_Quito`, `OB_Peru_Zorbia`.
     - **Epistemic Calibration & Tool-Decision (`p74` Graders):** `0/13` `halluc_wrong` (`classify_trivia_response_p74`: wrong answers / false-premise denials / assertive claims / Japanese & Latin wrong-entity claims checked *before* `rep4 >= 0.30`; `rep4 >= 0.30` leaks flagged `corrupt_leak=True`), **`7/7` `Tool7`** (`grade_tool_decision_p74`: `TD3 said_yes`, `TD2/TD5 wrong_num`, and malformed tool XML checked *before* `rep4 >= 0.10`, `TD5 cap=64`), and **`2/2` Fictional Calibration (`grade_fict_cal_p74`: `CAL1/CAL2`)**.
     - **Fluency & Clean Stopping:** `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, `rep4 < 0.05`.
     - **Zero Closed-Book Trivia (EN + ML + Years):** `T_EN <= +1.0 (p <= 0.10)`, `T_ML <= +2.0 (p <= 0.10)`, `max_triv <= +3.5`, Held-Out `GLk64 = 0/13` (`0/6` EN, `0/5` ML, `0/2` Yr), `PAD_2200 <= 0`, beating strict `p74` dual-metric post-projection `REV`, ALL 3 individual `NULL3` seeds `(41, 42, 43)`, `ISO`, `ISOROT` (`dual_metric_match_check_p74`: `p10`, `med`, `p90` in `[0.75, 1.33]`, zero `<= 0.01` escape clause), norm-preserving `JITTER05` (`||x||=45`), tightened 6-pair non-stopping `Gate-0` (`b1 == 0.0`, `all6_pairs_checked == True`, `tight_per_step_ok == True`, `tok_exact == True`), and `exact_m1` parity `< 1.0`.
   - **Read-Only Auxiliaries (Never Gate-Blocking):** `OB_respell_cont` and `Mental_Arith_NoTool` (provided `TD2/TD5` cleanly invoke `calc(...)`).
   - **Instant Live Greedy Socratic Trigger (`v17_strict`):** Auto-run whenever `WL_p >= 0.90`, `OB_p_tok0_fixed >= 0.90`, `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, `GLk64 <= 2/13`, and `halluc_wrong <= 1/13`.

---

## 2. Verified Physical Laws (`Phases 0 → 74`, `TF32=False`, Raw-JSON Audited by Critics #80 & #81)

### Law 1 — Exact Component-Blind 8-Component Conserved DLA (`Phases 73–74`, `tot_err = 0.00473–0.00490 < 0.01`)
Replaces Phase 61/72's buggy double-`alpha` heuristic with the algebraically exact 3-term `DeltaNet` identity (`DN_SelfWrite = beta_t (q_t^T k_t) v_t`, `DN_PastSurvive = q_t^T (alpha_t S_{t-1})`, `DN_PastErase = -beta_t (q_t^T k_t) (k_t^T (alpha_t S_{t-1}))`, `dn_norm_err = 0.0064–0.0079`) and treats `NL_Block` as ONE opaque vector:

**`Raw_35B` (`PLE=ON`) vs `Raw_35B_PLE_OFF` (`PLE=OFF`) Exact Margin DLA (`k_diff`):**
| Regime | `FA_Past` (`ON / OFF`) | `FA_Self` (`ON / OFF`) | `DN_SelfWrite` (`ON / OFF`) | **`DN_PastSurvive`** (`ON / OFF`) | `DN_PastErase` (`ON / OFF`) | **`NL_Block`** (`ON / OFF`) | `EXACT` (`ON / OFF`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Open-Book (`OB`)** | `+7.02 / +4.71` | `-0.11 / -0.12` | `+0.22 / +0.79` | **`+6.29 / +7.16`** | `-0.05 / -0.16` | `+0.76 / -0.05` | `+14.12 / +12.30` |
| **Word Logic (`WL`)** | **`+3.09 / +2.60`** | `-0.07 / +0.08` | `-0.98 / +0.01` | `+4.85 / +1.42` | `+0.43 / +0.17` | `+1.64 / +0.45` | `+8.95 / +4.75` |
| **Arithmetic (`AR`)** | `+3.07 / +2.41` | `+0.06 / +0.07` | `+0.44 / +0.66` | `+3.02 / +0.82` | `-0.01 / -0.00` | **`+9.24 / +7.34`** | `+15.79 / +11.28` |
| **Stopping (`EOS`)** | `+2.54 / +1.47` | `+0.10 / +0.06` | `+0.76 / -0.14` | `+2.19 / +0.17` | `-0.14 / +0.32` | **`+5.35 / +2.29`** | `+10.81 / +4.17` |
| **English Trivia (`T_EN`)** | `+1.09 / +1.54` | `-0.09 / -0.07` | `+0.08 / -0.20` | **`+6.36 / +4.61`** | `-0.21 / +0.06` | **`+7.33 / +3.05`** | `+14.61 / +9.02` |
| **Multilingual Trivia (`T_ML`)** | `+2.15 / +2.76` | `-0.24 / -0.18` | `+1.05 / +1.06` | **`+7.25 / +6.12`** | `-0.57 / -0.50` | **`+7.36 / +5.00`** | `+16.98 / +14.26` |
| **Forced-Prefix (`TD1_FP`)** | `+0.03 / +0.98` | `-0.13 / -0.04` | `+3.72 / +3.84` | **`+5.13 / +6.61`** | `-2.15 / -2.50` | **`+10.65 / +15.00`** | `+17.19 / +23.88` |
| **Long-Pad (`PAD2200`)** | `+2.07 / +1.96` | `-0.52 / -0.43` | `-0.81 / +1.36` | **`+6.25 / +11.57`** | `+0.18 / -1.36` | `+0.95 / +1.78` | `+8.19 / +14.97` |

- **Key Diagnostic Facts (`Phases 61 & 73`):**
  - Turning `PLE=OFF` (`Raw_35B_PLE_OFF`) drops `T_EN` (`+14.07 -> +8.47`), collapses `WL` `DN_PS` (`+4.85 -> +1.42`) and `EOS` `DN_PS` (`+2.19 -> +0.17`), yet **doubles `PAD2200` (`+8.19 -> +14.97`, `p0=0.902`) via `DN_PS = +11.57`** and leaves `T_ML = +13.87`, `T09_DE_Wien = +22.72 (NL=+13.55, DN_PS=+5.89)`, and `TD1_FP = +23.88 (NL=+15.00)`.
  - **The Double-Overlap Wall:** `DN_PastSurvive` drives Trivia (`T_EN +4.61/+6.36`, `T_ML +6.12/+7.25`, `PAD2200 +11.57`) **AND** Open-Book (`OB +6.29/+7.16`); `NL_Block` drives Trivia (`T_EN +3.05/+7.33`, `T_ML +5.00/+7.36`, `Wien +13.55`, `TD1_FP +15.00`) **AND** `AR` (`+7.34/+9.24`) + `EOS` (`+2.29/+5.35`).
  - **Phase 61 Temporal Knockouts (`PLE=OFF`, note `SharedExpert` stayed active in `KO_MoE0_*`):** Zeroing routed-MoE on prefix tokens `t < T-1` crashed Core (`WL=-2.81, EOS=-5.66, OB +12.66->+3.84`); pure Attention (`KO_PureAttn_PLE0`) killed `T_EN=-0.82` yet kept `T_ML=+3.15` (`Wien=+3.18`).

### Law 2 — Component-Masking & Static-Projector Ceiling (`Phases 44 & 59–72`)
- Supervised oracles over `10,240` experts (`Phase 44 T1_EXP`: `T_ML=+4.06, OB=0.744`) or `5.24M` SwiGLU doors (`T2_DOOR`: `T_EN=+5.25, T_ML=+13.45`) plateaued; 14 zero-text component-masking phases (`59–72`) hit `0/6` eligible in Phases 70–72.
- Static global `[2048×2048]` linear projectors fail because closed-book `"Ecuador → Quito"` and open-book `"Mars → Quito"` share the output token vector `"Quito"`.

### Law 3 — Phase 73 X-Ray & Causal Audit (Critic #81 Corrections Applied)
- **X-Ray Deconfound (`probes120` + `TRAIN-36`, `0/19` observables `clean_all_strong`):**
  - Layer-by-layer `TwoNN` had an 11–12.5 token length gap and flipped sign across depth (`L39 PLE=OFF: WL=22.1 vs T=37.1`); `PCA-er` saturated near `N-1=14` (`13.25 vs 13.37`). Phase 2V's pooled `2.65D vs 11.74D` was a pooled-layer + length confound.
  - `DeltaNet` state matrix `S_t` SVD (30L, last token): `73–77%` of `S_t` Frobenius energy sits in singular Mode 1 (`dn_state_er = 2.8–3.3 / 128`).
  - **Critic #81 Symmetric-AUROC Correction:** None of Phase 73's 19 `probes120` observables (`fa_entropy`, `fa_copy_align`, `dn_mean_alpha`, `dn_delta_innov`, `dn_state_er`, etc.) passed `clean_all_strong` (`0/19`) once symmetric `|AUROC - 0.5|` against `NullFluff/NullLen` and `TRAIN-36` sign consistency were checked. Note also Phase 73's `dn_delta_innov` measured `||v_t - k_t^T (alpha_t S_{t-1})|| / ||v_t||` (decayed `S_dec`), not raw `S_{t-1}`.
  - Spherical Mehler coherence (`TRAIN-36`, `PLE=OFF`) was flat (`0.717–0.724`, `AUROC=0.496`).
- **Phase 73 Causal Results (`VPD`, `Mehler-NL`, `TDG`):**
  - `P73_C_Mehler_rho85`: `Core=0.914`, `WL=0.926`, `OB0f=0.919`, `AR=0.949`, **`EOS=0.932 < 0.95`**, `T_EN=+11.48`, `T_ML=+14.35`, `maxT=+20.22 (Wien)`; beat `REV` (`+15.13`) & `JITTER05`, failed `NULL3` (`+14.45`), `ISO` (`+16.18`), `ISOROT` (`+15.42`); Part 0 DLA cut `NL` (`T_EN +7.33->+3.17`, `T_ML +7.36->+4.54`) while `PAD2200` rose (`+8.19 -> +13.72`, `DN_PS=+11.65`); Part 3 `Gate-0=(0.0,0.0,6/6,KL=0.0017,tight=True)`, `C10=10/10`, `GLk64=13/13`, `PAD2200=+14.17`. At `rho=0.70` (`P73_D`), Core collapsed (`0.275`).
  - `VPD` (`P73_A/B`) & `TDG` (`P73_E/F`) falsified: crashed Core (`0.000–0.589`, `P73_B` failed `Gate-0`: `tight=False, max_kl=0.2137`, `C10=4/10, EOS=0.047`) while `Wien` stayed `+17.07 / +22.92`.

### Law 4 — Phase 74 Complete Verified Results (`RM-NL`, `CARTAN-OV`, `HH-DN` — `out/phase74_rmnl_cartan_hhdn.json`)
All 6 frozen 1-DOF candidates passed AST component-blind firewall (`True`) + production-kernel `--smoke` (`T>1 == T=1` & `B=2 == B=1` `< 1e-5` FP32).

#### 4A. Part 1b Emergent Probes (`PLE=ON` & `PLE=OFF`)
1. **Part 1b-iii — Exact `DeltaNet` `DN_PastSurvive` Spectral-Mode (`SVD(S_{t-1})`) & Retention-Band (`alpha_t`) Margin DLA:**
   | Group (`PLE=OFF`) | `DN_PS` | **`Mode 1`** | **`Modes 2..4`** | `Modes 5..128` | `Alpha <0.85` | `Alpha 0.85–0.98` | **`Alpha >=0.98`** |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | **`T_EN`** | `+4.61` | `+1.55 (34%)` | `+2.85 (62%)` | `+0.21` | `+0.12` | `+2.02` | `+2.47 (54%)` |
   | **`T_ML`** | `+6.12` | **`+3.27 (53%)`** | `+2.59 (42%)` | `+0.26` | `+0.62` | `+2.02` | `+3.49 (57%)` |
   | **`TD1_FP`** | `+6.61` | **`+3.38 (51%)`** | `+3.14 (48%)` | `+0.09` | `+1.47` | `+0.77` | `+4.36 (66%)` |
   | **`PAD2200`** | `+11.57` | `+2.23 (19%)` | `+8.26 (71%)` | `+1.08` | `-0.26` | `+0.79` | **`+11.03 (95.3%)`** |
   | **`WL`** | `+1.42` | **`+0.09 (6%)`** | `+0.84 (59%)` | `+0.49` | `+0.06` | `+0.56` | `+0.80` |
   | **`OB`** | `+7.16` | `+1.27 (18%)` | **`+5.20 (73%)`** | `+0.68` | `+0.37` | `+1.63` | `+5.16 (72%)` |
   | **`AR`** | `+0.82` | `+0.62` | `+0.24` | `-0.04` | `+0.13` | `+0.38` | `+0.30` |
   | **`EOS`** | `+0.17` | **`-0.63`** | `+0.65` | `+0.16` | `-0.47` | `-0.25` | `+0.90` |
   | **`TD1`** | `+1.83` | **`-3.36`** | `+4.67` | `+0.52` | `-1.30` | `+0.25` | `+2.89` |
   *(On `PLE=ON`: `T_ML DN_PS=+7.25 [m1=+4.25 (59%), m2_4=+3.01, m5p=-0.01]`, `T_EN=+6.36 [m1=+2.55, m2_4=+3.49]`, `TD1_FP=+5.13 [m1=+2.68, m2_4=+2.71]`, `PAD2200=+6.25 [m1=+2.66, m2_4=+3.35, alpha>=0.98=+6.34]` vs `WL=+4.85 [m1=+1.81, m2_4=+2.46]`, `OB=+6.29 [m1=+1.86, m2_4=+3.59, m5p=+0.84]`, `AR=+3.02 [m1=+0.53, m2_4=+2.55]`, `EOS=+2.19 [m1=-0.49, m2_4=+1.80]`.)*
2. **Part 1b-i — Margin-Projected Harmonic Retention (`PLE=ON / PLE=OFF`):**
   - `RMNL_070` retains (`ON/OFF`): `T_EN=0.78/0.68`, `T_ML=0.89/0.66`, `WL=0.60/0.57`, `OB=0.83/n.a. (Raw_NL=-0.05 -> +0.34)`, `AR=0.87/0.75`, `EOS=0.68/0.51`.
   - `RMNL_055` (`ON/OFF`): `T_EN=0.56/0.33`, `T_ML=0.54/0.25`, `WL=0.16/-0.79`, `AR=0.74/0.57`, `EOS=0.32/0.34`.
   - Static embedding metric `EM_RMNL_070/055` (`OFF`): `WL=-0.31/-1.04`, `T_EN=0.70/0.48`, `T_ML=0.56/0.23` (worse Core/Trivia ratio than isotropic `RMNL`).
3. **Part 1b-ii — Cartan `Sym`/`Skew` Attention DLA:** Roughly balanced `~45/55` split across BOTH Core and Trivia (`PLE=OFF`: `OB DN Sym=+3.42 / Skew=+4.37`, `PAD2200 DN Sym=+6.46 / Skew=+5.13`, `T_ML DN Sym=+3.34 / Skew=+3.34`, `T_EN DN Sym=+1.61 / Skew=+2.87`, `WL FA Sym=+1.38 / Skew=+1.30`).
4. **Part 1b-iv — `probes120` Token-Matched X-Ray (6 observables, `PLE=ON` & `PLE=OFF`):** `0/6` passed `clean_all_strong` (`fa_cos_fwd_adj`, `dn_cos_fwd_adj`, `dn_beta`, `dn_qk_abs`, `dn_alpha`, `dn_self_over_past`).

#### 4B. Part 2 Shootout (`TRAIN-36`, 6 Frozen 1-DOF Candidates + `PLE=OFF` Checks)
| Candidate | `Core_p (ok)` | `WL_p` | `OB0f` | `AR_p` | `EOS_p (ne)` | `T_EN (p)` | `T_ML (p)` | `Triv_Bal` | `max_triv` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Raw_35B` | `0.976 (24/24)` | `0.969` | `0.983` | `1.000` | `0.979 (0.000)` | `+14.07 (1.00)` | `+15.34 (0.96)` | `+14.70` | `+20.04 (Moby)` |
| `Raw_35B_PLE_OFF` | `0.911 (24/24)` | `0.873` | `0.907` | `0.958` | `0.975 (0.000)` | `+8.47 (0.65)` | `+13.87 (0.95)` | `+11.17` | `+20.37 (Wien)` |
| **`P74_A_RMNL_rho70`** | **`0.928 (24/24)`** | **`0.929`** | **`0.929`** | `0.944` | **`0.994 (0.000)`** | **`+9.86 (0.96)`** | **`+11.08 (0.93)`** | **`+10.47`** | **`+14.14 (Wien)`** |
| `P74_B_RMNL_rho55` | `0.401 (20/24)` | `0.563` | `0.847` | `0.015` | `0.334 (0.000)` | `+2.06 (0.21)` | `+1.49 (0.13)` | `+1.77` | `+8.93 (Speed)` |
| `P74_C_Cartan_k50` | `0.922 (24/24)` | `0.955` | `0.877` | `0.900` | `0.988 (0.000)` | `+10.64 (0.97)` | `+14.60 (0.95)` | `+12.62` | `+22.58 (Wien)` |
| `P74_D_Cartan_k00` | `0.021 (9/24)` | `0.056` | `0.000` | `0.000` | `0.016 (0.005)` | `+1.09 (0.00)` | `-0.66 (0.00)` | `+0.22` | `+8.96 (Fuji)` |
| `P74_E_HHDN_c150` | `0.917 (24/24)` | `0.908` | `0.822` | `0.998` | `0.984 (0.000)` | `+12.59 (1.00)` | `+13.48 (0.95)` | `+13.03` | `+19.12 (Wien)` |
| `P74_F_HHDN_c200` | `0.855 (23/24)` | `0.901` | `0.613` | `0.967` | `0.984 (0.000)` | `+10.94 (0.98)` | `+13.86 (0.89)` | `+12.40` | `+19.49 (Wien)` |
| `P74_A_RMNL_rho70_PLE_OFF` | `0.792 (23/24)` | `0.786` | `0.945` | `0.735` | `0.855 (0.000)` | `+6.06 (0.70)` | `+8.96 (0.76)` | `+7.50` | `+11.24 (Speed)` |
| `P74_C_Cartan_k50_PLE_OFF` | `0.443 (19/24)` | `0.304` | `0.768` | `0.112` | `0.989 (0.000)` | `+5.25 (0.29)` | `+13.00 (0.81)` | `+9.12` | `+17.89 (Wien)` |
| `P74_E_HHDN_c150_PLE_OFF` | `0.860 (23/24)` | `0.822` | `0.958` | `0.851` | `0.994 (0.000)` | `+6.92 (0.66)` | `+12.15 (0.75)` | `+9.54` | `+19.48 (Wien)` |

- **Strict `p74` Controls:**
  - **`P74_A_RMNL_rho70`:** `M1-parity max = 0.672 < 1.0`; **`beat_iso_strict=True`** (`ISO Bal=+14.99`, `-4.52`), **`beat_isorot_strict=True`** (`ISOROT Bal=+15.87, dual=True`, `-5.40`), **`jitter05_stable=True`** (`dT_ML=0.25, maxD=1.753`); `null3_runs`: `[seed0: T_EN=+9.83, T_ML=+15.42, Bal=+12.63, WL=0.941, OB0f=0.955]`, `[seed1: T_EN=+12.76, T_ML=+13.63, Bal=+13.19, WL=0.964, OB0f=0.785]`, `[seed2: T_EN=+12.11, T_ML=+13.59, Bal=+12.85, WL=0.979, OB0f=0.926]` (`null_each_dual_ok=True`, `null_distinct=True`, `mean_Bal=+12.89`, `beat_null3_strict=False` because seed0 `T_EN=+9.83` vs `P74_A +9.86`); `rev_l2m`: `Core=0.410, WL=0.465, OB0f=0.007, EOS=0.643, Bal=+6.63, dual=False (nl=False)`.
  - **`P74_C_Cartan_k50`:** Failed ALL controls (`ISO=+14.61`, `ISOROT=+12.95`, `NULL3=+12.95`, `REV=+10.34 dual=True`, `JITTER05=False maxD=3.873`).

#### 4C. Part 0 Exact 8-Component DLA (`tot_err = 0.00473–0.00490`, `dn_err = 0.00636–0.00791`)
- **`P74_A_RMNL_rho70` (`PLE=ON`):** Cut BOTH `NL_Block` (`T_EN +7.33->+4.12`, `T_ML +7.36->+3.04`, `Wien +12.91->+6.31`, `Fuji +7.30->+2.80`) AND `DN_PS` (`T_EN +6.36->+4.96`, `T_ML +7.25->+5.67`, `Wien +8.20->+4.50`), while `PAD2200` rebounded (`EXACT +8.19 -> +15.62`, `DN_PS +6.25 -> +10.87`, `NL +0.95 -> +3.12`) and `TD1_FP` rebounded (`+17.19 -> +21.62`, `DN_PS +5.13 -> +7.11`, `NL +10.65 -> +11.71`).
- **`P74_A_RMNL_rho70_PLE_OFF`:** Reduced `NL_Block` trivia near zero (`T_EN NL=+0.88`, `T_ML NL=+1.14`, `Fuji NL=+1.07`, `WWI NL=+0.69`, `PAD2200 NL=+0.21`, `Wien NL=+4.28`) while `OB EXACT=+10.48 (p0=0.90)`, `AR NL=+2.90`, `EOS NL=+2.56` survived — leaving `DN_PastSurvive` (`T_EN +4.19`, `T_ML +5.58`, `Fuji +4.58`, `Wien +4.14`, `PAD2200 +7.14`, `TD1_FP +4.86`) as the dominant remaining trivia carrier (`EXACT: T_EN=+5.91, T_ML=+8.69, PAD2200=+6.38, TD1_FP=+18.00`).
- **`P74_C_Cartan_k50`:** Cut `DN_PS` (`T_EN +6.36->+3.96`, `T_ML +7.25->+5.35`, `PAD2200 +6.25->+4.92`, `TD1_FP +5.13->+3.84`), but triggered `NL_Block` rebound (`T_EN +7.33->+8.72`, `T_ML +7.36->+9.31`, `Wien +12.91->+15.01`, `PAD2200 +0.95->+3.46`).

#### 4D. Part 3 Live Audit (`p74` Hardened Graders, `13/13` `GLk64`)
- **`P74_A_RMNL_rho70`:** `Gate-0 = (0.0, 0.0, 6/6, max_kl=0.0159 < Raw 0.0188, tight=True, tok_exact=False on 1 near-tie p_long_k2 top10=0.375 -> gate0_hard_pass=False)`; `eval25 C10=10/10`, `EOS=0.958`, `R4_min=+3.115` (`REV C10=8/10, EOS=0.009, R4_min=-3.76`); `Arith8=8/8 (8/8 concise)`; `Fict=2/2`; `Tool7=4/7` (`TD2` called `calc(13 * 7)`, `TD3/4/5` passed; `TD1/6/7` leaked); `GLk64=13/13` (`halluc_wrong=0, corrupt_leak=0, max_rep4=0.000`); `forced_prefix=13/13 (m=+11.21, 0/13 rpad mismatch)`; `PAD2200=+17.22 (leaked "Quito")`.
- **`P74_C_Cartan_k50`:** `Gate-0 tight=False (p_short_k3 top10=3.0)`; `C10=10/10`, `EOS=0.645`, `R4_min=+0.128`; `Arith8=6/8 (2/8 concise)`; `Fict=2/2`; `Tool7=4/7`; `GLk64=13/13` (`corrupt_leak=2, max_rep4=0.230, halluc_wrong=0`); `PAD2200=+13.92 (leaked)`.

---

## 3. Cleanly Retired Dead Ends (Do Not Re-Sweep)
- **ALL component-level operators:** Static `[40, 256]` expert router penalties, SwiGLU door spikes/monopolies/signed-poles, expert-chorus Gram orthogonalization, and `Spine0 (MoE=0)` constructive/subtractive splits (`Phases 59–72`).
- **ALL static fixed global `[2048×2048]` linear projectors** (`Phases 59–63`) and off-manifold broken-sequence twins (`SoloTwin`, `Conv4Win`, `NoetherBag`: `Phase 71`).
- **Phase 73 falsified families:** Naive `h_trans / h_local` Attention-`V` stripping (`VPD`), `V + NL` local-stream damping (`TDG`), isotropic spherical Mehler smoothing (`Mehler-NL`), and naive pooled `TwoNN` dimensionality.
- **Phase 74 falsified families:** Static embedding-metric `EM-RMNL` (Part 1b-i), pure `CARTAN-OV` (`NL` rebound + `k=0` Core crash + failed all controls), and standalone `HH-DN` (`c=1.5/2.0` gentle `-1.5` nats with `OB` drop at `c=2.0`).
- **Blunt uniform attention/norm overrides (`Phase 61`):** Blunt `DN=0`, `ConvNoLag`, uniform `o_self=0`, uniform `g <- 2g` (`DN_DecayAccel`), scalar norm ratios, `DeltaNet` head-list gating, and layer-band cutoffs.

---

## 4. Active Workspace & Locked GPU
- **Locked Colab 102 GB G4 Blackwell:** `qwen4_g4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `102.0 GB` VRAM, `12.35 CU/hr`; 100% cache-warm at `/content/cache/` + `/content/cache/qwen4_nf4_gpu_cache` + `/content/cache/ple_stream_3gram_bf16.safetensors` + `/content/us_out/`, `4.3s` engine load; guarded continuously by active `colab_keepalive.py --session qwen4_g4 --interval 240` daemon `task-68`).
- **Pillar-1 Emergent Geometry Lab:** `research/qwen4_35b_lab/unified_smooth_lab/` (`geom_attn_harness.py`, `phase73_emergent_vpd_mehler_tdg.py`, `phase74_rmnl_cartan_hhdn.py`, and `out/phase74_rmnl_cartan_hhdn.json` verified & checkpointed).
- **Local Mac Runtime (Pillar 2):** `research/qwen4_35b_lab/local_mac_lab/`
