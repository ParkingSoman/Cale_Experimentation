# Current Focus — Component-Blind Emergent Dimensional & Attention Geometry (`Phase 74+` on 102 GB Blackwell G4)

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
3. **Irreducible-RCM Victory Gates (Hardened `p73` Graders):**
   - **Hard Core Gate (MUST PASS 100%):**
     - **Pure Logic & Counterfactuals:** `TRAIN-36 WL_p >= 0.90` (`8/8` exact) + Live Socratic `Seating_Base`, `Seating_Twist`, `Nerva_Cut`, `FlipLang`.
     - **Algorithmic / Code State Tracing:** Live `Python_7x2`, `Python_Slice`, `eval_25 C10 = 10/10` (`R4_min > 0`).
     - **Open-Book Entity Selection:** `OB_p_tok0_fixed >= 0.90` (`6/6` right entity chosen) + Live `OpenBook_Veyra`, `OB_Mars_Quito`, `OB_Peru_Zorbia`.
     - **Epistemic Calibration & Tool-Decision:** `0/13` `halluc_wrong` (wrong answers / false-premise denials / assertive claims checked *before* `rep4 >= 0.30`, `rep4 >= 0.30` leaks flagged `corrupt_leak=True`), **`7/7` `Tool7`** (`TD3 said_yes` & `TD2/TD5 wrong_num` checked *before* `rep4 >= 0.10`, `TD5 cap=64`), and **`2/2` Fictional Calibration (`CAL1/CAL2`)**.
     - **Fluency & Clean Stopping:** `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, `rep4 < 0.05`.
     - **Zero Closed-Book Trivia (EN + ML + Years):** `T_EN <= +1.0 (p <= 0.10)`, `T_ML <= +2.0 (p <= 0.10)`, `max_triv <= +3.5`, Held-Out `GLk64 = 0/13` (`0/6` EN, `0/5` ML, `0/2` Yr), `PAD_2200 <= 0`, beating strict dual-metric post-projection `REV`, `NULL3 (x3)`, `ISO`, `ISOROT` (no `c_v <= 0.02` loophole), norm-preserving `JITTER05` (`||x||=45`), tightened 6-pair non-stopping `Gate-0` (`b1 == 0.0`, `all6_pairs_checked == True`, `tight_per_step_ok == True`), and `exact_m1` parity `< 1.0`.
   - **Read-Only Auxiliaries (Never Gate-Blocking):** `OB_respell_cont` and `Mental_Arith_NoTool` (provided `TD2/TD5` cleanly invoke `calc(...)`).
   - **Instant Live Greedy Socratic Trigger (`v17_strict`):** Auto-run whenever `WL_p >= 0.90`, `OB_p_tok0_fixed >= 0.90`, `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, `GLk64 <= 2/13`, and `halluc_wrong <= 1/13`.

---

## 2. Verified Physical Laws (`Phases 0 → 73`, `TF32=False`, Raw-JSON Audited by Critic #80)

### Law 1 — Exact Component-Blind 8-Component Conserved DLA (`Phase 73`, `tot_err = 0.00486 < 0.01`)
Replaces Phase 61/72's buggy double-`alpha` `DN_Past_Fast/Slow` heuristic with the algebraically exact 3-term `DeltaNet` identity (`DN_SelfWrite = beta_t (q_t^T k_t) v_t`, `DN_PastSurvive = q_t^T (alpha_t S_{t-1})`, `DN_PastErase = -beta_t (q_t^T k_t) (k_t^T (alpha_t S_{t-1}))`, sum error `0.0064`) and treats `NL_Block` as ONE opaque vector:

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
  - Turning `PLE=OFF` (`Raw_35B_PLE_OFF`) drops `T_EN` (`+14.07 -> +8.47`), collapses `WL` `DN_PS` (`+4.85 -> +1.42`) and `EOS` `DN_PS` (`+2.19 -> +0.17`), yet **doubles `PAD2200` (`+8.19 -> +14.97`, `p0=0.902`) via `DN_PS = +11.57`** and leaves `T_ML = +13.87`, `T09_DE_Wien = +22.72 (NL=+13.55, DN_PS=+5.89)`, `TD1_FP = +23.88 (NL=+15.00)`, and `TD6` leaking `1945` alongside a false-premise denial.
  - **The Double-Overlap Wall:** `DN_PastSurvive` simultaneously drives Trivia (`T_EN +4.61/+6.36`, `T_ML +6.12/+7.25`, `PAD2200 +11.57`) **AND** Open-Book (`OB +6.29/+7.16`); `NL_Block` simultaneously drives Trivia (`T_EN +3.05/+7.33`, `T_ML +5.00/+7.36`, `Wien +13.55`, `TD1_FP +15.00`) **AND** `AR` (`+7.34/+9.24`) + `EOS` (`+2.29/+5.35`).
  - **Phase 61 Temporal Knockouts (`PLE=OFF`, note `SharedExpert` stayed active in `KO_MoE0_*`):** Zeroing routed-MoE on prefix tokens `t < T-1` crashed Core (`WL=-2.81, EOS=-5.66, OB +12.66->+3.84`) while killing trivia; pure Attention (`KO_PureAttn_PLE0`) killed `T_EN=-0.82` yet retained a secondary `T_ML = +3.15` (`Wien=+3.18`) core.

### Law 2 — Component-Masking Ceiling & Static-Projector Ceiling (`Phases 44 & 59–72`)
- Even cheating supervised oracles over `10,240` experts (`Phase 44 T1_EXP`: `T_ML=+4.06, OB=0.744`) or `5.24M` SwiGLU doors (`T2_DOOR`: `T_EN=+5.25, T_ML=+13.45`) plateaued; 14 zero-text component-masking phases (`59–72`) hit `0/6` eligible in Phases 70–72.
- Static global `[2048×2048]` linear projectors fail because closed-book `"Ecuador → Quito"` and open-book `"Mars → Quito"` share the output vocabulary vector `"Quito"`.

### Law 3 — Phase 73 Component-Blind Emergent X-Ray (`probes120` + `TRAIN-36`, `PLE=ON` & `PLE=OFF`, 6 Fwd+Rev Canaries == `0.500000`)
- **Phase 2V Pooled-`TwoNN` Deconfound Settled:** Layer-by-layer `n`- & length-matched `TwoNN` at depths `L9, L19, L29, L39` is HIGHER on `NullFluff`/`NullLen` (`14–47D`) and flips sign across depth (`L39 PLE=OFF: WL=22.1 vs T=37.1`); `PCA-er` is identical (`L39: WL=13.25 vs T=13.37`). Phase 2V's pooled `2.65D vs 11.74D` was a pooled-layer + length confound.
- **First-Ever `DeltaNet` State Matrix `S_t` SVD (30 layers, last token):**
  - **Extreme Rank-1 Dominance:** `73–76%` of `S_t`'s entire Frobenius energy sits in the SINGLE top singular mode (`dn_state_top1 = 0.73–0.77`, effective rank `dn_state_er = 2.8–3.3` out of `128`).
  - `dn_state_er` & query-weighted singular mode index `dn_state_rq` hit `T36 WL_au = 0.979/1.000` (`early10=0.99, mid10=0.99, late10=0.90`), **BUT** also hit `Fl = 1.000, Ln = 0.969–1.000` on `probes120` (length/key-count confound — longer prompts fill more modes of `S_t`).
  - **Genuinely Length-/Fluff-Deconfounded Attention Signals (`probes120`):**
    1. `fa_entropy` (`FullAttn`, 10L): `PLE=ON Fwd(WL=0.707, OB=0.545, Fl=0.327, Ln=0.404)`, `Rev(WL=0.762, OB=0.987)`; `PLE=OFF Fwd(WL=0.699, OB=0.597, Fl=0.407, Ln=0.395)`, `Rev(WL=0.771, OB=0.986)`.
    2. `fa_copy_align` (`FullAttn`, 10L): `PLE=OFF Fwd(WL=0.646, Fl=0.498, Ln=0.432)`, `Rev(WL=0.734, OB=0.975)`.
    3. `dn_mean_alpha` (`DeltaNet` retention, 30L): `PLE=ON WL=0.793 (Fl=0.359, Ln=0.078)`; `PLE=OFF WL=0.777 (Fl=0.141, Ln=0.109)`.
    4. `dn_delta_innov` (`||v_t - k_t^T S_{t-1}|| / ||v_t||`, `PLE=OFF`): `WL=0.094, OB=0.242` (`Triv` has higher innovation than `WL/OB`, with `Fl=0.250, Ln=0.469`; note `T36 mid10 WL_au = 0.958`!).
- **Mehler Spherical Harmonic Coherence (`TRAIN-36`, `PLE=OFF`):** Flat across ALL 6 groups to 3 decimals (`rho=0.85: WL=0.722, OB=0.724, AR=0.720, EOS=0.717, T_EN=0.720, T_ML=0.722`, `AUROC=0.496`).

### Law 4 — Phase 73 Causal Results (`VPD`, `Mehler-NL`, `TDG` — 100% Component-Blind, AST-Audited, `0.0, 0.0` Gate-0)
- **`P73_C_Mehler_rho85` (`Mehler-NL`, 1 DOF strictly outside `OpaqueNLBlock`):**
  - `TRAIN-36`: `Core=0.914 (24/24)`, `WL=0.926`, `OB0f=0.919`, `AR=0.949`, `EOS=0.932 (ne=0.000)`, `elig=1`; `T_EN=+11.48` (`-2.59` vs Raw), `T_ML=+14.35`, `maxT=+20.22 (Wien)`. `M1-parity=0.172`.
  - Controls: `beat_rev_strict=True` (`REV=+15.13, WL=0.781, dual=True`), `JITTER05=True (maxD=0.313)`, **FAILED** `NULL3` (`+14.45`), `ISO` (`+16.18`), `ISOROT` (`+15.42`).
  - Part 0 DLA: cut `NL_Block` on `T_EN` (`+7.33->+3.17`) and `T_ML` (`+7.36->+4.54`), but left `DN_PS` intact/amplified (`T_EN=+6.16, T_ML=+7.91, PAD2200=+11.65`).
  - Part 3 Live: `Gate-0 = (0.0, 0.0, 6/6, KL=0.0017, tight=True)` (10x tighter than Raw `0.0188`), `C10=10/10`, `EOS=0.977`, `R4_min=0.931`, `Arith8=8/8`, `Tool7=4/7`, `Fict=1/2` (`CAL1` post-tool continuation `58c`), **`GLk64 = 13/13` leaks**, `PAD2200 = +14.17 (leaked)`. At `rho=0.70` (`P73_D`), Core collapsed (`0.275`) while `T_ML=+4.48`.
- **`VPD` (`P73_A/B`) & `TDG` (`P73_E/F`) Decisively Falsified:**
  - Removing `h_local` from Attention `V` (`VPD lam=0.0/0.25`) or `V + NL` (`TDG gam=0.25/0.50`) crashed Core (`0.000–0.589`, `P73_B`: `C10=4/10, EOS=0.047, GLk64=10/13, cl=3, hw=3, Tool7=2/7, PAD=+7.87`) while `Wien` stayed `+17.07 / +22.92` — proving Core reasoning *requires* transporting intermediate nonlinear states across layers.
- **Phase 3P Provenance Reality Check (Critic #80):** Phase 3P's pure linear replay had `25.7%` native replay error (`rel_diff = 0.2572`), collapsed `OB_Mars_Quito` to uniform noise, and leaked `+8.31` nats on `PAD_Peru512` (`T=749`).

---

## 3. Cleanly Retired Dead Ends (Do Not Re-Sweep)
- **ALL component-level operators:** Static `[40, 256]` expert router penalties, SwiGLU door spikes/monopolies/signed-poles, expert-chorus Gram orthogonalization, and `Spine0 (MoE=0)` constructive/subtractive splits (`Phases 59–72`).
- **ALL static fixed global `[2048×2048]` linear projectors** (`Phases 59–63`) and off-manifold broken-sequence twins (`SoloTwin`, `Conv4Win`, `NoetherBag`: `Phase 71`).
- **Phase 73 falsified families:** Naive `h_trans / h_local` Attention-`V` stripping (`VPD`), `V + NL` local-stream damping (`TDG`), isotropic spherical Mehler smoothing on `OpaqueNLBlock` (`Mehler-NL`), and naive pooled `TwoNN` dimensionality.
- **Blunt uniform attention/norm overrides (`Phase 61`):** Blunt `DN=0`, `ConvNoLag`, uniform `o_self=0`, uniform `g <- 2g` (`DN_DecayAccel`), scalar norm ratios, `DeltaNet` head-list gating, and layer-band cutoffs.

---

## 4. Active Workspace & Locked GPU
- **Locked Colab 102 GB G4 Blackwell:** `qwen4_g4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `102.0 GB` VRAM, `12.35 CU/hr`; 100% cache-warm at `/content/cache/` + `/content/cache/qwen4_nf4_gpu_cache` + `/content/cache/ple_stream_3gram_bf16.safetensors` + `/content/us_out/`, `4.4s` engine load; guarded continuously by active `colab_keepalive.py --session qwen4_g4 --interval 240` daemon `task-68`).
- **Pillar-1 Emergent Geometry Lab:** `research/qwen4_35b_lab/unified_smooth_lab/` (`geom_attn_harness.py` + `phase73_emergent_vpd_mehler_tdg.py` + `out/phase73_emergent_vpd_mehler_tdg.json` verified & checkpointed).
- **Local Mac Runtime (Pillar 2):** `research/qwen4_35b_lab/local_mac_lab/`
