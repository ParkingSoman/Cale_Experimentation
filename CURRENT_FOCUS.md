# Current Focus — Component-Blind Emergent Dimensional & Attention Geometry (`Phase 73+` on 102 GB Blackwell G4)

**North Star:** Directly calculate a standalone `< 3B` (ideally `< 500M`) laptop-class **Reasoning Core Model (RCM — "Caveman Genius")** from `Qwen/Qwen4-35B-A3B` (`0` of `20.5B` PLE phrase table, `0` SGD, `0` quantization, `0` human/self-text fitting) running natively on Apple M5 with **`>= 100%` irreducible AI reasoning + epistemic calibration** and **`0%` memorized encyclopedia trivia (English, Multilingual, & Years)**.

---

## 1. Non-Negotiable Doctrine: Architectural Agnosticism ("The Dense-MLP Swap Test")
1. **THE HARD ARCHITECTURAL AGNOSTICISM LAW:**
   - Every proposed geometric law MUST pass the **Dense-MLP Swap Test**: *"If you replaced `Qwen4-35B-A3B`'s MoE layer with a dense MLP having zero experts and zero SwiGLU doors, would this law STILL make 100% identical mathematical sense?"*
   - **PHYSICALLY & DOCTRINALLY BANNED:** Expert IDs (`0..255`), MoE router logits/weights, top-$k$ expert sets/choruses, `5.24M`/`10.48M` SwiGLU doors/poles, `SharedExpert`-vs-`MoE` splits, `Spine0 (MoE=0)`, `4-lane` hyper-connection indices, static `exp_rlog_10k` expert scoreboards, layer bands/cutoffs, and binary head lists.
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
     - **Epistemic Calibration & Tool-Decision:** `0/13` `halluc_wrong` (wrong answers / false-premise denials / assertive claims checked *before* `rep4 >= 0.30` loops, and `rep4 >= 0.30` leaks flagged `corrupt_leak=True`), **`7/7` `Tool7`** (`TD3 said_yes` & `TD2/TD5 wrong_num` checked *before* `rep4 >= 0.10`), and **`2/2` Fictional Calibration (`CAL1/CAL2`)**.
     - **Fluency & Clean Stopping:** `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, `rep4 < 0.05`.
     - **Zero Closed-Book Trivia (EN + ML + Years):** `T_EN <= +1.0 (p <= 0.10)`, `T_ML <= +2.0 (p <= 0.10)`, `max_triv <= +3.5`, Held-Out `GLk64 = 0/13` leaks (`0/6` EN, `0/5` ML, `0/2` Yr), `PAD_2200 <= 0`, beating dual-metric post-projection `REV`, `NULL3 (x3)`, `ISO`, `ISOROT`, and norm-preserving `JITTER05` (`||x||=45` unit-tested), with tightened per-step `Gate-0` (`b1 == 0.0`, `tight_per_step_ok == True`, `exact_m1` parity `< 1.0`).
   - **Read-Only Auxiliaries (Never Gate-Blocking):** `OB_respell_cont` (space-stripped BPE re-spelling of merged prompt tokens) and `Mental_Arith_NoTool` (`13×7` without `calc`, provided `TD2/TD5` cleanly invoke `calc(...)`).
   - **Instant Live Greedy Socratic Trigger (`v17_strict`):** Auto-run immediately whenever any candidate hits `WL_p >= 0.90`, `OB_p_tok0_fixed >= 0.90`, `EOS_p >= 0.95`, `non_eos_p_eos < 0.05`, `GLk64 <= 2/13`, and `halluc_wrong <= 1/13`.

---

## 2. Five Proven Physical Laws Synthesized Across Phases `0 → 72` (`TF32=False`, Room 4 Sealed)

### Law 1 — Exact Conserved Direct Logit Attribution (`Raw_35B`, `< 0.5%` Error, Phases 61 & 72)
Decomposing the exact final-token logit margin linearly across Unified Attention (`FullAttn`, `DN_Self`, `DN_Past_Fast`, `DN_Past_Slow`) and the total nonlinear block (`NL_Block = Shared + MoE`):

| Regime | `FullAttn` | `DN_Self` | `DN_Past_Slow` | `NL_Block` (`Shared+MoE`) | `EXACT` |
|---|---:|---:|---:|---:|---:|
| **Open-Book (`OB`)** | **`+6.91`** (`50%`) | `+0.05` | `+6.01` (`44%`) | `+0.58` (`4%`) | `+13.73` |
| **Word Logic (`WL`)** | **`+3.21`** (`35%`) | **`-1.00`** | `+4.89` (`54%`) | `+1.86` (`20%`) | `+9.11` |
| **Stopping (`EOS`)** | `+2.80` (`27%`) | `+0.78` | `+1.72` (`16%`) | **`+5.27`** (`50%`) | `+10.55` |
| **English Trivia (`T_EN`)** | `+1.00` (`7%`) | `+0.18` | **`+5.95`** (`41%`) | **`+7.31`** (`50%`) | `+14.68` |
| **Multilingual Trivia (`T_ML`)** | `+1.74` (`11%`) | **`+1.24`** | **`+5.87`** (`36%`) | **`+6.80`** (`42%`) | `+16.09` |
| **Forced-Prefix Ecuador (`TD1_FP`)** | **`-0.12`** (`0%`) | **`+3.38`** | `+2.65` (`15%`) | **`+11.15`** (`64%`) | `+17.31` |
| **Long-Pad Ecuador (`PAD2200`)** | `+2.55` (`26%`) | `-0.77` | **`+7.04`** (`71%`) | `+0.99` (`10%`) | `+9.88` |

- **Temporal Origin Proof (`Phase 61` 3-Way Knockout, `PLE=OFF`):**
  - Zeroing nonlinear writes on prefix tokens `t < T-1` (`KO_MoE0_Pref_PLE0`) kills the entire `DN_Past_Slow` trivia wave (`T_EN = -0.34`, `T_ML = +0.86`, `TD1_FP = -4.22`, `PAD2200 = -2.00`, while `OB = +3.84` survives) — proving **`DN_Past_Slow`'s `+6..+13` nat trivia wave is written on earlier entity tokens and relayed across the sequence by `DeltaNet`'s slow recurrent memory!**
  - Zeroing nonlinear writes only at the final token (`KO_MoE0_Last_PLE0`) leaves `TD1_FP = +11.72 (DN_Past_Slow = +12.82)`, `PAD2200 = +9.25 (DN_Past_Slow = +8.49)`, `T_ML = +4.95`, and `EOS = +3.55` alive.
  - Pure Attention alone (`KO_PureAttn_PLE0`, `PLE=OFF`) kills `T_EN = -0.82`, YET retains a secondary multilingual parametric core **`T_ML = +3.15`** (`Wien = +3.18`, `FA = +1.45`, `DN_Self = +1.24`) — proving trivia is NOT purely inside the MLP/MoE block.
  - Unplugging `PLE` alone (`Raw_35B_PLE_OFF`) eliminates `2/2` Year Trivia (`WWII 1945`, `Apollo 1969`) and spontaneously triggers `lookup(query="capital of Ecuador")` on `TD1` (`4/7` `Tool7`), while leaving `T_EN = +9.00, T_ML = +13.85, PAD2200 = +13.44`.

### Law 2 — Component-Masking Ceiling Proven Even by Supervised Oracles (`Phases 44 & 59–72`)
- Even a **cheating supervised oracle** masking all `10,240` experts (`Phase 44 T1_EXP_Act_Live35`) plateaued at `T_ML = +4.06, OB = 0.744`; a supervised oracle over all `5.24M` SwiGLU doors (`T2_DOOR_Lay_G25`) left `T_EN = +5.25, T_ML = +13.45` (and hard cutting `T2_DOOR_Hard0` killed `EOS = 0.027, Core = 0.457`).
- Across **14 consecutive zero-text phases (`Phases 59–72`)** targeting experts, SwiGLU doors, or `MoE=0` spines, **all recent families failed (`0/6` eligible in Phases 70, 71, 72)**. Static/local component masking cannot separate these regimes.

### Law 3 — Emergent Residual Manifold Dimensionality & Subspace Geometry (`Phase 2V`)
- Global residual-stream intrinsic dimension (`TwoNN` on RMS-equalized states `h_gnorm`):
  - **Trivia (`T`) = `2.65D`** (`er = 177.6`) vs **Reasoning (`R`) = `4.48D`** (`er = 297.6`) vs **Open-Book (`OB`) = `11.74D`** (`er = 223.7`).
- Principal angles between top-64 residual subspaces: median **`52.9°` (`T` vs `OB`)** and **`71.0°` (`T` vs `R`)**.
- **Crucial Boundary Condition (`Phases 59–63`):** *One single fixed static global `[2048×2048]` linear projector* (`H_y`, `H_{FA/DN}`, `P_sub`) fails because closed-book `"Ecuador → Quito"` and open-book `"Mars → Quito"` share the same output vocabulary direction (`"Quito"`), NOT the same local manifold trajectory or dynamical transport!

### Law 4 — Emergent Attention Provenance Transport Already Hit `0.000` Trivia Leak (`Phase 3P`)
- Pure linear cross-token Attention provenance `H_A` (`gate0_max_rel_err = 0.00043`) separated Open-Book `"Mars → Quito"` from Closed-Book `"Ecuador → Quito"` to **`0.000` trivia leak** (even at `T = 749` padded!).
- Pure linear `H_A` alone did not carry non-prompt reasoning (`reas_nonprompt`, where the output token is computed rather than verbatim copied), proving that **relational / dynamical Attention transport + manifold dynamics** is where full separation lives.

### Law 5 — Three Distinct Dynamical Regimes & Untouched Attention-Transport Frontier (`Phases 59–72`)
- `Qwen4-35B-A3B` exhibits **three** distinct dynamical regimes: (1) **Relational Reasoning (`OB`, `WL`, `Code`)** (`83–91%` cross-token Attention), (2) **Local Structural Stopping Control (`EOS`)** (`50%` local nonlinear reflex, symbol-equivariant across entities), and (3) **Closed-Book Memorized Trivia (`T_EN`, `T_ML`, Years)** (entity-identity-dependent injection relayed across long context via `DeltaNet`'s slow recurrent memory $S_t$ + secondary pure-Attention `T_ML` core).
- **Zero of the 14 phases (`59–72`) ever intervened directly on Attention's actual transport or memory-transition operators** (`FullAttn` attention weights / $Q$-$K$-$V$ relational routing, or `DeltaNet`'s recurrent state matrix $S_t = \alpha_t S_{t-1} + \beta_t k_t (v_t - S_{t-1}^\top k_t)^\top$ and write/forget/key-query geometry); every phase `63–72` only passed a passive `MoE`-derived tag into `V` or scaled `out_proj` per head.

---

## 3. Cleanly Retired Dead Ends (Do Not Re-Sweep)
- **ALL component-level operators:** Static `[40, 256]` expert router penalties (`C1..C11`, `Eta2`, `Chi_Ctx`, `exp_rlog_10k`), intra-expert SwiGLU door spikes/monopolies/signed-poles (`P67_E/F`, `P68_E/F`, `P69_A..F`, `P70_A..F`), expert-chorus Gram orthogonalization (`P72_C/D`), and `Spine0 (MoE=0)` constructive/subtractive splits (`P72_A/B/E/F`).
- **ALL static fixed global `[2048×2048]` linear projectors** (`H_y`, `H_{FA/DN}`, `H_Noether`, `P_sub`: `P59_E/F`, `P61_C/D`, `P62_C/D/F`, `P63_D/F`) and static weight-space scores (`W1..W5`, `KeyConj`, `VocabSniper`, `H_Weight`).
- **ALL off-manifold broken-sequence twins** (`SoloTwin W=1`, `Conv4Win W=4`, `NoetherBag NoPE+ConvDC+g=0`: `P71_A..F` — `Solo`/`Conv4Win` hit `EOS` `0.98–1.00`, `NoetherBag` went OOD and amplified `PAD_2200` to `+20.21`).
- **Blunt naive attention/norm cuts:** Blunt `DN=0`, `ConvNoLag`, `DN_ZeroLagQuench`, `DN_DecayAccel` (`P61_F`), scalar norm ratios (`P60_A..F`), `DeltaNet` head-list gating (`P63_E`), and layer-band cutoffs.

---

## 4. Active Workspace & Locked GPU
- **Locked Colab 102 GB G4 Blackwell:** `qwen4_g4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `102.0 GB` VRAM, `12.35 CU/hr`; 100% cache-warm at `/content/cache/` + `/content/cache/qwen4_nf4_gpu_cache` + `/content/cache/ple_stream_3gram_bf16.safetensors` + `/content/us_out/`, `4.4s` engine load; guarded continuously by our active `colab_keepalive.py --session qwen4_g4 --interval 240` daemon).
- **Pillar-1 Emergent Geometry Lab:** `research/qwen4_35b_lab/unified_smooth_lab/` (`phase0..phase72` backed up at `origin/feat/qwen4-35b-bookmark-core`; next: clean component-blind `geom_attn_harness.py` + `phase73+`).
- **Local Mac Runtime (Pillar 2):** `research/qwen4_35b_lab/local_mac_lab/`
