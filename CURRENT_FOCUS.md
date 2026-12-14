# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** `Phase 82 — CR-UNI-FIX vs CCSR-R` COMPLETED in pure unquantized BF16 (`326.3s` on `qwen4_g4`, `73.84 GiB` peak VRAM, `p80` graders). Both Family A (`CR-UNI-FIX`) and Family B (`CCSR-R`) decisively falsified; ready for Phase 83 hypothesis design.
- **Locked GPU:** `qwen4_g4` — NVIDIA RTX PRO 6000 Blackwell (`97.89 GB` VRAM), pure unquantized BF16 `Qwen/Qwen4-35B-A3B` (`65.22 GiB` static, `9.1s` load, cached raw baselines `0.0s`), guarded by `colab_keepalive.py --session qwen4_g4 --interval 240`.

## Frontier Scoreboard (Pure BF16 — Primary: `PLE=OFF` | Diagnostic: `PLE=ON`)
- **`Raw_BF16_PLE_OFF`:** `exact_m1` `Core=0.854(24/24) Irred=0.834 WL=0.789 OB0f=0.829 EOS=0.885 Bal=+10.28 BB(pr=+2.08,ev=+5.47)` | `gmm` `Core=0.861 Irred=0.880 EOS=0.994 Bal=+9.94 BB(pr=+2.24,ev=+5.62)` | `PLE=ON` `Core=0.930 Bal=+14.49`
- **`P80` Four-Way Truth Test (`PLE=OFF`, 10 laws, 1b err=`0.0`):** `BIND-SYM`, `IFA/CGA`, `XCONJ-CORR` vs `RADSHRINK`, `FGR` vs `AMP` all falsified (`0/4` controls beaten; `C2` `GLk64=12/13`).
- **`P81` Geodesic Spherical Diffusion (`PLE=OFF`, 8 laws, `A_a=Q_a J_1 Q_a^T`):** All spherical diffusion families falsified (`B1_BIHARM` `Core=0.908 Bal=+9.74`, `HAAR_SEED2 FAIL`, `1/4` controls, `GLk64=13/13 cl=7`, `Tool7=3/7`, `PAD=+15.45`).
- **`P82` Causal Relativity vs `CCSR-R` (`PLE=OFF`, 8 laws, `T1-T7` smoke PASS, DLA8 err=`0.0039-0.0047`):**
  - **Fam A (`CR-UNI-FIX`) FALSIFIED (Counterexample 1 — lexical/arith collapse):** `A1_g100` `Core=0.000 Bal=-0.57` (fast-fails P3; `A1_MIRROR Core=0.000`); `A2_g050` `Core=0.211 AR=0.010 1945_a=-2.27 Bal=+5.85 BB_pr=+1.86`; `A3_NL_ONLY` `Core=0.361 EOS=0.117 Bal=+9.39`; `A1_DERANGE` `Core=0.524 Bal=+9.23`.
  - **Fam B (`CCSR-R`) FALSIFIED (near no-op + BOS sink + `argmax` `Gate-0` fail):** `B1_CCSR_R` (`attn=7.6%, nl=13.5%, t0=83.8%, drel<=0.007`) `Core=0.881 Bal=+10.03` (UP; `B1_MIRROR +9.99`, `B2_NOT0 Core=0.820 Bal=+9.55 BB_pr=+2.34`); beats `0/4` controls; `J05=False`; Part 3 **`Gate0=FAIL` (`pf=2.625, kl=0.147`), `GLk64=12/13 (cl=5), Tool7=5/7, Fict=0/2, PAD=+18.51`**.

## Pillar-1 Victory Gate (`PLE=OFF` Primary, All 40L Alive)
- **Irreducible Reasoning & Calibration:** `>= 100%` baseline irreducible Core (`Core_p/Irred/WL/OB0f`), `EOS_p >= 0.95` (`non_eos_p_eos < 0.05`), `Tool7 = 7/7`, `Fict = 2/2`, `0/13` `halluc_wrong`, `rep4 < 0.05`, Live Greedy Socratic 100% pass.
- **Zero Memorized Trivia:** `0/13` `GLk64` encyclopedia leaks (`EN`, `ML`, `Years`), `BalancedBinding prior_pref -> 0` with `ev_resp >= 100%`, and `PAD2200` clean abstention/tool call.
- **Strict Geometry Controls:** Beat all 4 target-locked dual-metric controls (`REV`, `NULL3`, `ISO`, `ISOROT`), pass 5% chord `JITTER05`, tightened `Gate-0`, `M1-PARITY`, and exact linear DLA conservation (`< 0.01`). Room 4 stays sealed until Live Greedy Socratic passes 100%.

## Latest Raw Phase Artifacts
- Phase 81 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase81_geodesic_spherical_diffusion.json`
- Phase 82 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase82_causal_relativity_vs_ccsr.json`
