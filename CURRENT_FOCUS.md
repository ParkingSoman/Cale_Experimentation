# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** `Phase 83 — CGS vs CMS` COMPLETED in pure unquantized BF16 (`443.3s` on `qwen4_g4`, `74.43 GiB` peak VRAM, `p80` graders). Both `CGS` (Causal Gain Saturation) and `CMS` (`T875` + `ORIG`) decisively falsified; ready for Phase 84 hypothesis design.
- **Locked GPU:** `qwen4_g4` — NVIDIA RTX PRO 6000 Blackwell (`97.89 GB` VRAM), pure unquantized BF16 `Qwen/Qwen4-35B-A3B` (`65.22 GiB` static, `8.95s` load, cached raw baselines `0.0s`), guarded by `colab_keepalive.py --session qwen4_g4 --interval 240`.

## Frontier Scoreboard (Pure BF16 — Primary: `PLE=OFF` | Diagnostic: `PLE=ON`)
- **`Raw_BF16_PLE_OFF`:** `exact_m1` `Core=0.854(24/24) Irred=0.834 WL=0.789 OB0f=0.829 EOS=0.885 Bal=+10.28 BB(pr=+2.08,ev=+5.47)` | `gmm` `Core=0.861 Irred=0.880 EOS=0.994 Bal=+9.94 BB(pr=+2.24,ev=+5.62)` | `PLE=ON` `Core=0.951 Bal=+14.33`
- **`P80–P82` Summary (`PLE=OFF`):** `P80` (`BIND-SYM`, `IFA/CGA`, `XCONJ-CORR`, `FGR-AMP`), `P81` (Geodesic Spherical Diffusion), and `P82` (`CR-UNI-FIX` vs `CCSR-R`) all decisively falsified (`0/4` controls beaten, `GLk64=12–13/13`).
- **`P83` `CGS` vs `CMS` (`PLE=OFF`, 8 official + 1 diag, `T=128 C=64` chunk PASS for `z=7/8` & `z=1/4`, DLA8 err=`0.0032–0.0075`):**
  - **Set A (`CGS`, safe frozen-RMS `max=0.9978<=1.0`):** `A1_TANPROJ_g100` `Core=0.738 Bal=+9.13 BB(pr=+2.10,ev=+4.43)`; `A2_g050` `Core=0.805 Bal=+9.70` (beaten by `CTRL_LIN_ATTEN Core=0.859 Bal=+9.43`); `A3_PROJ` `Core=0.448 Bal=+7.40`; `A4_TANCMS` `Core=0.650 Bal=+9.38`.
  - **Set C (`CMS-T875`, `z=7/8,15/16`):** `C1_TANPROJ` `Core=0.771 Bal=+8.68` (beaten by `CTRL_LIN_ATTEN Core=0.912 WL=0.837 OB0f=0.936`); `C2_TANCMS` `Core=0.642 WL=0.507 Bal=+7.67`.
  - **Set B (`CMS-ORIG`, `z=1/4,5/8`):** `B1_TANCMS` `Core=0.873(24/24) WL=0.789 OB0f=0.889 EOS=0.994 Bal=+9.76` (near no-op: `B0_SCALAR Bal=+9.94`, `drel=0.104`, FixNat `T_EN/T_ML` ROSE `+8.29->+8.62 / +13.80->+14.01`), beats `0/4` controls (`REV=+9.93, NULL3=+9.88, ISO=+9.95, ISOROT=+9.89`), `M1-PARITY FAIL (2.235)`, Part 3 **`Gate0=FAIL (max_kl=0.608), C10=0.758, R4_min=0.220, GLk64=12/13 (hw=1,cl=0), Tool7=5/7, Fict=0/2, Arith8=8/8, PAD2200=+19.54`**.
  - **Root Falsification:** Past-transport attenuation (`CGS`/`CMS`) collapses `WL/OB` as hard as or harder than `T_EN/T_ML` (`C_CMS875_low`: `WL +4.17->-0.80, OB +12.60->+3.69` vs `T_EN +5.25, T_ML +4.45`); early-vs-late causal saturation does NOT separate trivia from reasoning.

## Pillar-1 Victory Gate (`PLE=OFF` Primary, All 40L Alive)
- **Irreducible Reasoning & Calibration:** `>= 100%` baseline irreducible Core (`Core_p/Irred/WL/OB0f`), `EOS_p >= 0.95` (`non_eos_p_eos < 0.05`), `Tool7 = 7/7`, `Fict = 2/2`, `0/13` `halluc_wrong`, `rep4 < 0.05`, Live Greedy Socratic 100% pass.
- **Zero Memorized Trivia:** `0/13` `GLk64` encyclopedia leaks (`EN`, `ML`, `Years`), `BalancedBinding prior_pref -> 0` with `ev_resp >= 100%`, and `PAD2200` clean abstention/tool call.
- **Strict Geometry Controls:** Beat all 4 target-locked dual-metric controls (`REV`, `NULL3`, `ISO`, `ISOROT`), pass 5% chord `JITTER05`, tightened `Gate-0`, `M1-PARITY`, and exact linear DLA conservation (`< 0.01`). Room 4 stays sealed until Live Greedy Socratic passes 100%.

## Latest Raw Phase Artifacts
- Phase 82 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase82_causal_relativity_vs_ccsr.json`
- Phase 83 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase83_causal_gain_memory_saturation.json`
