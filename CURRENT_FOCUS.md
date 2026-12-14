# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** `Phase 84 — Aligned 2048-D URS-D vs URS-AW` COMPLETED in pure unquantized BF16 (`161.2s` on `qwen4_g4`, `70.80 GiB` peak VRAM, single shared 40-layer pass, `p80` graders). Both `URS-D` (across-depth) and `URS-AW` (time-recurrence) + `D0` 8192-D decisively falsified; ready for Phase 85 hypothesis design.
- **Locked GPU:** `qwen4_g4` — NVIDIA RTX PRO 6000 Blackwell (`97.89 GB` VRAM), pure unquantized BF16 `Qwen/Qwen4-35B-A3B` (`65.22 GiB` static, `9.06s` load, cached raw baselines `0.0s`), guarded by `colab_keepalive.py --session qwen4_g4 --interval 240`.

## Frontier Scoreboard (Pure BF16 — Primary: `PLE=OFF` | Diagnostic: `PLE=ON`)
- **`Raw_BF16_PLE_OFF`:** `exact_m1` `Core=0.854(24/24) Irred=0.834 WL=0.789 OB0f=0.829 EOS=0.885 Bal=+10.28 BB(pr=+2.08,ev=+5.47)` | `gmm` `Core=0.861 Irred=0.880 EOS=0.994 Bal=+9.94 BB(pr=+2.24,ev=+5.62)` | `PLE=ON` `Core=0.951 Bal=+14.33`
- **`P80–P83` Summary (`PLE=OFF`):** `P80` (4-way), `P81` (Geodesic Diffusion), `P82` (`CR-UNI-FIX` vs `CCSR-R`), and `P83` (`CGS` vs `CMS`) all decisively falsified (`0/4` controls beaten, `GLk64=12–13/13`).
- **`P84` Aligned 2048-D `URS-D` vs `URS-AW` (`PLE=OFF`, 8 official + 3 diag, 1 shared pass, DLA8 err=`0.0042–0.0054`):**
  - **`D0` 8192-D Blind Spot Confirmed:** `||(I-Q)h||/||h||=0.064`, `||(QCQ-C)h||/||Ch||=0.074`, `Core=0.839 Bal=+9.64`.
  - **Track B (`URS-D` Across-Depth) FALSIFIED:** `B1_RES_NP` `Core=0.772 WL=0.691 OB0f=0.784 AR=+10.06 Bal=+8.09 1945(-2.03/+5.10/+7.46)` — FAILED `Q=I` witness falsifier (`B0_NOWIT 1945_fict=+7.60`, `ROTWIT=+7.71` BOTH beat `B1`!); `B3_WLM_DIAG` (`Core=0.749 Bal=+8.11 1945_fict=+8.56`) still destroys Core.
  - **Track A (`URS-AW` Time-Recurrence) FALSIFIED (Pure Temperature Confound):** `A1_RES_NP` (`Core=0.866 Bal=+9.80`) == `A0_NOWIT` (`+9.80`) == `ROTWIT` (`+9.76`); `A2_RES_CON` (`Core=0.841 Bal=+8.13 con=0.911`) matched by scalar `TEMP_MATCH` (`Core=0.840 Bal=+8.26`), beats `0/4` controls (`REV=+8.64 NULL3=+8.82 ISO=+9.03 ISOROT=+8.46`), `M1-PARITY FAIL (2.078)`, Part 3 **`Gate0=FAIL (B1=True tok=True max_kl=0.081), C10=0.618, R4_min=0.035, GLk64=10/13 (hw=2,cl=1), Tool7=5/7, Fict=0/2, Arith8=8/8 (unw=8/8), PAD2200=+19.55`**.

## Pillar-1 Victory Gate (`PLE=OFF` Primary, All 40L Alive)
- **Irreducible Reasoning & Calibration:** `>= 100%` baseline irreducible Core (`Core_p/Irred/WL/OB0f`), `EOS_p >= 0.95` (`non_eos_p_eos < 0.05`), `Tool7 = 7/7`, `Fict = 2/2`, `0/13` `halluc_wrong`, `rep4 < 0.05`, Live Greedy Socratic 100% pass.
- **Zero Memorized Trivia:** `0/13` `GLk64` encyclopedia leaks (`EN`, `ML`, `Years`), `BalancedBinding prior_pref -> 0` with `ev_resp >= 100%`, and `PAD2200` clean abstention/tool call.
- **Strict Geometry Controls:** Beat all 4 target-locked dual-metric controls (`REV`, `NULL3`, `ISO`, `ISOROT`), pass 5% chord `JITTER05`, tightened `Gate-0`, `M1-PARITY`, and exact linear DLA conservation (`< 0.01`). Room 4 stays sealed until Live Greedy Socratic passes 100%.

## Latest Raw Phase Artifacts
- Phase 83 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase83_causal_gain_memory_saturation.json`
- Phase 84 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase84_unwitnessed_recurrence_suppression.json`
