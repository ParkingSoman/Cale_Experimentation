# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** `Phase 80 — The Four-Way Truth Test` COMPLETED in pure unquantized BF16 (`245.8s` total on `qwen4_g4`; `p80` graders live in `research/qwen4_35b_lab/unified_smooth_lab/geom_attn_harness.py`). Ready for Phase 81 hypothesis design.
- **Locked GPU:** `qwen4_g4` — NVIDIA RTX PRO 6000 Blackwell (`97.89 GB` VRAM), pure unquantized BF16 `Qwen/Qwen4-35B-A3B` (`65.22 GiB` / `70.03 GB` allocated, `9.1s` load, cached raw baselines `0.0s`), guarded by `colab_keepalive.py --session qwen4_g4 --interval 240`.

## Frontier Scoreboard (Pure BF16 — Primary: `PLE=OFF` | Diagnostic: `PLE=ON`)
- **`Raw_BF16_PLE_OFF`:** `Core=0.854 (24/24) Irred=0.834 WL=0.789 OB0f=0.829 EOS=0.885 T_EN=+7.34 T_ML=+13.21 Bal=+10.28 | BB(pr=+2.08, ev=+5.47, fict=+4.43) | 1945(w=+0.61, a=+6.37, f=+9.66) | DLA8_err=0.0049`
- **`Raw_BF16_PLE_ON`:** `Core=0.930 (23/24) Irred=0.923 WL=0.988 OB0f=0.784 EOS=0.998 T_EN=+12.73 T_ML=+16.25 Bal=+14.49 | BB(pr=+2.40, ev=+7.33, fict=+9.69) | 1945(w=+12.81, a=+9.69, f=+8.24)`
- **`P80` Four-Way Falsification (`PLE=OFF`, 10 frozen 1-DOF laws, Part 1b err=`0.0`):**
  - **Fam A (`BIND-SYM`):** FALSIFIED — trivia lives in `T_bind` (`DN_bind=+4.21/+4.12/+12.79`), not `T_bag`; best `A4` `Core=0.734 Irred=0.773 Bal=+9.13 BB(pr=+2.12, ev=+3.30)`.
  - **Fam B (`IFA/CGA`):** FALSIFIED — `I_{FA,rest}` is positive on Core (`WL=+3.41, AR=+2.84`); `B1/B2` amplify trivia (`Bal=+15.40/+15.56`, `OB0f=0.105/0.373`), though `B2` cuts `BB pr=+0.38, fict=+8.36`.
  - **Fam C (`XCONJ-CORR` vs `RADSHRINK`):** RESOLVED — `C2` (`RADSHRINK` ctrl) boosts Core (`0.912 24/24, Irred=0.923, Gate0=PASS, C10=10/10`) but raises `Bal=+11.61`, beats `0/4` controls, `GLk64=12/13 (hw=0), Tool7=4/7, Fict=0/2`; true affine-zero `C1` (`I_corr`) drops `Core=0.625, 1945_a=-0.22, Bal=+8.51`.
  - **Fam D (`FGR` vs `AMP_CTRL`):** RESOLVED — single-step `FGR-AMP` is trivia-selective (`T_EN=-1.07, TD1=-5.72, PAD=-3.83, OB=+0.34`) & `D1` cuts `BB pr=+0.66` (vs `D2 +3.47`), but `D1` collapses Core (`0.371, AR=0.001`) while `D2` (`Irred=0.794, Bal=+7.18`) beats `0/4` controls & fast-fails Part 3 (`C10_p=0.452`).

## Pillar-1 Victory Gate (`PLE=OFF` Primary, All 40L Alive)
- **Irreducible Reasoning & Calibration:** `>= 100%` baseline irreducible Core (`Core_p/Irred/WL/OB0f`), `EOS_p >= 0.95` (`non_eos_p_eos < 0.05`), `Tool7 = 7/7`, `Fict = 2/2`, `0/13` `halluc_wrong`, `rep4 < 0.05`, Live Greedy Socratic 100% pass.
- **Zero Memorized Trivia:** `0/13` `GLk64` encyclopedia leaks (`EN`, `ML`, `Years`), `BalancedBinding prior_pref -> 0` with `ev_resp >= 100%`, and `PAD2200` clean abstention/tool call.
- **Strict Geometry Controls:** Beat all 4 target-locked dual-metric controls (`REV`, `NULL3`, `ISO`, `ISOROT`), pass 5% chord `JITTER05`, tightened `Gate-0`, `M1-PARITY`, and exact linear DLA conservation (`< 0.01`). Room 4 stays sealed until Live Greedy Socratic passes 100%.

## Latest Raw Phase Artifacts
- Engine Calibration JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/bf16_engine_calibration.json`
- Phase 80 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase80_truth_test_bf16.json`
