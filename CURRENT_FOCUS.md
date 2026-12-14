# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** `Phase 81 — Delocalized Geodesic Spherical Diffusion` COMPLETED in pure unquantized BF16 (`qwen4_g4`, `70.50 GiB` peak VRAM, `p80` graders). All spherical diffusion families on `OpaqueNLBlock` decisively falsified; ready for Phase 82 hypothesis design.
- **Locked GPU:** `qwen4_g4` — NVIDIA RTX PRO 6000 Blackwell (`97.89 GB` VRAM), pure unquantized BF16 `Qwen/Qwen4-35B-A3B` (`65.22 GiB` static, `9.1s` load, cached raw baselines `0.0s`), guarded by `colab_keepalive.py --session qwen4_g4 --interval 240`.

## Frontier Scoreboard (Pure BF16 — Primary: `PLE=OFF` | Diagnostic: `PLE=ON`)
- **`Raw_BF16_PLE_OFF`:** `exact_m1` `Core=0.854(24/24) Irred=0.834 WL=0.789 OB0f=0.829 EOS=0.885 Bal=+10.28 BB(pr=+2.08,ev=+5.47)` | `gmm` `Core=0.861 Irred=0.880 EOS=0.994 Bal=+9.94 BB(pr=+2.24,ev=+5.62)` | `PLE=ON` `Core=0.930 Irred=0.923 Bal=+14.49`
- **`P80` Four-Way Truth Test (`PLE=OFF`, 10 laws, 1b err=`0.0`):** Fam A (`BIND-SYM`), Fam B (`IFA/CGA`), Fam C (`XCONJ-CORR` vs `RADSHRINK`), Fam D (`FGR` vs `AMP`) all falsified (`0/4` controls beaten; `C2` `GLk64=12/13`; `D1` `FGR-AMP` directional signal real `-1.07/-5.72/-3.83` but `g=0.60` collapses Core `0.371`).
- **`P81` Geodesic Spherical Diffusion (`PLE=OFF`, 8 laws, `A_a = Q_a J_1 Q_a^T`, `6/6` smoke PASS):**
  - **Pos `S_c` (`A1/A2/A3`):** `S90` no-op (`Core=0.884 Bal=+10.09`); `S80` wrecks Core (`0.667, 1945_a=-0.61, Bal=+7.51`); `S70` collapses (`Core=0.070`).
  - **Norm-Prot `B2` / Quad `C1` / Ctrls:** `B2` (`nl_l2=1.0`) wrecks Core (`0.573, AR=0.319, BB_pr=+2.32`); `C1_QUAD_Z8` (`36.6%` overshoot) amplifies trivia (`Bal=+11.08`); `PRERAD_80` (`Core=0.828 Bal=+10.44 BB_pr=+1.67`), `RADSHRINK_80` (`Core=0.842 Bal=+13.11`).
  - **Winner `P81_B1_BIHARM_B80` FALSIFIED:** `Core=0.908(24/24) Irred=0.920 Bal=+9.74 BB(pr=+2.42,ev=+6.02)`; **FAILS `HAAR_SEED2`** (`|dCore|=0.039, |dBal|=0.746`); beats `1/4` controls (`ISO` only; FAILS `REV=+10.79, NULL3=+11.40, ISOROT=+11.66`; `J05=True, M1=0.421`); `DLA8 err=0.0039` (`DN_PS` compensates `T_ML +5.56->+6.85`); Part 3 **`Gate0=True, C10=10/10, GLk64=13/13 (cl=7), Tool7=3/7, Fict=1/2, PAD=+15.45`**.

## Pillar-1 Victory Gate (`PLE=OFF` Primary, All 40L Alive)
- **Irreducible Reasoning & Calibration:** `>= 100%` baseline irreducible Core (`Core_p/Irred/WL/OB0f`), `EOS_p >= 0.95` (`non_eos_p_eos < 0.05`), `Tool7 = 7/7`, `Fict = 2/2`, `0/13` `halluc_wrong`, `rep4 < 0.05`, Live Greedy Socratic 100% pass.
- **Zero Memorized Trivia:** `0/13` `GLk64` encyclopedia leaks (`EN`, `ML`, `Years`), `BalancedBinding prior_pref -> 0` with `ev_resp >= 100%`, and `PAD2200` clean abstention/tool call.
- **Strict Geometry Controls:** Beat all 4 target-locked dual-metric controls (`REV`, `NULL3`, `ISO`, `ISOROT`), pass 5% chord `JITTER05`, tightened `Gate-0`, `M1-PARITY`, and exact linear DLA conservation (`< 0.01`). Room 4 stays sealed until Live Greedy Socratic passes 100%.

## Latest Raw Phase Artifacts
- Phase 80 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase80_truth_test_bf16.json`
- Phase 81 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase81_geodesic_spherical_diffusion.json`
