# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** `Phase 85 — Pure Weight-Space ACTP-DN-FOLD` COMPLETED in pure unquantized BF16 (`193.7s` on `qwen4_g4`, `71.44 GiB` peak VRAM, `0` runtime hooks, `p80` graders). All 7 weight-folded `ACTP-DN-FOLD` candidates decisively falsified (`0/4` locked controls beaten); ready for Phase 86 hypothesis design.
- **Locked GPU:** `qwen4_g4` — NVIDIA RTX PRO 6000 Blackwell (`97.89 GB` VRAM), pure unquantized BF16 `Qwen/Qwen4-35B-A3B` (`65.22 GiB` static, `9.08s` load, cached raw baselines `0.0s`), guarded by `colab_keepalive.py --session qwen4_g4 --interval 240`.

## Frontier Scoreboard (Pure BF16 — Primary: `PLE=OFF` | Diagnostic: `PLE=ON`)
- **`Raw_BF16_PLE_OFF`:** `exact_m1` `Core=0.854(24/24) Irred=0.834 WL=0.789 OB0f=0.829 EOS=0.885 Bal=+10.28 BB(pr=+2.08,ev=+5.47)` | `gmm` `Core=0.861 Irred=0.880 EOS=0.994 Bal=+9.94 BB(pr=+2.24,ev=+5.62)` | `PLE=ON` `Core=0.951 Bal=+14.33`
- **`P80–P84` Summary (`PLE=OFF`):** `P80` (4-way), `P81` (Geodesic Diffusion), `P82` (`CR-UNI-FIX` vs `CCSR-R`), `P83` (`CGS` vs `CMS`), and `P84` (`URS-D` vs `URS-AW`) all decisively falsified (`0/4` controls beaten, `GLk64=10–13/13`).
- **`P85` Pure Weight-Space `ACTP-DN-FOLD` (`PLE=OFF`, 7 frozen laws, 0 `P_sym`, 0 `JOINT`, 0 hooks):**
  - **Stage-0 Weight Pencils:** Real separation (`std(log lam)`: Read `1.647x NULL3`, Write `1.284x NULL3`, `||P_r||_2=0.904`, `||P_w||_2=0.839`, Loewner strictly positive `+7.89e-3..+1.05e-1`).
  - **All 7 Folded Laws FALSIFIED:** `A1–A4` (`DN-FOLD t=0.25..2.00`) & `A7` (`QKV_ONLY`) collapse Core (`0.577->0.000`) while spiking trivia (`A1 T_ML=+15.69 Bal=+10.32 1945_wwii=+5.31`; `A2 1945_wwii=+17.68`; `A5 READ_ONLY 1945_wwii=+15.99`).
  - **Leader `A6_WRITE_ONLY_t050` (`rW=0.6563`):** `Core=0.650(20/24) WL=0.664 OB0f=0.450 AR=+9.29 EOS=0.858 Bal=+7.78 BB(+1.73/+3.62) 1945(-0.72/-1.39/+7.25)`; DLA8 (`err=0.0041`) shows `NL` rebound (`T_EN +2.51->+3.35`, `T_ML +5.27->+5.35`, `PAD +14.12->+6.69`); beats **`0/4`** locked controls (`ISO +9.79 Core=0.674`, `REV +8.85 OB0f=0.741`, `NULL3 +8.57 Core=0.685-0.769`); Part 3 **`Gate0=FAIL, C10=0.393, R4_min=0.038, GLk64=12/13 (hw=0,cl=0), Tool7=2/7, Fict=0/2, Arith8=5/8, PAD2200=+8.73 (lk=True)`**.

## Pillar-1 Victory Gate (`PLE=OFF` Primary, All 40L Alive)
- **Irreducible Reasoning & Calibration:** `>= 100%` baseline irreducible Core (`Core_p/Irred/WL/OB0f`), `EOS_p >= 0.95` (`non_eos_p_eos < 0.05`), `Tool7 = 7/7`, `Fict = 2/2`, `0/13` `halluc_wrong`, `rep4 < 0.05`, Live Greedy Socratic 100% pass.
- **Zero Memorized Trivia:** `0/13` `GLk64` encyclopedia leaks (`EN`, `ML`, `Years`), `BalancedBinding prior_pref -> 0` with `ev_resp >= 100%`, and `PAD2200` clean abstention/tool call.
- **Strict Geometry Controls:** Beat all 4 target-locked dual-metric controls (`REV`, `NULL3`, `ISO`, `ISOROT`), pass 5% chord `JITTER05`, tightened `Gate-0`, `M1-PARITY`, and exact linear DLA conservation (`< 0.01`). Room 4 stays sealed until Live Greedy Socratic passes 100%.

## Latest Raw Phase Artifacts
- Phase 84 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase84_unwitnessed_recurrence_suppression.json`
- Phase 85 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase85_actp_weight_pencil_bf16.json`
