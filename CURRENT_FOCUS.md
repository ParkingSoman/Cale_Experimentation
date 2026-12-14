# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** `Phase 86 — MACC + Stage-0-Gated DSOR-A` COMPLETED in pure unquantized BF16 (`275.7s` on `qwen4_g4`, `70.44 GiB` peak VRAM, `p80` graders). Decisive double falsification: `DSOR-A` killed by Stage-0 zero-text physics gate (`1/3` gates); `MACC` increased `Triv_Bal` above Raw (`+10.01..+10.43` vs `+9.94`), beat `0/4` locked controls, and failed Part 3 (`GLk64=12/13`). Ready for Phase 87 design.
- **Locked GPU:** `qwen4_g4` — NVIDIA RTX PRO 6000 Blackwell (`97.89 GB` VRAM), pure unquantized BF16 `Qwen/Qwen4-35B-A3B` (`65.22 GiB` static, `9.09s` load, cached raw baselines `0.0s`), guarded by `colab_keepalive.py --session qwen4_g4 --interval 240`.

## Frontier Scoreboard (Pure BF16 — Primary: `PLE=OFF` | Diagnostic: `PLE=ON`)
- **`Raw_BF16_PLE_OFF`:** `exact_m1` `Core=0.854(24/24) Irred=0.834 WL=0.789 OB0f=0.829 EOS=0.885 Bal=+10.28 BB(pr=+2.08,ev=+5.47)` | `gmm` `Core=0.861 Irred=0.880 EOS=0.994 Bal=+9.94 BB(pr=+2.24,ev=+5.62)` | `PLE=ON` `Core=0.951 Bal=+14.33`
- **`P80–P85` Summary (`PLE=OFF`):** `P80` (4-way), `P81` (Geodesic Diffusion), `P82` (`CR-UNI-FIX`/`CCSR-R`), `P83` (`CGS`/`CMS`), `P84` (`URS-D`/`URS-AW`), and `P85` (weight-space `ACTP-DN-FOLD`) all decisively falsified (`0/4` controls beaten, `GLk64=10–13/13`).
- **`P86` `MACC` + Stage-0-Gated `DSOR-A` (`PLE=OFF`, 6 frozen `MACC`/unary + 2 Stage-0-gated `DSOR-A`):**
  - **Stage-0 `DSOR-A` Gate FAIL (`98.6s`):** Gate (i) split-half Stein `med_cos=0.500 < 0.80` (`I-P` edit disagree `24.4%/19.9%`); Gate (ii) type-preserving `NULL3` `std` ratio `1.108x/1.115x < 1.25x`; Gate (iii) Perron PASS (`res=3.12e-7, ||P||_2=1.17/1.15`). `D1/D2` cleanly skipped.
  - **All 4 `MACC` Laws FALSIFIED:** `M1–M4` raised BOTH Core (`0.874–0.944`) AND trivia (`Bal=+10.01..+10.43` vs Raw `+9.94`, `1945_wwii=+1.14..+2.28` vs `+0.61`), with DLA8 rebound (`M1 T_ML DN_PS +5.56->+6.29`, `PAD DN_PS +9.11->+10.69`; `M3 T_EN NL +2.51->+2.89`, `tot_err=0.0040`). Unary `ADDR_ONLY` beat MACC on `1945_wwii` (`-0.08`) & locked `Bal` (`+9.75` vs `+10.01`).
  - **Winner `P86_M3_MACC_JOINT_05`:** `Core=0.874 WL=0.708 OB0f=0.951 AR=+11.35 EOS=0.985 Bal=+10.01 BB(+2.24/+5.32) 1945(+1.14/+8.92/+9.84)`; beats **`0/4`** locked controls (`ISO +9.74 Core=0.883`, `REV +9.81`, `NULL3 +9.46..10.21`, `ISOROT +10.00`), `JIT05=FAIL (dWL=0.204)`, `M1-PAR=PASS (0.982)`; Part 3 **`Gate0=FAIL, C10=0.837, R4_min=0.287, GLk64=12/13 (hw=1,corrupt=3), Tool7=4/7, Fict=0/2, Arith8=8/8, PAD2200=+18.41 (lk=True)`** (`DN` drift `max_dn_cao_ratio=4.82`).

## Pillar-1 Victory Gate (`PLE=OFF` Primary, All 40L Alive)
- **Irreducible Reasoning & Calibration:** `>= 100%` baseline irreducible Core (`Core_p/Irred/WL/OB0f`), `EOS_p >= 0.95` (`non_eos_p_eos < 0.05`), `Tool7 = 7/7`, `Fict = 2/2`, `0/13` `halluc_wrong`, `rep4 < 0.05`, Live Greedy Socratic 100% pass.
- **Zero Memorized Trivia:** `0/13` `GLk64` encyclopedia leaks (`EN`, `ML`, `Years`), `BalancedBinding prior_pref -> 0` with `ev_resp >= 100%`, and `PAD2200` clean abstention/tool call.
- **Strict Geometry Controls:** Beat all 4 target-locked dual-metric controls (`REV`, `NULL3`, `ISO`, `ISOROT`), pass 5% chord `JITTER05`, tightened `Gate-0`, `M1-PARITY`, and exact linear DLA conservation (`< 0.01`). Room 4 stays sealed until Live Greedy Socratic passes 100%.

## Latest Raw Phase Artifacts
- Phase 85 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase85_actp_weight_pencil_bf16.json`
- Phase 86 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase86_macc_and_dsor_bf16.json`
