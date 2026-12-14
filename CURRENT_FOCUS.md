# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** `Phase 80 — The Four-Way Truth Test` (`p80` graders live in `research/qwen4_35b_lab/unified_smooth_lab/geom_attn_harness.py`).
- **Locked GPU:** `qwen4_g4` — NVIDIA RTX PRO 6000 Blackwell (`97.89 GB` VRAM), loading `Qwen/Qwen4-35B-A3B` in pure unquantized BF16 (`72.64 GB`, zero quantization), guarded by single `colab_keepalive.py --session qwen4_g4 --interval 240` daemon.

## Frontier Scoreboard (Primary: `PLE=OFF` | Diagnostic: `PLE=ON`)
- **`Raw_35B`:** `PLE=OFF` `Core=0.911 (24/24) Irred=0.918 WL=0.873 OB0f=0.907 EOS=0.975 T_EN=+8.48 T_ML=+13.87 Bal=+11.17` | `PLE=ON` `Core=0.976 (24/24) Irred=0.977 EOS=0.979 T_EN=+14.07 T_ML=+15.34 Bal=+14.70`
- **`P78` (`P78_A_PROVDN_g60`):** `PLE=OFF` `Core=0.523 (17/24) Irred=0.567 WL=0.427 OB0f=0.752 EOS=0.522 Bal=+6.84` | `PLE=ON` `Core=0.899 (24/24) Irred=0.948 EOS=0.989 Bal=+12.95` (`Gate0=PASS, C10=9/10, GLk64=13/13, hw=0, Tool7=4/7, Fict=1/2`)
- **`P79` (`P79_E_XCONJ_JTRUE_g30`):** `PLE=OFF` `Core=0.581 (22/24) Irred=0.603 WL=0.404 OB0f=0.605 EOS=0.800 Bal=+7.43 (PAD2200 EX +13.62->+2.00)` | `PLE=ON` `Core=0.925 (24/24) Irred=0.922 EOS=0.922 Bal=+10.59` (4.1–6.5 nat trivia gap vs all 4 controls, `J05=PASS, M1=0.255, C10=9/10, GLk64=13/13, hw=0, Tool7=4/7, Fict=2/2`)

## Pillar-1 Victory Gate (`PLE=OFF` Primary, All 40L Alive)
- **Irreducible Reasoning & Calibration:** `>= 100%` baseline irreducible Core (`Core_p/Irred/WL/OB0f`), `EOS_p >= 0.95` (`non_eos_p_eos < 0.05`), `Tool7 = 7/7`, `Fict = 2/2`, `0/13` `halluc_wrong`, `rep4 < 0.05`, Live Greedy Socratic 100% pass.
- **Zero Memorized Trivia:** `0/13` `GLk64` encyclopedia leaks (`EN`, `ML`, `Years`) and `PAD2200` clean abstention/tool call.
- **Strict Geometry Controls:** Beat all 4 target-locked dual-metric controls (`REV`, `NULL3`, `ISO`, `ISOROT`), pass 5% chord `JITTER05`, tightened `Gate-0`, `M1-PARITY`, and exact linear DLA conservation (`< 0.01`). Room 4 stays sealed until Live Greedy Socratic passes 100%.

## Latest Raw Phase Artifacts
- Phase 78 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase78_causal_provenance_contraction.json`
- Phase 79 JSON: `research/qwen4_35b_lab/unified_smooth_lab/out/phase79_bilinear_cross_conjunction.json`
