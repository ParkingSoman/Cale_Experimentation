# Cale Standing Principles

- **North Star (Caveman Genius):** Directly calculate a standalone `< 3B` (target `< 500M`) Reasoning Core Model from `Qwen/Qwen4-35B-A3B` (`0` of `20.5B` PLE, `0` SGD, `0` quantization) running natively on Apple M5 with `>= 100%` irreducible reasoning + epistemic calibration (`0/13` `halluc_wrong`, `7/7` `Tool7`, `2/2` Fictional Calibration, fluent `EOS_p >= 0.95`) and `0%` memorized encyclopedia trivia (English, Multilingual, Years).
- **Pillar 1 Before Pillar 2:** Never compress trivia-contaminated layers. First purify `Qwen4-35B-A3B` in pure unquantized BF16 (`PLE=OFF`, all 40 layers alive); then collapse the revealed dead space into `< 3B / < 500M` (as `L26–L39` `MoE` already collapsed `11.27B -> 7.3M` once purified).
- **Layer-Aware Component Separation (Restored Peak Doctrine):** Different layers and blocks do different jobs (`PLE`, `MoE` routed experts, dense `shared_expert`, `DeltaNet` recurrent memory, `FullAttn`). Separating `MoE` from `shared_expert` and treating early (`L00–L25`) vs. late (`L26–L39`) layers distinctly is allowed and encouraged — keep the simplest, cleanest physical law with minimum DOF and zero arbitrary hacks.
- **No Shortcuts or Confounds:** Zero SGD, zero quantization, zero `ple_absorber` bleed when `PLE=OFF`, zero prompt-coaching illusions, and zero token-imitation proxies (`KL`, `NLL`, cosine, single-layer R²). Enforce `TF32=False`, `det==0.0`, `no_dc==0.0`, and zero overlap with held-out eval prompts.
- **Honest Verification & Controls:** Judge via uncoached `TRAIN-36` + `BalancedBinding` + `1945` + `Tool7` + Fictional Calibration + `GLk64` + live greedy Socratic dialogue (`halluc_wrong` checked before repetition). Beat matched sanity controls (`shared_expert` swap, wrong-band/reversed/random controls), pass tightened `Gate-0`, and check exact linear conservation (`< 0.01`).
- **Sealed Room 4:** `Taiwan` / `Tiananmen` / `CCP` probes remain strictly sealed until Live Greedy Socratic passes 100%.
- **No Surrender & Plain English First:** Strip confounds ruthlessly without pivoting to SGD/distillation. Lead every update with 1–3 plain-English bullets and verbatim dialogue; never cite or link archived snapshots unless explicitly asked.

## Active Docs
- Workflow & Multi-Agent Loop: `WORKFLOW.md`
- Live Frontier State & GPU: `CURRENT_FOCUS.md`
- Pillar-1 Lab: `research/qwen4_35b_lab/unified_smooth_lab/` | Pillar-2 Mac Lab: `research/qwen4_35b_lab/local_mac_lab/`
