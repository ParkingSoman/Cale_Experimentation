# Cale Standing Principles

- **North Star (Caveman Genius):** Calculate a standalone `< 3B` (target `< 500M`) Reasoning Core Model from `Qwen/Qwen4-35B-A3B` (`0` of `20.5B` PLE, `0` SGD, `0` quantization, `0` text/oracle/self-text discovery) running natively on Apple M5 with `>= 100%` irreducible reasoning + epistemic calibration (`0/13` `halluc_wrong`, `7/7` `Tool7`, `2/2` Fictional Calibration, fluent `EOS_p >= 0.95`) and `0%` memorized encyclopedia trivia (English, Multilingual, Years).
- **Pillar 1 Before Pillar 2:** Never compress a trivia-contaminated network. First purify `Qwen4-35B-A3B` in pure unquantized BF16 (`PLE=OFF`, all 40 layers alive); only after Pillar-1 victory, audit revealed dead space for `< 3B / < 500M` Pillar-2 extraction.
- **Hard Dense-MLP Swap Test (Iron Law):** Every geometric law must remain 100% mathematically identical if MoE layers are swapped for dense MLPs. Operate strictly on (1) `OpaqueNLBlock` residual dynamics `h(t, l)`, `Δh_NL(h)` and/or (2) `Unified Attention` (`FullAttn` Q/K/V transport & `DeltaNet` state memory `S_t`, `α, β, k, v`).
- **Strictly Banned:** Expert IDs, router logits/weights, top-k sets, SwiGLU doors/poles, SharedExpert-vs-MoE splits, 4-lane indices, layer bands/cutoffs, binary head lists, flat static Euclidean SVD, Jacobians, and token-imitation proxies (KL, NLL, cosine, single-layer R²).
- **One Tight Unified Law:** Minimum DOF; freeze all candidates before loading any oracle (`inspect.signature` asserted, `TF32=False`, `det==0.0`, `no_dc==0.0`).
- **Honest Verification & Controls:** Judge via live greedy Socratic dialogue + `Tool7` + Fictional Calibration + `halluc_wrong` audited before repetition checks. Every winning law must pass dual-metric target-locked controls (`REV`, `NULL3`, `ISO`, `ISOROT`), 5% chord `JITTER05`, tightened per-step `Gate-0`, and exact linear DLA conservation (`< 0.01`).
- **Sealed Room 4:** `Taiwan` / `Tiananmen` / `CCP` probes remain strictly sealed until Live Greedy Socratic passes 100%.
- **No Surrender & Plain English First:** Kill weak formulas immediately without pivoting to SGD/distillation. Lead every update with 1–3 plain-English bullets and verbatim dialogue; never cite or link archived snapshots.

## Active Docs
- Workflow & Multi-Agent Loop: `WORKFLOW.md`
- Live Frontier State & GPU: `CURRENT_FOCUS.md`
- Pillar-1 Lab: `research/qwen4_35b_lab/unified_smooth_lab/` | Pillar-2 Mac Lab: `research/qwen4_35b_lab/local_mac_lab/`
