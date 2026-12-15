# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** **Phase 0 COMPLETE (Protocol, Grader, Conservation & Overlap Hardening Verified 100% on Local CPU)** -> Executing **Phase 0B (Warm-GPU Native Parent Policy & Zero-DC Causal Donor Audit)** before **Phase 1 (`PAFC` Full-40L Purification)**.
- **Locked GPU:** `qwen4_g4` (NVIDIA RTX PRO 6000 Blackwell, `97.89 GiB` VRAM, 100% idle, guarded by `colab_keepalive.py --interval 240`; 23 non-PLE shards cached on `/content/cache/qwen4_35b_a3b/`).

## Phase 0 Verified Hardening (All CPU `--smoke` Checks 100% PASS)
- **Native Segmented Qwen4 Protocol (`qwen4_protocol_and_graders.py`):** Unified `Qwen4ChatEncoder.render_tokens == apply_chat_template(tokenize=True)` (`"Reasoning effort is set to off."` + tight `<think></think>` on ALL turns, `allow_special=False` anti-injection), exact stop set `{248046, 248044}`, `<|im_start|>=248045`, `ENGINE_VERSION=bf16_fast_engine_v2_native_q4`, `GRADER_VERSION=p87_claimfirst_native`, and versioned cache rebuilds (`p51_t36_batch_v2_native_cpu.pt`, `p19_enc_suite_v2_native.pt`, `bb_v2_native_q4_2x2_triple1945`). Fixed `mac_core_runtime.py` `chat_template=None` fallback and `{248046, 248044}` stop IDs.
- **Strict Conservation & Gate-0 Closure (`bf16_fast_engine.py`):** Removed silent `DN_PastSurvive` residual absorption (`o_ps += d_cao`, `a_ps += d_ao`); added unrounded logit-margin conservation assertion (`< 1e-4` FP32 / `< 0.01` BF16). Verified CPU counterexample (omitted DeltaNet attribution FAILS loudly; exact attribution PASSES `0.00e+00`). Closed Gate-0 missing-bound loophole (fail-closed) and persisted `gen_ids`, `stop_reasons`, and `stop_token_ids` on every decode.
- **Claim-First Graders & Zero-Overlap Custodian Suite (`eval_rcm_generalization_gauntlet_bf16.py`, `phase16`, `phase35`):** Closed all verbatim regressions (`G.json:740,768,910,1045,1123,1186`, `W.json:1726`, trailing post-tool-call guesses, `"3"` in `"BFS_1973"`, `phase16:150` cross-paragraph quote bug, `phase16:181` `Seating_Twist`, live Turn-1 history on `Seating_Twist`, token-ID `rep4` catching CJK loops, split real vs fictional counters). Built brand-new held-out-domain Custodian Unseen Suite (`overlap_count=0` across all 411 prior `.py` files, Room 4 strictly sealed).

## Pillar-1 Lock Gate (Zero Live Compression Until 100% PASS)
- **Prior Baseline Note:** Commit `9674f80`'s `W5` (`Core=0.753, EOS=0.795, GLk=5/13 leak, 6/13 wrong, 0/13 abstain, Tool7=2/7, Fict2=0/2, v17=1/5`) and `13.02B` prototype are NOT locked oracles; all baselines will now be cleanly re-established under native Qwen4 protocol in Phase 0B.
- **Next Immediate Step (Phase 0B):** Implement & run `diag_parent_policy_and_donor_bf16.py` (`--smoke` -> `qwen4_g4`): (1) Format × Cap × Coaching rebaseline (`Raw_PLE_OFF`, `C1_L01_03_Sh0`, `W5`) + native nonce abstention/tool verification + live `A_log`/`dt_bias` low-16-bit check; (2) Zero-DC reciprocal causal donor transplant $T(v) = v + (n-r)\frac{r^\top v}{\|r\|^2}$ across early (`L00–09`), mid (`L10–23`), and late (`L24–39`) bands.

## Active Artifacts
- Phase 0 Protocol & Graders: `research/qwen4_35b_lab/unified_smooth_lab/qwen4_protocol_and_graders.py`
- Hardened Engine & Gauntlet: `bf16_fast_engine.py`, `eval_rcm_generalization_gauntlet_bf16.py`, `balanced_binding_eval.py`, `phase16_copysplit_audit_and_fixedpoint.py`, `phase35_perlayer_mf_partratio_and_ar_rescue.py`
