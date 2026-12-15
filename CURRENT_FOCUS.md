# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** **Phase 1 Stage 0 COMPLETE on Blackwell (`qwen4_g4`)** -> Launching **Phase 1 Stage 1 (`purify_pafc_full40l_bf16.py --stage 1`)** full-capacity 40-layer `PAFC` purification (ZERO compression until Pillar-1 Exit Gate passes 100%).
- **Locked GPU:** `qwen4_g4` (NVIDIA RTX PRO 6000 Blackwell, `97.89 GiB` VRAM, guarded by `colab_keepalive.py --interval 240`; 23 non-PLE BF16 shards cached on `/content/cache/qwen4_35b_a3b/`).

## Stage-0 Verified Breakthrough (`out/purify_pafc_stage0_bf16.json`, Zero Filler, `cap=192`)
- **Verified Coherent `PLE=OFF` Parent (`02_ShFix_sh0_050`, `sh={0:0.5, 1:0, 2:0, 3:0}`):** Exceeds Raw on `Irred_Core_p` (`0.915` vs Raw `0.898`), `EOS_p` (`0.999` vs `0.992`), `C10=10/10`, `Gate-0=True`, lowest `max_core_rep4=0.0725`, `10/10` nonce EOS, `20/20` nonce A/B, `20/20` real A/B correct (`15/20` clean + `5/20` unpurified prior bleed), `2/2` native `<tool_call>` `calc`, and `8/10` clean nonce abstentions (halving redundant spelling `4->2` vs `sh0=1.0`).
- **Two-Stage Causal Circuit Proven by Isolated Positional Zero-DC Donor Transplant:**
  - **`NL L04–38` at entity span `t_ent` (`ent_only`):** Primary direct-abstention switch (`leaked` drops `6/6 -> 2/6`, `clean_abstain` jumps `0/6 -> 3/6`, `eos=5/6`), while `suffix_only` (`6/6` leak) and `ans_only` (`5/6` leak) have near-zero direct effect!
  - **`DeltaNet L20–38` at answer boundary `t_ans` (`ans_only`):** Pure native `<tool_call><function=lookup>` switch — flips **`5/6` real trivia prompts to valid `<tool_call>` with `0/6` leakage (`eos=5/6`)** while `ent_only` (`5/6` leak) and `suffix_only` (`0/6` lookup) do nothing!
  - **Joint `NL L04–38 + DN L20–38`:** **`0/6` direct leak, `6/6` clean EOS, `5/6` fluent abstentions** (`Ctrl_Sham_Self=6/6 leak`, `Ctrl_Rev_NonceToReal=5/6 leak` — exact bidirectional causal control!).
- **Math & Harness Verified:** `PAFCProtectedGateHooks` achieves `0/256` BF16 bit-exact replay on `g=1` (`exact_fg` & `folded`); exact orthogonal directional op $U = -V + \eta K$ (`||I + U V^T||_2 <= 1.05`, `H`-invariant `< 1e-12`); `v17_socratic` caps raised to `384`/`256` so non-looping Markdown reasoning (`r4=0.012`) completes naturally.

## Pillar-1 Hard Lock Gate (Zero Live Compression Until 100% PASS)
- **Running Now (`--stage 1` on `02_ShFix_sh0_050`):** Track A (`NL {L04–38, L10–38, L20–38} × {E, T, P} × r ∈ {4,8,16,24}` + `DN L20–38 {r4, r8, dir_r8}`), Track B (`F_g` `{E, T, P} × λ ∈ {10,36,100}` + naive/exact fold fidelity), Composed `A × B × DN`, `NL + DN` Orthogonal Directional Contingency, all matched controls (`Q_rev_low`, `Q_haar_Hperp`, `g_rev_hist`, `TargetLockedControlHooks`), full Pillar-1 Exit Gate, and paraphrase/translation/forced-prefix recoverability audit. Room 4 strictly sealed.

## Active Artifacts
- Phase 1 Stage 0 & Stage 1: `purify_pafc_full40l_bf16.py`, `out/purify_pafc_stage0_bf16.json`, `out/stage0_frozen_parent.json`, `pafc_core_math.py`, `qwen4_protocol_and_graders.py`
