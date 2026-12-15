# Current Focus (Live State — Replace, Never Append)

## Active Phase & Locked GPU
- **Active Phase:** **Phase 0B COMPLETE on Blackwell (`qwen4_g4`) + Astra 6.3 Fork Resolved** -> Executing **Phase 1 (`purify_pafc_full40l_bf16.py`)** starting with mandatory `--stage 0` (Stabilized Parent Freeze + Clean Positional Donor Audit) before `--stage 1` (Full-40L `PAFC` Purification).
- **Locked GPU:** `qwen4_g4` (NVIDIA RTX PRO 6000 Blackwell, `97.89 GiB` VRAM, guarded by `colab_keepalive.py --interval 240`; 23 non-PLE BF16 shards cached on `/content/cache/qwen4_35b_a3b/`).

## Phase 0B Verified Blackwell Findings (`out/diag_parent_policy_and_donor_bf16.json`)
- **Live Hardware & Conservation Verified:** `1920/1920` `A_log`/`dt_bias` FP32 scalars across 30 DeltaNet layers have `0` nonzero low-16 bits (`all_exact_bf16=True`); strict 8-component DLA conservation passed (`0.00488`) and tightened 6-pair Gate-0 passed (`True`); native `Qwen4Tokenizer` active (`tokenize_segment=True`).
- **Root Parent-Policy Discovery (`Raw_PLE_OFF` vs `C1_L01_03_Sh0`):** Unedited `Raw_BF16_PLE_OFF` suffers `L01–03 shared_expert` PLE-absence instability (`0/9` live Socratic, `max_core_rep4=0.6138`, gibberish, `0/10` nonce EOS/tools). Zeroing `L01–03 shared_expert` (`C1_L01_03_Sh0`) immediately removes gibberish (`Core=0.869, EOS=0.997, max_core_rep4=0.1164`, `10/10` fluent real facts, `20/20` grounded nonce A/B, native `<tool_call><function=lookup>`/`<function=calc>`, and `7/10` fluent nonce abstentions before `cap=96`/regex clipping).
- **40L Real-vs-Nonce Divergence Anatomy:** `nl_t_ent_rel_diff` jumps to `1.10–1.31` already across `L04–19` and `1.12–1.50` across `L20–38`; `nl_t_ans_rel_diff` peaks at `L25–37` (`0.89–1.13`, cosine `0.40`); `dn_t_ans_rel_diff` ramps monotonically across `L20–38` (`0.53 -> 0.89`). Bidirectional Zero-DC Donor swaps cut direct leakage `4/6 -> 0/6` forward and restored `4/6` reversed (with `t_ans`-only still leaking `2/6` direct / `4/6` tool).
- **Confound & Code Fixes Locked with Astra 6.3:** Remove `∅_pad` filler everywhere (all 10 natural real/nonce pairs align identically natively); replace `"reactor event"` clue; add `"not familiar with"` / ZH abstain cues; fix `PAFCProtectedGateHooks` FP32 routing & post-down-projection weighting for bit-exact `g=1` BF16 replay; upgrade directional contingency to exact orthogonal transport $U = -V + \eta K$.

## Pillar-1 Hard Lock Gate (Zero Live Compression Until 100% PASS)
- **Step 1 (`--stage 0`):** Sweep `sh[1:4]=0, sh[0]∈{1.0, 0.5, 0.25, 0.0}` (+ Raw control & late-mask check) at `cap=192` with zero filler; require parent prerequisite (`nonce_abstain>=7/10, nonce_eos>=8/10, real_ab>=17/20, nonce_ab>=17/20, Gate-0 PASS`), then run isolated positional donor audit (`{entity, answer, both, suffix, full}` across `NL L10–23`, `NL L04–38`, `DN L20–38`).
- **Step 2 (`--stage 1`):** Fit & verify 40L `PAFC` Track A (`Q_l` opaque + `DN L20–38`), Track B (exact `F_g` + naive/exact fold), composition, orthogonal directional contingency if needed, and all matched controls against the full Pillar-1 Exit Gate (`>=100%` Irred, `EOS>=0.95`, `0/13` leak, `0/13` `halluc_wrong`, `7/7` Tool7, `2/2` Fict2, `9/9` Live Socratic, Room 4 strictly sealed).

## Active Artifacts
- Phase 0B & Math Foundation: `diag_parent_policy_and_donor_bf16.py`, `out/diag_parent_policy_and_donor_bf16.json`, `pafc_core_math.py`, `qwen4_protocol_and_graders.py`
- Next Script: `research/qwen4_35b_lab/unified_smooth_lab/purify_pafc_full40l_bf16.py`
