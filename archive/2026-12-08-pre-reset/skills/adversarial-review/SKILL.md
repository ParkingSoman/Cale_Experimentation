---
name: adversarial-review
description: >-
  Use this skill when running an independent, skeptical audit of a milestone
  report (e.g., MILESTONE-1-REPORT.md), major experimental claim, or final
  deliverable. Launches isolated subagent reviewers to verify raw JSONs, audit
  code-vs-label parity, test edge cases, and triage real bugs vs. out-of-scope
  critiques before formal sign-off.
---

# Adversarial Milestone Review Protocol

Use this workflow before clearing any research milestone or publishing a strong technical claim.

## 1. Launch Fresh, Unbiased Reviewers
Spin up 1–2 isolated subagents via `invoke_subagent` (`TypeName="research"` for pure code/data auditing, or `"self"` if the reviewer needs to run reproduction commands):
- Give the reviewer ONLY the standalone report (`research/clean/MILESTONE-N-REPORT.md`), the evidence ledger (`MILESTONE-N-EVIDENCE.md`), and the raw script/JSON paths cited in the report — **never** prime them with reassuring commentary or ask them to confirm the result.
- Instruct them to behave as a ruthless peer reviewer trying to **falsify** every headline claim.

## 2. Mandatory 5-Point Audit Checklist (Include in Reviewer Prompt)
1. **Raw JSON Verification:** Re-read the exact raw JSON files and keys cited in the report. Flag any discrepancy, cherry-picked cut, missing confidence interval, or mismatch between summary prose and raw numbers.
2. **Code-vs.-Label Parity:** Open the actual experiment scripts and verify that every build name patches the exact tensors, layers, BatchNorm modes, and preprocessing claimed (e.g., zero leaked gradients, zero frozen-chip violations, identical `W0` baselines across runners, no reused LR across warm/cold starts, cross-GPU precision/cache dtype parity, constant effective batch size across cuts/scopes, complete multi-module EMA swapping, 1D-vs-2D optimizer LR scaling, and `sorted(ranked[:k])` / stratified-slice correctness).
3. **Anti-Circularity & Metric Integrity:** Check whether baselines were genuinely converged (`train ≈ held`, interior LR brackets with zero grid-edge clipping, `clean_train_kl` evaluated on the same domain mix as `held_kl`, no handicapping constraints), whether `0.0` determinism was explicitly verified on every claimed stage, and whether foreign never-trained-on test suites tell the same story as the primary split.
4. **3-Check Claim Gate:** Verify every strong claim (`beats`, `matches`, `proven`, `closed`, `zero-photo`) carries its exact scope (data source, cut subset, editable weights, metric) and names what remains untested.
5. **Reproducibility Check:** Verify the report's one-line verification command runs cleanly and reproduces the cited numbers (or note exactly what couldn't run locally).

## 3. Triage & Verdict Format
Have the reviewer return findings strictly categorized into three buckets:
- **P0 — Real Bugs / Broken Claims (Blocks Sign-Off):** Factual errors, script bugs, leaked data/constraints, or mismatched apples-to-oranges baselines. Must be fixed and re-verified before closing the milestone.
- **P1 — Valid Caveats / Missing Context (Fix in Report):** Real limitations or nuances that belong explicitly in the report's caveats or next-milestone backlog, without invalidating the milestone bar.
- **P2 — Out-of-Scope Sabotage / Nitpicks (Reject Cleanly):** Critiques demanding work outside the explicitly declared milestone scope (e.g., demanding whole-network LLM results to sign off a single-layer ResNet milestone).

Present the triaged verdict to Shonu in plain English (with exact evidence tucked under "Under the Hood") so he makes the final sign-off call.
