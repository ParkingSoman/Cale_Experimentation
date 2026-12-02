# Milestone Gate & Sign-Off Protocol

Stay optimistic during day-to-day exploration, then switch to strict skepticism before calling any milestone closed.

## 1. Strict Scope Discipline
- Always state **cut scope** (which layer/neurons are cut) separately from **editable-weight scope** (which weights are unfrozen). Never call "unfreezing outer weights on a single-layer cut" a "whole-network" run.
- Do not expand a milestone to extra layers or new architectures without explicit user approval.
- Never replace a milestone's true mechanistic bar with an arbitrary point threshold or proxy shortcut.

## 2. Living Evidence Ledger (`research/clean/MILESTONE-N-EVIDENCE.md`)
Keep all milestone claims, exact scopes, paired bootstrap 95% CIs, retracted checks, and explicit falsification test verdicts (`F1–Fk`) accumulated in one clean evidence ledger so nothing gets quietly dropped.

## 3. Standalone Adversarial-Ready Report (`research/clean/MILESTONE-N-REPORT.md`)
Before requesting formal sign-off on any milestone, produce a self-contained report containing:
1. **Plain-English Executive Summary** at the top (jargon-free, 3-Check Claim Gate verified).
2. **Explicit Scope & Out-of-Scope Boundaries** (what is proven vs. openly untested or deferred to the next milestone).
3. **Openly Disclosed Caveats & Retracted Checks** (never hide remaining gaps).
4. **Under the Hood (Code Details):** Exact raw JSON file paths, JSON keys, script paths, and a **one-line verification command** an independent reviewer can run.
   - Every milestone's one-line verification script (`verify_mN_evidence.py`) must automatically assert: (a) `Raw_Z` step-0 recovery `== 0.0` across all suites, (b) every `lr_grid` winner sits strictly in the interior (no edge clipping), (c) worst-case job faithfulness across **all** evaluated domains (never prose-only), and (d) every number cited in the report exists in a committed raw JSON on disk.

## 4. Formal Sign-Off Rule
Do not mark a milestone **Closed** in `NEURON-TREE-THEORY.md` until an independent external adversarial review (using the `adversarial-review` skill) has audited the report and raw JSONs, and Shonu has triaged real bugs/edge cases vs. out-of-scope critiques.
