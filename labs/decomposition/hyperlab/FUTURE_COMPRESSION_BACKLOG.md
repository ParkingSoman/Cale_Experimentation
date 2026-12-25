# Future Compression Backlog (Revisit After Recovery Muscles Generalize)

## Deferred Structural Cleanup
- Current working 6B anchor keeps an artificial skeleton: **flat 25% channels per layer (`32,768` ch/L) + `floor=4` minimum neurons per expert**.
- First-pass combined test `B3_Global_P2` (`global_p2` across all 40 layers + `floor=0`, killing `48.7%` of experts) degraded `HO_rel` (`0.5472 -> 0.5748`) and `Micro18` (`14/18 -> 10/18`, `Read 6/6 -> 3/6`).
- **Action once 35B recovery-DAgger muscles generalize cleanly on `flat 25% + floor=4`:**
  1. Isolate `flat + floor=0` vs `global_p2 + floor=4` (one variable at a time) using the combined `H_vault + alpha * H_rec` objective.
  2. Test removing the `floor=4` / flat-25% skeleton cleanly to push compression from `~5.9B` down toward `< 3B` (and ultimately `< 500M`) without losing error-recovery or multi-step tool use.
