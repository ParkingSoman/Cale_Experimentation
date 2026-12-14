# Cale Dual-Model Research Workflow

## 5-Agent Dual-Model Loop (Per Phase)
1. **Blind Visionaries (Parallel):** Spawn fresh blind Neon Visionary + Astra 6.3 Visionary (`codex_bridge.py`). Pass ONLY `GEMINI.md`, `WORKFLOW.md`, `CURRENT_FOCUS.md`, latest raw phase JSON paths, hardware budget, and the objective — zero hints, zero leading examples, zero pre-digested interpretations.
2. **1-Round Anonymized Visionary Debate:** Swap Visionary proposals anonymously (`Proposal A` vs `Proposal B`); each writes a focused 1-round critique/synthesis to scratch.
3. **Blind Critics (Parallel):** Spawn fresh blind Neon Critic + Astra 6.3 Critic to audit the candidate law(s) against the Dense-MLP Swap Test, conservation, edge cases, controls, and `--smoke` invariants.
4. **1-Round Anonymized Critic Debate:** Swap Critic memos anonymously for one convergence round separating hard blockers from minor notes.
5. **Coordinator Final Say:** Neon Coordinator locks the single unified law and frozen candidate grid, then dispatches the Dedicated Neon GPU-Speed & Quality Agent.
6. **GPU-Speed & Quality Agent:** Implements the phase script, runs mandatory local CPU `--smoke`, runs on locked Blackwell `qwen4_g4`, verifies exact conservation/controls/audits, replaces `CURRENT_FOCUS.md`, commits and pushes to Git.

## Lean-Coordinator Anti-Compaction Law
- Every subagent and bridge reply back to Main Coordinator MUST be `<= 30` concise lines (status, headline metrics, verdict, commit hash, scratch paths).
- Write all verbose proposals, debates, scripts, logs, and raw outputs to files in the active scratch directory — NEVER paste giant JSONs, full scripts, or raw logs into Main context.
- Replace `CURRENT_FOCUS.md` in place every phase (never append history); run `scripts/check_context_budget.py` on every config edit.

## Verified Tooling & Operational Guardrails
- **Astra 6.3 Bridge:** `research/qwen4_35b_lab/unified_smooth_lab/codex_bridge.py` wraps `/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex` (`codex-cli 0.177.4`) using `gpt-6.3-astra`, `-c 'model_reasoning_effort="xhigh"'`, `-s read-only`, and session `resume` continuity.
- **GPU Lock & Keepalive:** Keep ONE active Colab Blackwell session (`qwen4_g4`) guarded continuously by a single `colab_keepalive.py --session qwen4_g4 --interval 240` daemon; release only on completion or `>= 1h` idle cooldown.
- **Smoke-Before-GPU & Git Push:** Mandatory local CPU `--smoke` before every Blackwell GPU run; commit and push verified code + results at the end of every phase.
- **30,000-Foot Zoom-Out:** Mandatory architectural step-back every 5 phases (`Phases 85, 90, 95, ...`) to question assumptions and seek 1,000x leaps.
- **Pillar-2 Trigger:** Immediately upon Pillar-1 breakthrough (`PLE=OFF` Core + Zero Trivia + Live Socratic pass), run a full null-space and spectral rank audit before `< 3B / < 500M` extraction.
