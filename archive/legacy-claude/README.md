# Legacy Claude Archive (Historical Reference Only)

Nothing in this folder is an active rule, hook, or instruction.

This box holds retired Claude Code artifacts moved out of live directories on 2026-12-01 when the repository transitioned cleanly to Antigravity (`GEMINI.md` + `.agents/skills/`):

- `rulebooks/`: Former `CLAUDE.md` files (`root`, `distill`, `curves`) and the former locked `DEFINITIONS.md` (superseded by `research/clean/NEURON-TREE-THEORY.md` as the single living source of truth; enduring Cale product/brand decisions were migrated to `.agents/skills/cale-product/SKILL.md`).
- `guards/`: Former Claude Code `PreToolUse` / `PostToolUse` / `Stop` regex-police hook scripts (`def_guard.py`, `noun_guard.py`, `run_gate.py`, `paper_lint.py`, `interp_lint.py`, `label_gate.py`, etc.). Verified unused by active research code.
- `worktree-diffs/`: Lightweight text patches preserved before deleting 7 abandoned October 2026 `.claude/worktrees/*` checkouts (3.2 GB reclaimed).
