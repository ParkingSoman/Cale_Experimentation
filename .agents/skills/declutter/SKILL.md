---
name: declutter
description: >-
  End-of-session self-audit and workspace declutter. Triggered by /declutter or
  when the user asks to declutter, simplify, archive old ideas, remove
  contradictions, or sharpen active context so the agent holds only what matters
  right now.
---

# End-of-Session Declutter (`/declutter`)

Run this lightweight audit at the end of a session so the workspace stays simple, non-contradictory, and laser-focused on **only** the current goal—without adding heavy harnesses or rule bloat.

## 1. Inspect Everything the Agent Reads
Read the full active surface in one quick pass:
- `GEMINI.md`
- `CURRENT_FOCUS.md`
- `.agents/` (list all active skills, rules, or hooks—flag any skill or hook that no longer serves current work)
- Active lab scripts touched this session + `git status -sb`

## 2. Audit for Contradictions, Drift & Bloat
Check every active file with fresh, skeptical eyes and fix any issue directly:
- **Contradictions:** Does any line pull against another line or against what the user wants right now (e.g., proxy metrics, old workflows, cloud detours, deprecated baselines)? Cut it.
- **Replace, Never Append:** Did this session supersede or falsify an idea in `CURRENT_FOCUS.md`? First copy the previous `CURRENT_FOCUS.md` to `archive/snapshots/YYYY-MM-DD_<slug>.md`, then **overwrite** `CURRENT_FOCUS.md` cleanly so only the live idea, active baseline, and exact next move remain.
- **Keep It Short & Salient:** Trim wordy caveats, historical timelines, and stale metrics. Target `~25–35` lines for `GEMINI.md` and `~25–45` lines for `CURRENT_FOCUS.md`.
- **Zero Extra Harnesses:** Never add heavy hooks, regex blockers, or extra notes/ledger markdown files. Simplicity beats guardrails.

## 3. Archive Properly & Unlink Everything
- Move any retired docs, stale skills, superseded draft scripts, or old run dumps into `archive/YYYY-MM-DD_<slug>/` (never delete from git; keep cold storage tidy).
- Check that **zero** active files (`GEMINI.md`, `CURRENT_FOCUS.md`, `.agents/`) link to, mention, or point back into `archive/` or any archived filename.

## 4. Clean Up Active Test/Lab Output
- Make sure our local test script prints real, honest reasoning outputs and commands that match what we care about right now—strip out any leftover debug/proxy prints from the session.

## 5. Report Clearly & Commit
- Give the user a short plain-English summary (3–5 bullets): what was **kept** (active focus), what was **replaced**, what was **archived & unlinked**, and any subtle contradiction caught.
- Commit exact clean paths and push to `origin`.
