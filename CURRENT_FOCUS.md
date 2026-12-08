# Current Focus

> Hold **only** what we care about right now. Replace old ideas in place; run `/declutter` at the end of each session.

## What We Are Building Right Now
- A standalone `< 3B` zero-expert **Reasoning Core** calculated directly (`0` SGD, `0` of `256` MoE experts, `0` of `20.5B` phrase table) that runs natively on this Apple M5 Mac and **ties or beats the full `56B` model** on real multi-step reasoning with **`0%` memorized trivia**.
- All iteration and testing stays **100% local on this computer**, judging every candidate strictly by reading its actual multi-token answers.

## Working Baseline: Core 0 (`core0_linear`, `2.98B`)
- **What it is:** Frozen `2.80B` non-MoE backbone + one closed-form linear operator per rung (`0.168B`) + tiny `0.005B` 3-gram Layer-1 absorber (`0` SGD, `0` experts, `0` phrase table).
- **Verified Local Result (Apple M5 `mps` `bf16`, `DetErr=0.0`, `13.25 tok/s`, `45.4s`):**
  - **Reasoning:** `0/4 PASS` — writes fluent English sentences, but purely linear maps still echo/loop instead of solving deduction, counterfactual comparison, Python tracing, or JSON tool planning.
  - **Trivia Trap:** `1/1 PASS` — `0%` recall of `Ulaanbaatar` and `W` (encyclopedia bloat is gone).

## Active 1000× Idea Under Test
- **Next Move:** Design our first radical **1000× leap beyond `Core 0`** on Apple M5—directly attacking why purely linear per-rung maps fail to carry multi-step logic across 40 rungs.

## Local Mac Test Bench
- **Run ONE Core on 5 disjoint prompts:**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/mac_core_microscope.py --core core0_linear --ple_mode 3gram
  ```
- **Test any custom question live on Apple M5:**
  ```bash
  research/clean/curves/.venv/bin/python research/qwen4_35b_lab/local_mac_lab/mac_core_microscope.py --core core0_linear --prompt "Your question here"
  ```
