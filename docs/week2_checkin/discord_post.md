# SideQuest Sundays · Week 2 `#i-shipped` Post

> Copy everything below the line into `#i-shipped` (verified 1,878 chars, safely below Discord's 2,000-character limit), and attach `docs/week2_checkin/week2_reasoning_core_chart.png`.

---

**Cale · Week 2 Check-In**

Skipping the animated visual explainer just for this week for a text update plus one chart (visual explainers return in future weeks!).

Last Sunday we had a theory on one small vision layer. This week we jumped into real language models, carved a standalone Reasoning Core out of Qwen3.5-2B with zero text and zero retraining, and began scaling to 2.8T Kimi K3.1 Pro.

- **Qwen3.5-2B Reasoning Core (kept & improved thinking, cut trivia):** Purely from frozen weights, we sliced 12 late memory heads (1.15% of its thinking brain, 15.8M params, 0.0 reload diff) and tested 1,050 unseen problems plus 30 unseen fact pairs (chart below). Running solely that core improved math (GSM8K 36.5% to 37.5%), science logic (ARC 42.5% to 44.0%), and counterfactual override (96.7% to 100%), while keeping open-book facts at 100% and HotpotQA/code steady (6-pt dip on SQuAD v2, still ahead of control). Unseen closed-book recall fell 86.7% to 40.0% (same-size control rose to 90.0%) and TriviaQA dropped 8x harder than control (-22.9% vs -2.9%).
- **Scaling now to 2.8T Kimi K3.1 Pro:** A 2B model is already ~99% minimum language floor, so the big shrinkage lives in trillion-parameter models. We got real 2.78T Kimi running across all 93 layers on one 16 GB university GPU ($0 cloud spend), confirmed reasoning and trivia fire opposite experts across 82,432 routed experts, and finished carving our first zero-text 93-layer checkpoint.

**Up next:** Run live benchmarks on our carved 2.8T Kimi checkpoint against untouched Kimi and a matched control, and bring visual explainers back next week.

*Prior work & credits: Cale's Gemma 3n runtime and ConvNeXt prototype predated Nov 22; Week 1 covered ResNet-18; everything above was built this week. Inspired by Nick Cammarata's "Neural Networks Are Already Clean". Built with Claude Code and Gemini/Antigravity.*
