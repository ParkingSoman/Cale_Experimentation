# Vision & Neuron-Tree Archive (`vision_and_trees`)

This is the **origin story** of the repository (October–November 2026), before we shifted focus to carving Reasoning Cores out of large MoE language models.

## What Happened Here

- **[`clean/`](clean/):** Tested whether one set of weights plus a tiny config (`2.4 MB`) can produce smaller working models on the fly with **zero retraining**—verified on `ConvNeXt-Base` (50%, 40%, 25% sizes), `ResNet-18` (closed-form cuts vs. training), and early `Qwen3.5-2B` neuron-tree Milestone-1 checks (`clean/neurons/`).
- **[`tree/`](tree/):** Early neuron-tree prototypes and wikitext/language slicing tests.

These early vision and tree proofs gave us the intuition that neural networks contain reusable geometric structure you can carve directly instead of retraining.

**Status:** Read-only archive. Active LLM Reasoning Core research lives in [`labs/`](../../labs/README.md).
