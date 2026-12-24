# Qwen3.5-2B Reasoning Geometry Archive (`qwen35_geometry`)

This folder captures the breakthrough phase where we first asked: **can you extract a standalone Reasoning Core from a real LLM purely from its weights, with zero training?**

## What Happened Here

Using `Qwen3.5-2B` (`24` layers, `147,456` neurons), we proved several core ideas that directly inspired our current `Qwen4-35B` work:
- **Whole-network neuron-gating trees:** Mapped all 24 layers with exact conservation and separated general reasoning structure from fact leaves.
- **Pure-weight geometry & calculus:** Measured mesh geometry, shape atlases, and unified landscapes directly from weights without probing shortcuts.
- **First Reasoning Core extraction:** Certified an early pure-weight Reasoning Core and built the MoE scaling playbook that launched our Qwen4 `3B` and `6B` labs.

**Status:** Read-only archive. Active Qwen4 work lives in [`labs/`](../../labs/README.md).
