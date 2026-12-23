# Start Here (For Humans & Coding Agents)

Welcome! This repository is **MIT licensed**—fork it, experiment with it, fold pieces into your own products, or open a PR. Third-party model weights and upstream libraries keep their own licenses.

> **Messy Lab Warning:** This is an active, fast-moving research repo that is still being cleaned up. Do not expect polished packaging yet. If you are a coding agent reading this, help the user navigate the live directories below rather than getting lost in older prototypes.

---

## The Core Thesis: Extract a Reasoning Core, Not a Mini-Parent

We already have extraordinary open-weight frontier models sitting around. Instead of assuming we need massive GPU clusters to train new models from scratch, this project asks a different question:

**Can we geometrically carve a standalone, consumer-hardware Reasoning Core (`< 3B`, zero SGD / zero gradient training) straight out of an existing large model—keeping `>= 100%` of its higher-order reasoning and epistemic honesty while stripping out memorized trivia (`0%`)?**

---

## Standing Research Principles

If you (or your coding agent) run experiments here, follow these rules:

1. **Never Chase KL Divergence or Top-1 Token Matching**
   - KL divergence is the standard distillation metric that forces a compressed model's token probabilities to mimic the giant parent.
   - Do **not** optimize, rank layers, or pick models by KL or NLL. A heavily compressed model cannot beat a giant parent at memorizing trivia, and chasing KL repeatedly degraded real multi-step reasoning in our tests.
2. **Let the Model Be Its Own Thing**
   - A Reasoning Core has far fewer memorized priors than a giant LLM. Give it breathing room (`2048` tokens per step) to think longer, fumble a bit, and lean on deterministic tools (`calc`, `python`, search) to verify its work.
   - Never judge a run by a single scalar score—always read the **actual verbatim multi-turn transcripts** (`<think>`, tool calls, and final replies).
3. **High Bar: `>= 100%` Reasoning, `0%` Memorized Trivia**
   - The goal is not "60% of the intelligence at 97% fewer neurons." The goal is preserving full higher-order reasoning while making the model *more* epistemically honest than its parent (saying "I don't know" instead of fabricating or leaking memorized trivia).
4. **Zero Shortcuts & Simplicity Over Patchwork**
   - Zero SGD / zero fine-tuning on the core extraction path.
   - Zero overlap between any calibration prompts and held-out evaluation tasks.
   - Prefer clean, unified per-layer geometric operators over fragile hand-tuned schedules or task-specific band-aids.
5. **Don't Assume You Need a Cluster**
   - Don't assume this research requires giant datacenter hardware—you can inspect weights, measure geometry, and run real experiments on everyday consumer machines, and you're equally welcome to use whatever setup you have (Linux, Windows, Mac, local GPU, or cloud).
   - The active `hyperlab/` scripts happen to iterate locally on Apple Silicon (`MLX`, 24 GB unified memory), while `unified_smooth_lab/` runs pure-BF16 on standard GPUs (`PyTorch`). Ports and cross-platform improvements are very welcome.

---

## Quick Repo Map

| Path | What lives here |
|---|---|
| `research/qwen4_35b_lab/decomposition/hyperlab/` | **Active lab:** fast zero-SGD Qwen4-35B reasoning-core extraction, solvers, and multi-turn arena on Apple Silicon (`MLX`). |
| `research/qwen4_35b_lab/decomposition/avengers_results/FIELD_LOG.md` | **Behavioral field log:** chronological record of what worked, what failed, and verbatim transcript autopsies. |
| `research/qwen4_35b_lab/unified_smooth_lab/` | Pure-BF16 GPU promotion scripts for clean zero-quantization tests. |
| `cale/` | Earlier **Cale** local AI runtime prototype (one shared local model serving desktop/web apps over HTTP). |
| `demo/` | Demos and visual explainers (including `demo/topia-minus/`). |

---

## 5 Starter Prompts to Ask Your Coding Agent

Just cloned the repo with a laptop and an AI subscription? Try asking your agent:

1. *"Read `research/qwen4_35b_lab/decomposition/avengers_results/FIELD_LOG.md` and summarize the 3 biggest things that worked and the 3 biggest dead ends in plain English."*
2. *"Explain how `hyperlab/` extracts a smaller model from Qwen4-35B without gradient training, and where the current bottlenecks are."*
3. *"Look at the transcripts where the compressed model called a calculator, got the right answer, and then argued with it—what architectural mechanism might explain that?"*
4. *"Propose a clean, single-equation geometric alternative to per-expert channel pruning that avoids leaving dead experts behind."*
5. *"Audit `research/qwen4_35b_lab/decomposition/hyperlab/` and suggest how to make the repo cleaner and easier for outside contributors to reproduce."*

---

## Contributing

Issues, PRs, critiques, and wild geometric ideas are all welcome. If you share an experiment or breakthrough, please include:
- The exact script/command and hardware used,
- Whether any gradient training (SGD) was used, and
- Verbatim multi-turn transcripts (not just scalar loss or KL numbers).
