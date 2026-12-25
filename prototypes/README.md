# Prototypes — Downloadable Weights & Exact Reproduction

> **One `Qwen4-35B-A3B` parent, zero gradient training (zero SGD), strictly audited.**
> Every folder below pairs direct Hugging Face weights with the exact scripts, recipes, and zero-overlap audits needed to fact-check and reproduce our results.

## Prototype Index

| Folder | Story Act | Size / Footprint | Hugging Face Weights | Audited Highlight |
|---|---|---|---|---|
| **[`qwen4-3b-reasoning-core/`](qwen4-3b-reasoning-core/README.md)** | Act 1 *(First Core)* | `2.96B` pure BF16 (`36L`, `PLE=OFF`, `5.65 GB`) | [`Qwen4-35B-A3B-3B-Reasoning-Core-BF16`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16) | Cold `26.2 tok/s` on M5 (`6.04 GB` RAM), `0/13` trivia leaks, `det=0.0` |
| **[`qwen4-5.9b-reasoning-core/`](qwen4-5.9b-reasoning-core/README.md)** | Act 1 *(Current Core)* | `5.90B` MLX (`87.5%` routed cut, `~9.6 GiB` RAM) | [`Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX) | `8–9/12` `V1–V12` (`11/12` B=12), `3/6` unseen `X1–X6`, `0/6` trivia leaks |
| **[`smorgasbord-6b-specialists/`](smorgasbord-6b-specialists/README.md)** | Acts 2 & 4 *(Cartridges)* | `5.97B` MLX (`~4.8 GB` per cartridge + shared backbone) | [`Qwen4-35B-A3B-Programmable-Cartridges-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX) | 1-trace Math (`5/24 → 16/24` strict), `17/24` live SQL/Regex, `15/16` Socratic, `Math + Python` (`0+1 → 5/12` SciCode!) |
| **[`micro-jev-99.5pct/`](micro-jev-99.5pct/README.md)** | Act 3 *(System-1)* | `0.5%` / `0.1%` routed (`161M` / `32M` + `1.94B` backbone; `140–400 MB`/cartridge) | [`Qwen4-35B-A3B-Programmable-Cartridges-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX) | `93.3%` ShellGuard (`0.993` AUROC, `37 ms`), `90.0%` 5-way Router, `78.3%` Legal vs `50%/20%` bare backbone |

## Carve Your Own Capability (~1–4 Minutes on a 24 GB+ Mac)

Want to drop in 1–16 traces and carve your own specialist or Micro-Jev cartridge (or have your coding agent do it for you)?
- **1-Command Precomputed 32K Carving Starter Kit (`~3.3 GB`, skips the 30-min vault build!):** [`parkingsoman/Qwen4-35B-A3B-Carving-Kit-32K`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Carving-Kit-32K)
- **Human & Coding-Agent Playbook (`carve.py`):** **[`CARVE_YOUR_OWN.md`](CARVE_YOUR_OWN.md)**

## Fast Pure-CPU Audit (No GPU or Weights Required)

```bash
bash prototypes/smorgasbord-6b-specialists/reproduce.sh --cpu-only
bash prototypes/qwen4-5.9b-reasoning-core/reproduce.sh --cpu-only
```
