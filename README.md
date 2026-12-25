# Cale Experimentation

> **MIT-Licensed Open-Source Research Lab** — Fork it, audit every number, or carve your own specialist in ~20 seconds. See [`LICENSE`](LICENSE).

We went looking for a small, standalone **Reasoning Core** carved out of `Qwen4-35B-A3B` with **zero gradient training (zero SGD)**. Along the way we stumbled onto something weirder and more general: **a giant model is a library of separable circuits you can carve out on demand from 1–16 traces** — yielding `6B` specialist cartridges (`87.5%` routed neurons deleted) and `30–40 ms` System-1 classifiers (`99.5%–99.9%` routed neurons deleted).

## Start Here: [`prototypes/`](prototypes/README.md) (Downloadable Weights + Exact Reproduction)

Every prototype folder pairs direct Hugging Face weights with the exact scripts, recipes, and zero-overlap audits to reproduce it:

| Prototype | Size / Footprint | Hugging Face Weights | Audited Highlight |
|---|---|---|---|
| **[`prototypes/qwen4-3b-reasoning-core/`](prototypes/qwen4-3b-reasoning-core/README.md)** | `2.96B` pure BF16 (`PLE=OFF`, `5.65 GB`) | [`Qwen4-35B-A3B-3B-Reasoning-Core-BF16`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16) | Cold `26.2 tok/s` on M5 (`6.04 GB` RAM), `0/13` trivia leaks |
| **[`prototypes/qwen4-5.9b-reasoning-core/`](prototypes/qwen4-5.9b-reasoning-core/README.md)** | `5.90B` MLX (`~9.6 GiB` RAM, SSD-mmap PLE) | [`Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX) | `8–9/12` `V1–V12` (`11/12` B=12), `3/6` unseen `X1–X6`, `0/6` leaks |
| **[`prototypes/smorgasbord-6b-specialists/`](prototypes/smorgasbord-6b-specialists/README.md)** | `5.97B` MLX (`~4.8 GB`/cartridge + shared backbone) | [`Qwen4-35B-A3B-Programmable-Cartridges-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX) | 1-trace Math (`5/24 → 16/24` strict), `17/24` live SQL/Regex, `15/16` Socratic, `Math + Python` (`0+1 → 5/12` SciCode) |
| **[`prototypes/micro-jev-99.5pct/`](prototypes/micro-jev-99.5pct/README.md)** | `0.5%` / `0.1%` routed (`140–400 MB`/cartridge + `1.94B` backbone) | [`Qwen4-35B-A3B-Programmable-Cartridges-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX) | `93.3%` ShellGuard (`0.993` AUROC, `37 ms`), `90.0%` 5-way Router, `78.3%` Legal vs `50%/20%` bare backbone |

**Want to carve your own capability?** Follow **[`prototypes/CARVE_YOUR_OWN.md`](prototypes/CARVE_YOUR_OWN.md)** (written for both humans and coding agents).

## Repo Map

- [`prototypes/`](prototypes/README.md) — **Downloadable models & exact reproduction recipes** (start here!).
- [`labs/`](labs/README.md) — **Active research engines** (`hyperlab/`, `smorgasbord/`, `trace_study/`, pure-BF16 `unified_smooth_lab/`).
- [`demos/`](demos/README.md) — Visual explainers, Week 1–4 check-ins, story charts, and curated transcripts.
- [`archive/`](archive/README.md) — Earlier completed research eras.

*(Old Gemma 3n local runtime? Preserved at git tag `legacy/cale-runtime`.)*

**Using a coding agent?** Start with [`AGENTS.md`](AGENTS.md) and [`prototypes/CARVE_YOUR_OWN.md`](prototypes/CARVE_YOUR_OWN.md).
