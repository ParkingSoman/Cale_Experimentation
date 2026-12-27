# llama.cpp / CUDA Runtime for 6B Cartridges

Run the published `6B` specialist cartridges on a consumer NVIDIA GPU, with stock CUDA kernels and no re-quantization of the experts.

A carved model has experts of very different widths: about half keep only 2 of 512 channels, a few keep all 512. llama.cpp expects one width per layer. This lab stores the experts in five width groups (`32/96/192/320/512`) and adds a small llama.cpp patch that runs each group and skips the experts of the others.

**Measured on an RTX 2070 Super (8 GB), `6b_regex_sql`:**

| Setup | Window | VRAM | Decode |
|---|---|---:|---:|
| All on GPU | 32k | `7.3 GB` | `57–60 tok/s` |
| Experts of 6 layers on CPU | 64k | `7.3 GB` | `50–55 tok/s` |
| All experts on CPU | 32k | `3.6 GB` | `35–36 tok/s` |

Swapping cartridges takes about `2 s` once the files are in RAM. The original MLX runtime and this one pick the same next token at `715/744` positions (`96%`); the non-expert weights come from a different quantization.

**Status:** early. Quality has not been compared with the 35B yet, and `math_6b_k1` can loop inside `<think>` here as well.

See [`AGENTS.md`](AGENTS.md) for setup and commands.
