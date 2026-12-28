# llama.cpp / CUDA Runtime for 6B Cartridges

Run the published `6B` specialist cartridges on a consumer NVIDIA GPU, with stock CUDA kernels and no re-quantization of the experts.

A carved model has experts of very different widths: about half keep only 2 of 512 channels, a few keep all 512. llama.cpp expects one width per layer. This lab stores the experts in five width groups (`32/96/192/320/512`) and adds a small llama.cpp patch that runs each group and skips the experts of the others.

## Speed against the dense 35B

RTX 2070 Super (8 GB, PCIe 3.0 x16), i7-10875H, 62 GB RAM, CUDA 12.5. Cartridge: `6b_regex_sql`. Dense model: Unsloth `UD-Q4_K_XL`. Decode tok/s by tokens already in context, q8_0 context, one request at a time.

**64k window, llama.cpp `b13171`:**

| Model | Peak VRAM | at 0.5k | at 50k | Prompt |
|---|---:|---:|---:|---:|
| Cartridge, experts of 6 layers on CPU | `7.3 GB` | `54.7` | `50.3` | `891–1,187` |
| Dense 35B, experts on CPU + 2,800 MiB GPU expert cache | `7.3 GB` | `25.3` | `28.8` | `253–826` |

**128k window, llama.cpp with the context in system RAM** ([#35384](https://github.com/ggml-org/llama.cpp/pull/35384) and [#35869](https://github.com/ggml-org/llama.cpp/pull/35869), both still drafts):

| Model | Peak VRAM | at 0.5k | at 8k | at 50k | at 120k |
|---|---:|---:|---:|---:|---:|
| Cartridge, experts of 2 layers on CPU | `7.6 GB` | `47.4` | `55.0` | `51.7` | `48.2` |
| Dense 35B, 3,150 MiB expert cache | `7.3 GB` | `25.5` | `30.5` | `31.3` | – |
| Dense 35B, 3,000 MiB expert cache | `7.2 GB` | `24.5` | – | – | `29.0` |

**Other cartridge setups, `b13171`:**

| Setup | Window | Peak VRAM | Decode |
|---|---|---:|---:|
| All on GPU | 32k | `7.3 GB` | `57–60` |
| All experts on CPU | 32k | `3.6 GB` | `35–36` |

- One run per row, on a machine that was also doing other work.
- The prompts are short texts repeated to length. That can favor the expert cache (dense rows) and the GPU cache of context rows (128k rows).
- The dense model does not fit in 8 GB, so this compares each model in the best setup we found for this card. On a GPU that holds the whole 35B the gap will differ.
- Loading a cartridge takes about `2 s` once its files are in RAM (`b13171`).

These are speed and memory numbers only. See [`AGENTS.md`](AGENTS.md) for setup and commands.
