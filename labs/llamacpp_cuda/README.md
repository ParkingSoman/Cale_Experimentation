# llama.cpp / CUDA Runtime for 6B Cartridges

Run the published `6B` specialist cartridges on a consumer NVIDIA GPU, with stock CUDA kernels and no re-quantization of the experts.

A carved model has experts of very different widths: about half keep only 2 of 512 channels, a few keep all 512. llama.cpp expects one width per layer. This lab stores the experts in five width groups (`32/96/192/320/512`) and adds a small llama.cpp patch that runs each group and skips the experts of the others.

## Speed against the dense 35B

RTX 2070 Super (8 GB, PCIe 3.0 x16), i7-10875H, 62 GB RAM, CUDA 12.5. Cartridge: `6b_regex_sql`. Dense model: Unsloth `UD-Q4_K_XL`. Decode tok/s by tokens already in context:

**64k window, llama.cpp `b13171`:**

| Model | Peak VRAM | at 1k | at 8k | at 50k |
|---|---:|---:|---:|---:|
| Cartridge, experts of 6 layers on CPU | `7.3 GB` | `51.7` | `51.4` | `48.7` |
| Dense 35B, experts on CPU + 2,800 MiB GPU expert cache | `7.3 GB` | `30.7` | `30.2` | `28.9` |

**128k window, llama.cpp with the context in system RAM** ([#35384](https://github.com/ggml-org/llama.cpp/pull/35384) and [#35869](https://github.com/ggml-org/llama.cpp/pull/35869), both still drafts):

| Model | Peak VRAM | at 1k | at 8k | at 50k | at 120k |
|---|---:|---:|---:|---:|---:|
| Cartridge, experts of 2 layers on CPU | `7.6 GB` | `34.8` | `53.8` | `50.2` | `47.2` |
| Dense 35B, experts on CPU + 3,150 MiB GPU expert cache | `7.3 GB` | `24.7` | `33.0` | `31.3` | `31.5` |

**32k window, cartridge only, `b13171`:**

| Setup | Peak VRAM | at 1k | at 8k | at 24k |
|---|---:|---:|---:|---:|
| All on GPU | `7.3 GB` | `57.3` | `56.7` | `55.5` |
| All experts on CPU | `3.6 GB` | `27.9` | `27.6` | `27.6` |

Reading new context at 8k and above ran at 930–1,240 tok/s for the cartridge with at most 6 layers on the CPU, and at 680–750 tok/s for the dense model.

- **How it was measured:** [`bench_session.py`](bench_session.py) runs one growing agent-style session. It reads llama.cpp's own docs with no repeated text, then answers three SQL or regex tasks at each size, up to 300 tokens per reply. Each number is the mean of six replies over two runs. Nothing else heavy was running, and the CPU was under 5% busy before each run.
- The cartridge's replies repeat phrases more than the dense model's. At 128k that may help its GPU cache of context rows.
- The 128k setup is slower at 1k because below roughly 2,000 tokens llama.cpp reads the whole context from system RAM and does not use that cache.
- The dense model does not fit in 8 GB, so this compares each model in the best setup we found for this card. On a GPU that holds the whole 35B the gap will differ.
- Loading takes 2–3 s for the cartridge and about 25 s for the dense model, with the files already in RAM.

These are speed and memory numbers only. See [`AGENTS.md`](AGENTS.md) for setup and commands.
