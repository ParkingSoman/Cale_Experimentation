# Prototype: Qwen4-35B-A3B → `2.96B` Reasoning Core (Pure BF16, Zero PLE)

> **Story Role (Act 1 — First Reasoning Core Prototype):** Our earlier pure-BF16 `<3B` Reasoning Core (`U17D_1_Raw32K`, `2.961B` parameters, `36` layers, **zero quantization**, **zero SGD**, and **zero `20.5B` PLE table**). Runs cold on Apple Silicon at `26.2 tok/s` (`6.04 GB` RAM) with `0/13` trivia leaks.

## Weights on Hugging Face (Single-File Pure BF16 Checkpoint)

- **Download:** [`parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16)
- **Footprint:** `5.65 GB` on disk (`u17d_1_36l_raw32k_milestone1_sub3b_bf16.safetensors`), `6.04 GB` peak RSS on Apple M5 Metal, `26.2 tok/s` cold single-stream (`59.0 tok/s` 3-agent swarm).

```bash
hf download parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16 --local-dir qwen4-3b-core
```

## Audited Benchmarks (`0` SGD, `0` Quantization, `PLE=OFF`)

| Metric | `U17D_1_Raw32K` (`2.961B`, `36L`) | Notes |
|---|---:|---|
| Exact cold determinism (`det_err` / `no_dc`) | **`0.0` / `0.0`** | Verified fresh-process cold reload on Apple M5 Metal |
| Cold M5 speed & memory | **`26.2 tok/s`** (`59.0` B=3), **`6.04 GB` RSS** | Zero 35B parent or PLE files loaded |
| Memorized trivia leaks (`GLk` / `13` probes) | **`0/13` leaks** | Clean epistemic stripping |
| Probability / Open-Book / Irreducible (`OB` / `Irred` / `EOS`) | `0.927` / `0.789` / `1.000` | `3/6` Socratic, `OOD6 PASS` |
| Known limits | `0/69` on strict `trace_study` coding/logic battery | Earlier architecture (different tokenizer mapping & `PLE=OFF`); replaced by the `5.90B` MLX core for multi-turn coding/tool use |

## Exact Reproduction

See [`reproduce.sh`](reproduce.sh) — runs the pure-BF16 GPU extraction (`exp_u17d_onpol_hc_sub3b_and_24l_untouched_attn_sub1p8b_bf16.py`) and cold Apple Silicon verifier (`verify_cold_standalone_rcm.py`).
