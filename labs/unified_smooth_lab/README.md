# Pure-BF16 GPU Lab (The `<3B` Reasoning Core Frontier)

This lab tests our best zero-training compression math on real GPUs (`PyTorch` BF16) with **zero quantization** and **zero per-layer embeddings (`PLE=OFF`, dropping `20.5B` params cleanly)**—so we know what genuinely works with zero shortcuts.

## Headline Result: The Cold-Verified `<3B` Reasoning Core

We mapped a complete multi-scale Pareto curve from `35B` all the way down to `38M` (`U1–U23`), producing standalone `.safetensors` checkpoints that cold-boot natively on Apple Silicon:

- **`U17D_1_Raw32K` (`2.961B`, `36L`):** Our live `<3B` champion — **`26.2 tok/s`** cold on Apple M5 (`59.0 tok/s` at 3-agent swarm, `6.04 GB` RAM), **`0/13`** memorized trivia leaks, `3/6` Socratic, `OOD6 PASS`.
- **`U22_2_RawHC` (`2.904B`, 100% raw `HC`):** Best probability preservation (`Irred = 0.830`, `OB = 0.966`).
- **`U23_CROWN` (`2.971B`, 100% raw `HC`):** Best analytical reasoning score (`AR = 0.451`, `0/13` leaks).
- **Sub-2.2B to 38M scale curve:** `U20_1_32L` (`2.17B`, `30.9 tok/s`), `U20_3` (`599M`, `61.5 tok/s`), and `U19_4` (`38M`, `313 tok/s`) verify the architecture scales smoothly across 3 orders of magnitude.

**When to use this folder:** Whenever a breakthrough in `hyperlab/` is ready for clean, zero-quantization GPU proof and standalone export.
