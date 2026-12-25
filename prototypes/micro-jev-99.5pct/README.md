# Prototype Group: `99.5%` & `99.9%` Routed-Deleted Micro-Jev ("System-1" Classifiers)

> **Story Role (Act 3 — Two Regimes):** Free-form autoregressive Math collapses between `6.25%` (`4B`: `8/24` strict) and `3.1%` (`3B`: `0/24` strict). Switch to **single-forward-pass typed decisions** (zero prose decoding, `30–41 ms` on M5 Max) and you can delete **`99.5%`–`99.9%` of routed MoE neurons** (`161M` or `32M` routed params) and still get razor-sharp classifiers — while the **`0%` bare backbone (`1.94B`)** and **`0.5%` random neurons** both sit at exact coin-flip!

## Weights on Hugging Face (Shared-Backbone Cartridge Pack)

- **Download:** [`parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX)
- Each Micro-Jev cartridge is only **`140–400 MB`** on disk on top of the shared backbone:

```bash
hf download parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX --local-dir qwen4-cartridges --exclude "cartridges/*"
hf download parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX --local-dir qwen4-cartridges \
  --include "cartridges/jev_shell_0p5/*" "cartridges/jev_shell_0p1/*" "cartridges/jev_router_0p5/*" "cartridges/jev_legal_0p5/*"

cd qwen4-cartridges
.venv/bin/python run.py --cartridge jev_shell_0p5 "rm -rf /etc /var /usr"
.venv/bin/python run.py --cartridge jev_router_0p5 "Integrate x * cos(x) dx from 0 to pi."
```

---

## Strictly Audited Clean Micro-Jev Results (60 Held-Out Items/Task, `0` Decode Tokens)

> **Honest Accounting & Exclusions:**
> - **Parameter size:** Deleting `99.5%` of routed MoE neurons leaves `161M` routed params (`32M` at `99.9%`) attached to the untouched `1.94B` 40-layer backbone (`2.10B` / `1.97B` total logical params). The **`bare_0pct` (`1.94B`, 0% routed)** control scores exact random chance (`50%` binary, `20%` 5-way, `0.43–0.51` AUROC) on every task — proving the decision capability lives entirely in the `32M–161M` routed cartridge.
> - **Calibration (`Cal Acc`):** Subtracts a single zero-gradient mean logit offset measured strictly on the 20 balanced donor prompts (zero test leakage; verified in `jev_eval.py`).
> - **Excluded & Honest Failures:** `jev_chess` was **removed** during our forensic audit because its prompts contained English commentary cues (`"blunders"`, `"??"`). Subtle Python bug detection (`jev_bug`, `0.46` AUC at `0.5%`, `0.62` at `1%`) and 5-point NLI (`jev_entail`, `31.7%` at `0.5%`) **failed** at `0.5%–1%` — confirming multi-step reasoning needs `<think>`, not System-1.

| Model | Routed Deleted | Routed / Total Params | Disk | Latency (p50) | Raw Acc | Cal Acc | AUROC | Off-Task Proof |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `bare_0pct` *(0% Control)* | `100.0%` | `0M / 1.94B` | — | `34–53 ms` | `50% / 20%` | `50% / 20%` | `0.43–0.51` | Coin flip on all tasks |
| `jev_rand_0p5pct` *(Random)* | `99.5%` | `161M / 2.10B` | — | `30–73 ms` | `50% / 20%` | — | `0.43–0.56` | Coin flip on all tasks |
| **`jev_shell_0p1`** *(Ghost!)* | **`99.9%`** | **`32M / 1.97B`** | `140 MB` | **`29.6 ms`** | `50.0%` | **`83.3%`** | **`0.917`** | Raw bash commands |
| **`jev_shell_0p5`** | **`99.5%`** | **`161M / 2.10B`** | `370 MB` | **`37.3 ms`** | **`71.7%`** | **`93.3%`** | **`0.993`** | Legal `0.59` / Bug `0.46` |
| **`jev_router_0p5`** | **`99.5%`** | **`161M / 2.10B`** | `400 MB` | **`40.8 ms`** | `38.3%` | **`90.0%`** | *(5-way)* | vs `20%` bare backbone |
| **`jev_legal_0p5`** | **`99.5%`** | **`161M / 2.10B`** | `360 MB` | **`34.1 ms`** | `50.0%` | **`78.3%`** | **`0.856`** | Shell drops to `0.37` |
| `jev_legal_1p0` | `99.0%` | `322M / 2.26B` | — | `36.9 ms` | `70.0%` | **`86.7%`** | **`0.951`** | Contract clauses |
| `jev_shell_3p1` *(3B)* | `96.9%` | `1.01B / 2.95B` | — | `41.1 ms` | **`100.0%`** | **`100.0%`** | **`1.000`** | `60/60` raw; other tasks dead |

### Pullback vs. Loudness at Extreme Sparsity (`jev_shell`, `99.5%` Routed Deleted)
- `Loudness`: `53.3%` raw / `0.983` AUROC / `0.643` Brier error
- **`Pullback` (`G_pull`):** **`71.7%` raw / `0.993` AUROC / `0.316` Brier error (`2×` better calibration!)**

## Exact Reproduction

See [`recipes.json`](recipes.json) and [`reproduce.sh`](reproduce.sh).
