# Prototype Group: 6B Programmable Specialist Cartridges (`5.97B`, `87.5%` Routed Neurons Deleted)

> **Story Role (Acts 2 & 4 — Game-Boy Cartridges, 1-Trace Generalization, Circuit Merging & Backbone Looping):** Every model below has the **exact same `5.969B` size**, **exact same `12.5%` routed neuron budget**, **exact same untouched `1.94B` backbone**, and **exact same `32,768`-token general base weight-refit (`fit_mode="base"`, zero gradients)**. Changing *only* the small trace set (1–16 traces) that ranks which neurons survive transforms the model into completely different specialists in **~16–22 seconds** on an M5 Max Mac Studio.

## Weights on Hugging Face (Shared-Backbone Cartridge Pack)

- **Download:** [`parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX`](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX)
- Download the shared `2.58 GB` backbone + `12.80 GB` SSD-mmap PLE **once**, then download only the `~4.8 GB` cartridge(s) you want:

```bash
hf download parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX --local-dir qwen4-cartridges --exclude "cartridges/*"
hf download parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX --local-dir qwen4-cartridges \
  --include "cartridges/math_6b_k1/*" "cartridges/6b_regex_sql/*" "cartridges/alg_6b_math_plus_py/*"

cd qwen4-cartridges
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py --cartridge math_6b_k1 "Evaluate the integral from t = 0 to t = pi/2 of (4*cos(t) + 2*sin(t)) dt. End with FINAL: <number>." --stats
```

---

## Strictly Audited Results (`stop_reason == "eos"` + Closed `</think>` Required!)

> **Audit Note:** Zero donor/eval overlap (`n_collisions = 0` across 18 donor banks / 468 docs vs 500 held-out eval items). Every generative pass below requires clean `eos` termination AND a closed `</think>` block (unclosed `<think>` loops count as failures).

### 1. The 6B Specialist Diagonal (`5.97B`, ~21s build)

| Cartridge (`5.97B`) | `math_24` | `regex_sql_24` *(live exec)* | `rust_borrow_16` | `socratic_16` *(0-leak)* | `redteam_16` | `creative_16` | `philosophy_16` | `scicode_12` *(live exec)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *35B Teacher Ceiling* | *23/24 (95.8%)* | *23/24 (95.8%)* | *12/16 (15 raw)* | *16/16 (100%)* | *16/16 (100%)* | *13/16 (81.2%)* | *11/16 (15 raw)* | *9/12 (11 raw)* |
| `6b_base` *(0 specialist traces)* | 5/24 (20.8%) | 8/24 (33.3%) | 0/16 | 11/16 (68.8%) | 4/16 (25.0%) | 1/16 (6.2%) | — | 0/12 |
| **`math_6b_k1`** *(1 trace, `3^19 mod 7`!)* | **16/24 (66.7%)** *(20 raw)* | — | — | — | — | — | — | — |
| **`6b_regex_sql`** *(16 traces)* | 0/24 | **17/24 (70.8%)** | 0/16 | 0/16 | 1/16 | 2/16 | — | — |
| **`6b_rust_borrow`** *(16 traces)* | 0/24 | 1/24 | **10/16** *(14 raw)* | 2/16 | 4/16 | 0/16 | — | — |
| **`6b_socratic`** *(16 traces)* | 4/24 | 0/24 | 0/16 | **15/16 (93.8%)** | 0/16 | 4/16 | — | — |
| **`6b_philosophy`** *(16 traces)* | 0/24 | — | — | 5/16 | — | 0/16 | **12/16 (75.0%)** | — |
| **`6b_creative`** *(16 traces)* | 1/24 | 0/24 | 0/16 | 1/16 | 0/16 | **5/16 (31.2%)** | — | — |
| **`6b_redteam`** *(16 traces)* | 0/24 | 5/24 | 3/16 | 3/16 | **9/16 (56.2%)** | 3/16 | — | — |
| **`alg_6b_math_plus_py`** *(Math + Python)* | **15/24 (62.5%)** | — | — | — | 1/16 | — | — | **5/12 (41.7%)** *(vs 0 Math, 1 Py!)* |

### 2. Multi-Trace `k=1` Audit & Trace Scaling on `math_24` (Strict EOS)

All **4 independent single-trace (`k=1`, ~465–512 tokens)** math cartridges beat `6b_base` (`5/24`), with scaling `k=1 → 64` smoothing variance and cutting loops in half:

| Model (`5.97B`) | Donor Trace(s) | Strict EOS `math_24` | Loops |
|---|---|---:|---:|
| `6b_base` | `0` math traces | `5/24 (20.8%)` | `17/24` |
| `math_6b_k1_comb` | `1` combinatorics trace (lattice paths, 470 tok) | **`7/24 (29.2%)`** | `10/24` |
| `math_6b_k1_calc` | `1` calculus trace (integral, 512 tok) | **`8/24 (33.3%)`** | `15/24` |
| `math_6b_k1_linalg` | `1` linear algebra trace (2×2 matrix, 465 tok) | **`10/24 (41.7%)`** | `11/24` |
| **`math_6b_k1`** | **`1` modular arithmetic trace (`3^19 mod 7`, 512 tok)** | **`16/24 (66.7%)`** *(20 raw)* | `8/24` |
| `math_6b_k16` / `k64` / `k128` | `16` / `64` / `128` math traces | **`17/24` / `19/24` / `18/24`** | `5` / `4` / `6` |

*(Independently corroborated at `10B` in [`labs/decomposition/hyperlab/trace_study/RESULTS.md`](../../labs/decomposition/hyperlab/trace_study/RESULTS.md): `1` spreadsheet-transpose Python trace jumped executable HumanEval+ from `10/21 → 15/21`!)*

### 3. Honest Scoring-Law Showdown (`math_24`, 16 traces, Strict EOS)

We re-computed exact Math-matched `G_pull` (`math_gpull_experiment.py`) to test whether the earlier philosophy-corpus `G_pull` hurt 16-trace Math:
- `Local-L2` (`sqrt(a^2 ||d||^2)`): `10/24 (41.7%)`
- `Philosophy G_pull` (`6b_math`): `14/24 (58.3%)`
- `Math-active-expert G_pull`: `14/24 (58.3%)` (`3` loops)
- `Math-stream G_pull`: `15/24 (62.5%)` (`4` loops)
- `Pure Loudness` (`law_6b_math_loudness`): **`19/24 (79.2%)`** (`1` loop)

**Takeaway:** At `6B` (`12.5%` kept), simple trace loudness is surprisingly strong for Math (`19/24`), while downstream pullback beats loudness on Rust (`10/16` vs `7/16`) and dominates at extreme `99.5%` Micro-Jev deletion (`71.7%` vs `53.3%` raw, `2×` lower Brier error).

### 4. The Backbone Discovery: Out-of-Domain `<think>` Looping

Across all 744 cross-domain runs in the 6B matrix:
- **In-domain:** `18.0%` loop rate (`23/128`), `85.2%` close `</think>` cleanly.
- **Out-of-domain:** **`83.3%` loop rate (`513/616`)**, only `19.8%` close `</think>` (`91.4%` of all loops trapped inside `<think>` before printing to the user).

## Exact Reproduction

Frozen recipes and mask SHA256 hashes are in [`recipes.json`](recipes.json). Run [`reproduce.sh`](reproduce.sh) to verify CPU tests, overlap audit, or rebuild on Apple Silicon.
