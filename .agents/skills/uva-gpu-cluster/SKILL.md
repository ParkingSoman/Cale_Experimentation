---
name: uva-gpu-cluster
description: >-
  Use this skill when staging files, submitting, monitoring, or pulling PyTorch
  training and evaluation jobs on the UVA CS Slurm GPU cluster via the uva-tools
  MCP server. Covers pre-staged datasets on /bigtemp, real tunnel/storage limits,
  GPU precision gating, parallel fan-out, and fast shared-batch training patterns.
---

# UVA CS Slurm GPU Cluster Runbook (`uva-tools` MCP)

## 1. Infrastructure & Pre-Staged Data
- **MCP Server:** `uva-tools` (configured globally in `~/.gemini/config/mcp_config.json`, backed by `~/uva-gpu/server.py` and macOS Keychain item `uva-gpu-relay` — zero plain-text secrets).
- **Transfer folders:** Copy files to `~/uva-gpu/outbox/` before calling `gpu_push`; `gpu_pull` downloads into `~/uva-gpu/inbox/`.
- **Pre-staged datasets on `/bigtemp/fkm5yp/`:**
  - Reading/val/test photos (`28,000` train / `2,000` held / `5,000` test) & loader: `/bigtemp/fkm5yp/n6/clean/curves/map_agents/resnet18/net.py`
  - **142,907** extra ImageNet-train photos: `/bigtemp/fkm5yp/distill/extra/extra_00..51.npz` (~28.1 GB decoded uint8; keep in VRAM if GPU `>=68 GB`, else pinned CPU RAM with `memory_gb=48`).
  - **`Qwen3.5-2B` Layer-22 caches & certified Tree Maps:** `/bigtemp/fkm5yp/m1_llm/` (`l22_tail_only.pt`, `l22_lm_head.pt`, `eval_bundle.pt`, `fast_l22_cache.pt`, `draconian_tree_map_gram.pt`, `draconian_treemap_l22.pt`).

## 2. Real Limits vs. Best Practices
- **90 MiB per-file upload cap (REAL tunnel limit):** Compact `.pt` bundles (`float16` for large matrices, JPEG bytes for images) and assert `<85 MiB` before `gpu_push`; split larger artifacts into multiple files.
- **No `scipy` in UVA `python` conda env (REAL cluster fact):** Replace `scipy` calls (e.g., `scipy.special.ndtr`) with pure PyTorch equivalents (`0.5 * (1 + torch.erf(x / sqrt(2)))`) so cluster scripts have zero external non-PyTorch dependencies.
- **Zero-data GPU split, symmetric `triu_f32` packing, `.clone()` sharding & `/bigtemp` reuse:** For zero-photo circuit/wiring runs, keep the GPU script 100% dataset-free (`<50 KB` upload!), pack symmetric `4865×4865` matrices as 1D `float32` upper triangles (`47.3 MB` each instead of `189 MB`), and shard large `N = 2,048–4,096` `fp16` probe banks into `<= 256`-probe chunks (`~37 MiB` each) using **`.clone()` — NEVER `.contiguous()`** (a contiguous slice view retains the full parent tensor storage on `torch.save`, blowing past the `90 MiB` tunnel cap!). Pull individual shards in parallel batches rather than pulling the whole output folder as one tarball, then reassemble and grade locally. Before pushing large peer artifacts back to UVA, check `/bigtemp/fkm5yp/` via `cluster_sh` — peer sessions' shards are often already on `/bigtemp` (zero-MB upload; always run a 1-second local check verifying reconstructed shards match the merged file's tensors and `sample_weights`!).
- **No backups on `/bigtemp` (REAL storage fact):** Pull compact `res_<tag>.tar.gz` and winning checkpoints back via `gpu_pull` as soon as jobs finish.
- **Minimize distinct MCP tool calls:** Stick to `gpu_free`, `gpu_push`, `gpu_run_best`, `gpu_widen`, `gpu_status`, `gpu_pull`, `gpu_cancel`, and `cluster_sh` to keep approval friction low.
- **HTTP 502 / timeout double-submit safety & relay/nesting hygiene:** If `gpu_run_best` returns a transient HTTP 502 or a 3-minute MCP timeout (`context deadline exceeded`), ALWAYS call `gpu_status` / `jobs_list` first before re-submitting — the job often already entered Slurm before the relay timed out. Issue `uva-tools` MCP calls sequentially (avoid concurrent bursts) and keep `widen_after_s=10` so submits return inside the proxy timeout. Because a folder `gpu_push(name="foo", remote_dir="foo")` unpacks into `/bigtemp/fkm5yp/foo/foo/` while a single-file `gpu_push(name="bar.py", remote_dir="foo")` lands in `/bigtemp/fkm5yp/foo/bar.py`, never switch `DIR` solely on `[ -d "$DIR/foo" ]` — instead check the target file itself (`SCRIPT="$BASE/bar.py"; [ ! -f "$SCRIPT" ] && SCRIPT="$BASE/foo/bar.py"`) and export `PYTHONPATH="$BASE:$BASE/foo:$PYTHONPATH"`.
- **Cross-GPU deterministic precision (`TF32`):** Ampere/Hopper nodes (`a100`/`h100`) enable TF32 by default (`~8e-3` rounding drift vs. Turing `rtx_2080ti` `~5e-6`). For exact folded-weight or deterministic verification jobs, disable TF32 explicitly (`torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False`).
- **PyTorch `sm_75+` hard floor (REAL cluster crash):** The cluster PyTorch env supports `sm_75–sm_120` only (`gtx_1080ti`/`tesla_p100` `sm_60/61` crash with `cudaErrorNoKernelImageForDevice`).
- **Mac-Floor & Smart GPU Queue Wait (Empirically Measured Apple M5 24 GB vs. UVA):**
  - Matched Qwen3.5-2B Layer-22 `bf16` benchmarks (`bench_m5_bf16.json` vs `bench_uva_bf16.json` vs `adriatic` logs):
    - **Local Apple M5 (24 GB MPS `bf16`):** exact 248k-vocab `lm_head` (1 suite) = **`2.43 s`**, 262k corridor QMC = **`7.55 s`**, 5-suite Layer-23 screen = **`1.28 s`**, `6144×6144` Cholesky = **`0.155 s`**, **zero queue/relay wait**.
    - **UVA `rtx_4000` (8 GB `adriatic`, speed `1.7`, no bf16):** exact 248k `lm_head` = **`5.61 s`** (`2.3×` slower than M5!), 262k corridor = **`9.80 s`**, 256-seq Layers 0–21 = **`29.3 s`**, trips `<14 GB` batch-size-2 throttle!
    - **UVA `A100 80GB` (`cheetah04`, speed `10.5`, bf16):** exact 248k `lm_head` = **`0.144 s`** (**`39×` faster than `adriatic`, `16.9×` faster than M5!**), 262k corridor = **`1.19 s`**, 5-suite Layer-23 screen = **`0.082 s`**, 256-seq Layers 0–21 = **`1.9 s`** (**`15.4×` faster than `adriatic`!**).
  - **Hard Mac-Floor Routing Law:**
    - **NEVER submit or widen onto cards worse than Apple M5 (24 GB):** strictly ban `a16` (`0.6`), `rtx_4000` 8 GB (`1.7`), `rtx_2080ti` 11 GB (`2.0`), `a4000` 16 GB (`2.5`), `tesla_p100`, `gtx_1080ti`.
    - **Use `gpu_gb=20, dtype="bf16", widen_after_s=0`** (locks to `h100_94gb|a100_80gb|a100_40gb|a40`). If pending and you want wider fast-tier reach, call `gpu_widen` ONLY to `"h100_94gb|a100_80gb|a100_40gb|a40|rtx_6000|rtx_5080|rtx_4000_ada|a4500"` — NEVER widen to all fitting cards!
    - **Dual-track when 0 Better-Than-Mac cards are free:** Run rapid Layer-22 / fitting work **immediately on local Apple M5 (`mps`, `bf16`)** via `fast_lab_utils.py` / `run_local_m5_lab.py` while heavy full-model or exact 248k-vocab jobs wait patiently (**~25-min background timer**) for a Better-Than-Mac UVA GPU!
- **Slurm Backfill Sizing on `affogato*` (`RTX 4000 Ada` 20 GB):** Even when `gpu_free` shows 3–4 free `rtx_4000_ada` cards, requesting `memory_gb=40..48` or `hours >= 1` often stalls in `PENDING (Priority)`. For lightweight Layer-22 / streaming jobs whose peak CPU RAM is `<12 GB`, request **`memory_gb=24`** and **`hours=0.45..0.75`** (`27–45 min`) alongside the Better-Than-Mac `bf16` constraint (`h100_94gb|a100_80gb|a100_40gb|a40|rtx_5080|rtx_4000_ada|a4500`) to trigger immediate Slurm backfill.
- **Fast status checks (`8s` vs `117s`):** ALWAYS pass explicit `job_ids=[...]` (or `hours=2`) to `gpu_status` — calling `gpu_status()` with default `hours=12` fetches 100+ jobs and takes ~2 minutes!
- **Avoid CPU-RAM queue traps (`squeue --start` + right-sized `memory_gb`):** When `gpu_free` shows free Better-Than-Mac cards (`rtx_4000_ada`, `rtx_6000`) yet jobs stay `PENDING (Priority)`, immediately run `squeue --start -j <ids>` and `sinfo -p gpu -o "%12N %18G %7m %7e %10T"` via `cluster_sh`. Free `affogato` nodes often have only `~25 GB` free CPU RAM — over-requesting `memory_gb=48` causes 3–5 hour delays. Keep Layer-22 CPU RAM lean (`memory_gb=20–24`) by passing index slices (`seq_idx`) instead of copying multi-GB Half-A/Half-B caches, dropping unused cached tensors, and `del` + `gc.collect()`ing raw 3 GB training files before allocating solver caches.
- **Qwen3.5 Layer-22 lightweight tail & DeltaNet `torch.compile` threshold:** For Layer-22 work, load `/bigtemp/fkm5yp/m1_llm/l22_tail_only.pt` (`172 MiB`, `<0.5s` load) via `fast_lab_utils.load_l22_tail_only` instead of the full 4.5 GB multimodal model. For full Layers 0–21 passes, `torch.compile` on `linear_attn` gives `1.31×` after a `61.6s` warmup — only enable it for long runs (`>1,200` sequences).

## 3. Fast, Bug-Free Launch Workflow
1. **Local Mac `--smoke` gate first:** Pass a fast (<30s) `--smoke` run locally verifying zero-masks, identity `KL < 1e-4`, L-BFGS contiguous grads, and Mac reference KL match before uploading. Make the cluster script self-contained (inline tiny helpers like `split_fn` instead of relying on fragile repo imports).
2. **Survey live cards & apply the Mac-Floor rule cleanly:**
   - Call `gpu_free(refresh=True)` first.
   - Always gate autocast on `USE_BF16 = (DEV == "cuda") and torch.cuda.is_bf16_supported()` (falling back cleanly to `float16`/`float32` if needed).
   - Submit with `gpu_gb=20, dtype="bf16", widen_after_s=0` (or explicit Better-Than-Mac `gpu_widen` constraint) so Slurm NEVER degrades onto `rtx_4000` (8 GB), `a16`, or `rtx_2080ti`. While queued for a fast GPU, iterate immediately on the local Apple M5 (24 GB).
3. **Parallel fan-out & in-job speedups:**
   - Use `allow_parallel=True` to fan out independent cuts across Better-Than-Mac GPUs (5× faster wall-clock!). Parallel Antigravity sessions can safely use UVA at the same time — run `gpu_free(refresh=True)` and coordinate via `send_message` when sharing a repo.
   - Inside each job: use shared-batch `--multi` training (run all starts on identical batches with **one** teacher pass), save checkpoints/JSONs atomically after EVERY completed method/cut with a `--resume` flag (skip already-saved methods on wall-time restart with zero wasted GPU hours!) plus periodic solver progress pings (`eval=1,10,20,30`), use two-speed screening (`fast_lab_utils.py` Layer-23 screener `~0.08s` A100 / `1.28s` M5 -> exact 248k-vocab KL ONLY on top winners!), and pack tiny `res_<cut>.tar.gz` separately from heavier `ckpts_<cut>.tar.gz`.
   - **Frozen-trunk feature caching (`25×` speedup):** For late-layer training sweeps with a frozen early trunk, precompute 2 augmented views of `(s3, zA)` in `fp16` VRAM/RAM once (~2.2 GB, ~28s) instead of repeating `roi_align` + early trunk + teacher every batch, and never call CPU-returning trunk helpers (`forward_trunk_s3`) inside GPU autocast training loops.
4. **Monitoring:** Use `schedule` timers (`4–25 min`) + `gpu_status(job_ids=[...])` (never bare `gpu_status()` with 12h default) instead of tight polling loops.
