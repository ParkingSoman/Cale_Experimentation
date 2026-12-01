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

## 2. Real Limits vs. Best Practices
- **90 MiB per-file upload cap (REAL tunnel limit):** Compact `.pt` bundles (`float16` for large matrices, JPEG bytes for images) and assert `<85 MiB` before `gpu_push`; split larger artifacts into multiple files.
- **No `scipy` in UVA `python` conda env (REAL cluster fact):** Replace `scipy` calls (e.g., `scipy.special.ndtr`) with pure PyTorch equivalents (`0.5 * (1 + torch.erf(x / sqrt(2)))`) so cluster scripts have zero external non-PyTorch dependencies.
- **Zero-data GPU split, symmetric `triu_f32` packing, `.clone()` sharding & `/bigtemp` reuse:** For zero-photo circuit/wiring runs, keep the GPU script 100% dataset-free (`<50 KB` upload!), pack symmetric `4865×4865` matrices as 1D `float32` upper triangles (`47.3 MB` each instead of `189 MB`), and shard large `N = 2,048–4,096` `fp16` probe banks into `<= 256`-probe chunks (`~37 MiB` each) using **`.clone()` — NEVER `.contiguous()`** (a contiguous slice view retains the full parent tensor storage on `torch.save`, blowing past the `90 MiB` tunnel cap!). Pull individual shards in parallel batches rather than pulling the whole output folder as one tarball, then reassemble and grade locally. Before pushing large peer artifacts back to UVA, check `/bigtemp/fkm5yp/` via `cluster_sh` — peer sessions' shards are often already on `/bigtemp` (zero-MB upload; always run a 1-second local check verifying reconstructed shards match the merged file's tensors and `sample_weights`!).
- **No backups on `/bigtemp` (REAL storage fact):** Pull compact `res_<tag>.tar.gz` and winning checkpoints back via `gpu_pull` as soon as jobs finish.
- **Minimize distinct MCP tool calls:** Stick to `gpu_free`, `gpu_push`, `gpu_run_best`, `gpu_widen`, `gpu_status`, `gpu_pull`, `gpu_cancel`, and `cluster_sh` to keep approval friction low.
- **HTTP 502 / timeout double-submit safety & relay/nesting hygiene:** If `gpu_run_best` returns a transient HTTP 502 or a 3-minute MCP timeout (`context deadline exceeded`), ALWAYS call `gpu_status` / `jobs_list` first before re-submitting — the job often already entered Slurm before the relay timed out. Issue `uva-tools` MCP calls sequentially (avoid concurrent bursts) and keep `widen_after_s=10` so submits return inside the proxy timeout. Because a folder `gpu_push(name="foo", remote_dir="foo")` unpacks into `/bigtemp/fkm5yp/foo/foo/` while a single-file `gpu_push(name="bar.py", remote_dir="foo")` lands in `/bigtemp/fkm5yp/foo/bar.py`, never switch `DIR` solely on `[ -d "$DIR/foo" ]` — instead check the target file itself (`SCRIPT="$BASE/bar.py"; [ ! -f "$SCRIPT" ] && SCRIPT="$BASE/foo/bar.py"`) and export `PYTHONPATH="$BASE:$BASE/foo:$PYTHONPATH"`.
- **Cross-GPU deterministic precision (`TF32`):** Ampere/Hopper nodes (`a100`/`h100`) enable TF32 by default (`~8e-3` rounding drift vs. Turing `rtx_2080ti` `~5e-6`). For exact folded-weight or deterministic verification jobs, disable TF32 explicitly (`torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False`).
- **PyTorch `sm_75+` hard floor (REAL cluster crash):** The cluster PyTorch env supports `sm_75–sm_120` only (`gtx_1080ti`/`tesla_p100` `sm_60/61` crash with `cudaErrorNoKernelImageForDevice`). Never pass `gpu_gb < 16` when widening; use `gpu_gb=16` (and prefer `dtype="bf16"` for multi-thousand-step training loops — `bf16` cards ran 3 cuts in 10 min vs. >75 min for 1 cut on non-bf16 Turing `rtx_6000`).

## 3. Fast, Bug-Free Launch Workflow
1. **Local Mac `--smoke` gate first:** Pass a fast (<30s) `--smoke` run locally verifying zero-masks, identity `KL < 1e-4`, L-BFGS contiguous grads, and Mac reference KL match before uploading. Make the cluster script self-contained (inline tiny helpers like `split_fn` instead of relying on fragile repo imports).
2. **Survey live cards & gate precision cleanly:**
   - Call `gpu_free(refresh=True)` first. Fast free cards like `rtx_6000` (24 GB) lack `bf16` while `rtx_4000_ada`/`a4500`/`a40`/`a100`/`h100` support `bf16`.
   - Always gate autocast on `USE_BF16 = (DEV == "cuda") and torch.cuda.is_bf16_supported()` (falling back cleanly to `float32` on Turing cards), and request `dtype="fp16"`, `gpu_gb=16` initially (unlocks fast 16–48 GB cards). If a chunked low-VRAM job (`< 6 GB`) stalls in `PENDING (Priority)` while `rtx_2080ti` (11 GB) cards are idle, call `gpu_widen` to add `rtx_2080ti` — it starts immediately and finishes fast.
3. **Parallel fan-out & in-job speedups:**
   - Use `allow_parallel=True` and `widen_after_s=20` to fan out independent cuts across idle GPUs (5× faster wall-clock!). Parallel Antigravity sessions can safely use UVA at the same time — run `gpu_free(refresh=True)` so each session grabs separate idle cards instead of avoiding GPUs unnecessarily.
   - Inside each job: use shared-batch `--multi` training (run all starts on identical batches with **one** teacher pass), save checkpoints incrementally after each bar (so finished bars can be pulled & analyzed while later bars run!), and pack tiny `res_<cut>.tar.gz` separately from heavier `ckpts_<cut>.tar.gz`.
   - **Frozen-trunk feature caching (`25×` speedup):** For late-layer training sweeps with a frozen early trunk, precompute 2 augmented views of `(s3, zA)` in `fp16` VRAM/RAM once (~2.2 GB, ~28s) instead of repeating `roi_align` + early trunk + teacher every batch, and never call CPU-returning trunk helpers (`forward_trunk_s3`) inside GPU autocast training loops.
4. **Monitoring:** Use `schedule` timers (`10–20 min`) + `gpu_status(job_ids=[...])` instead of tight polling loops.
