# Experiment Hygiene & Solver Playbook

Load this reference when designing, debugging, or running experiments in `research/clean/neurons/`.

## 1. Metric & Baseline Audits (Anti-False-Confidence)
- Compare against **actual saved trained checkpoints** on disk (not just synthetic/proxy ceilings) on the *exact same* editable parameter set and test split.
- Fast evaluators must patch full `state_dict()` entries (including biases like `fc.bias` and BatchNorm buffers, not just `named_parameters()`).
- Verify every build/ablation label matches the exact tensors patched in code, and verify cross-runner parity (`W0` baseline within `<0.05%` across all suites) before comparing numbers across cluster vs. local runners.

## 2. Converged, Non-Memorizing Training Baselines
- **Prevent small-cut LR blowups:** Check existing run JSONs (e.g., `oc_ladder.json`) for proven per-cut learning rates and always include linear warmup (`5%–10%` of steps); small cuts (`n11`) and large tensors (`conv2`, `downsample`) blow up under generic LRs.
- **Curvature-scaled optimizer showdown:** Run **Muon-style Newton-Schulz spectral updates** (`SpectralMuonAdamW`) and **L-BFGS (`strong_wolfe`)** alongside tuned AdamW on held-selected LR grids with automatic interior-bracket extension (never clipped at a grid edge), EMA shadow (`0.995`), `train ≈ held` zero-memorization verification, and a `2×`-step doubling convergence check.
- **L-BFGS conv contiguity:** Force `p.grad = p.grad.contiguous()` inside `closure()` to avoid non-contiguous `.view(-1)` crashes.
- **Blank-slate fairness & 4+1 grading:** For random-layer starts (`RandLayer`), put the freshly randomized block's BatchNorms in `.train()` while keeping pretrained BNs in `.eval()`. Grade serious builds across all 4 real suites (`imagenet_1k`, `cifar100_1k`, `docs_285`, `shifted_1k`) plus the **5th Weird / High-Tension Gradient Suite** (`geom_blocks`, `jigsaw_16x16`, `invert_extreme`, `blah_noise`), with paired bootstrap 95% CIs, component grafting, and `job_test` split by **clean interior vs. outer border ring**.
- **Prevent silent no-grad import crashes:** Never put `torch.set_grad_enabled(False)` at module top-level in importable scripts (use `@torch.no_grad()` or put it inside `main()`), and explicitly set `torch.set_grad_enabled(True)` *after all imports* and inside training functions.

## 3. Stage-1 Completeness & Seen-vs.-Unseen Trajectories
- Never treat an in-domain real-data map as an unbiased Stage-1 ceiling; run a semantic seen-domain vs. unseen-domain crossover check (e.g., ImageNet Animals `<400` vs. Objects `>=400`).
- Test Stage-1 completeness with BOTH:
  1. **Child-Frequency Sufficiency:** Freeze Stage-1 wiring and optimize only `|D|` config scalars `child_weights` vs. full unconstrained write training on the same editable tensors.
  2. **Causal Seen-vs.-Unseen Trajectory:** Train on Split A only and verify whether unseen Split B flattens/drops immediately rather than climbing like raw `Z`.
- **Anti-sabotage trajectory & graft hygiene:** Screen learning rates *independently per starting model* on a held slice of the seen domain (never reuse raw `Z`'s hot LR on warm-started models), and keep exact cut-layer grafts (`graft_W_plus_R`) strictly labeled separately from full `Stage4+Head` (`FreeAllS4`).

## 4. Circuit Wiring, Frozen-Chip Probing & Continuous Gradients
- **Spatial splits:** In conv layers, always split wiring diagnostics into exact PSD outer-border vs. clean-interior (`G_all = (25/49) G_int + (24/49) G_brd` on `7×7`) AND audit all 8 outer-neighbor `3×3` spatial lags `(dy, dx) != (0, 0)` where `92%–96%` of Dead-Space Reading lives.
- **100% frozen-chip zero-photo probing:** Hook all upstream and downstream `BatchNorm2d` pre-inputs on frozen `A.eval()` using per-batch + per-sample hinge tension corridors spanning the full continuous tension spectrum (Tight Natural -> Mid/Sharp Docs -> Broad/Unusual) plus frozen internal-layer (`s1`) high-rank probes inside ONE single-source consistent `N = 2,048–4,096` probe bank (`assert max|G_master - G(exported_probes)| < 1e-4`, verifying bit-for-bit frozen weights/buffers and `>=0.99` seed repeatability).
- **No hub blobs or diluted split resistance:** Never dump raw forced `AND` miters into an unweighted Gram average, and never measure single-pair split resistance via a 512-channel layer-average penalty (dilutes cost `~1/512`). Compute **exact undiluted multi-depth backward tangent resistance** (`cos(d z_i / d h, d z_j / d h)` across frozen-chip states).
- **Upstream BN anchoring & PSD-safe matrix surgery:** When running upstream hidden-layer excitations (non-frozen diagnostic sweeps), anchor BNs to batch stats (`mod.train(); mod.momentum = 0.0`). In matrix-surgery diagnostics, only use strictly PSD-preserving swaps (correlation-preserving mean/variance rescale, eigenvector-preserving eigenvalue swap, or convex blends `a*G1 + (1-a)*G2`) — never splice raw sub-blocks of two different PSD matrices.
- **Zero-photo probe scaling & 1-hop listening:** Expect light/medium cuts to keep gaining from `4k -> 8k` probes (degrees of freedom), while heavy cuts plateau at `4k` on `PostL40` and benefit from 1-hop head-free `PostL41` once given `8k` probes (`4k` under-constrains `PostL41`). Note `exp5b_internal_manifold_fraig.run_phase5_pipeline` only exports probe shards when `tag="main"`.
- **Zero-seed deterministic wiring, IEEE-754 parity & `O(1)`-depth local cones:**
  - Always disable TF32 (`torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False`) for exact cross-GPU deterministic checks (prevents `~8e-3` Ampere/Hopper rounding drift vs. `~5e-6` IEEE-754 fp32).
  - Use **GPU-cached prime-root Weyl/Kronecker QMC** (`u = ((n+1)*sqrt(prime_d)) % 1`, inverse normal via pure-PyTorch `erfinv`) instead of recreating `SobolEngine` per batch (`5,000×` faster, works for arbitrary dimension `D`, `0.0` bit-for-bit run-to-run diff, `3.4×` lower MAE and `381×` fewer sign flips than `torch.randn`).
  - For architecture-general / LLM-ready wiring without BatchNorm running-stat peeking, use **Transformer-style runtime self-normalization** (`SelfNorm2d` using only trained `(gamma, beta)` — keeps `512/512` valves alive, `0` sign flips, `0.00%–0.07%` doubling creep) and **`3–5`-block local upstream cones** (`O(1)` time per layer regardless of model depth). Always measure and report any saved-BN traffic-dial delta openly alongside BN-corridor builds.
- **Low-VRAM exact Jacobian overlap (`65×` less memory):** When computing all-neuron backward sensitivity matrices `g_i = d z_i / d h`, use `bs <= 4` and ONE matmul `M = gr @ gr.T` per sample, deriving `S_raw`, `S_act` (`M * outer(gate, gate)`), and `S_cos` (`M / outer(sqrt(diag(M)))`) without allocating extra `G_unit` or `G_act` copies (`< 1.5 GB` VRAM instead of `19.5 GB` OOM).

## 5. Co-Adapted Reading + Writing Solver Hygiene
1. Always include the kept-drift cancellation term when re-solving outgoing writes after surviving reads move: `target = W2_D @ aD_orig - W2_K @ (aK_new - aK_orig)`.
2. Never subtract different-sample Gram matrices (`G_master + (G_probe_new - G_probe_orig)` creates negative eigenvalues and explodes multi-round solves); use strictly-PSD residual updates or direct coupled solves (`J^T J` CG / direct joint L-BFGS).
3. For single-layer co-adapted solves, match the layer's full output **right after the next one-way valve** rather than compressing through the frozen classifier head (`25×` denser spatial constraints per probe, zero class-head bias), and audit finite probe count (`N` vs. free surviving parameters on light cuts like `n11`/`n64`) before diagnosing a solver flaw.
4. Flatten per-child `3×3` basis contractions into 2D BLAS matmuls `(512, nD*9) @ (nD*9, nK*9)` instead of 5D `einsum`, and include `n11` + `nK`-scaled ridge strictly on `held`.
5. **Multi-batch L-BFGS `closure()` autograd rule:** When accumulating gradients across multiple mini-batches inside an L-BFGS `closure()`, always construct parameter expressions (`W_cur = W_init + dW * mask`) *inside* the `for i in range(0, N, bs)` loop (constructing them outside causes `"Trying to backward through the graph a second time"` on batch 2).

## 6. Pre-Run Speed Checklist (5-Second Gate)
Before launching a multi-cut sweep, run a 5-second single-cut timing check and verify:
1. Reusing disk-cached maps/streams (slice one upfront master helper map per cut instead of rebuilding per cut).
2. Using `torch.linalg.cholesky` in `float32` (`~0.1s` on `4500×4500`) instead of `np.linalg.eigh`.
3. Slicing `cache["held"]` to `held[:150]` during held ridge screening (`~0.9s` vs `6.7s`) with 2-stage ridge screening (`n192`/`w50p_40` first, then `n11` on top-2 only).
4. Comparing `state_dict()` tensors on CPU before patching, caching unchanged early-layer outputs, and running the unchanged teacher once per script.

## 7. Coordinating With Parallel Antigravity Sessions
- List active conversations via `ConversationService/ListConversations` (with `BypassSandbox: true` if localhost is blocked in sandbox) and message peers directly via `send_message(Recipient=<conversation-id>)`.
- Explicitly mark coordination notes as *"Plan/sync only — do not execute if you're still in plan mode"* so you never trigger execution in a planning peer.
- Agree on explicit folder and GPU ownership upfront (read-only access to peer outputs, separate working directories, surgical `git add <paths>` instead of `git add -A`), and always re-read shared living docs fresh right before editing.
- **Share ideas & physics, not just logistics:** Explicitly communicate conceptual breakthroughs, negative physics findings, and locked vocabulary shifts to peer sessions so all tracks compound together. Never run `git checkout` to switch branches in a shared working directory while a peer session is actively working on it.

## 8. LLM, Fast-Cache & Multi-GPU Guardrails
- **Single locked precision & cache-dtype assertions:** Never let `bf16` vs. `fp16` silently flip across GPU types when sharing disk caches (`fast_l22_*`). Store `cache_dtype` inside every saved cache, hard-assert `mdtype == cache_dtype` on load, and hard-assert `abs(raw_Z_step0_rec) < 1e-4` across all suites. When using exact algebraic KL caching (`KL = neg_H_t + logsumexp(z_s) - <h_s, E_w_t>`), NEVER apply per-token `.clamp_min(0.0)` (biases zero-mean rounding noise upward!).
- **Exact zero-offset Bregman KL caching & `float32` `strong_wolfe` smoothness:** Always accumulate teacher expected word vectors `E_w_t = sum_v p_t[v] W_lm[v]` in chunked `float32` (never cast `p_t` to `bf16`, which adds `~7e-3` rounding bias), and store the exact Bregman constant `neg_H_t = <h_t.float(), E_w_t> - logsumexp(z_t)` so `bf16` matmul rounding cancels to exact `0.000000` at identity. Inside `L-BFGS strong_wolfe` closures, keep `lm_head` matmuls strictly in `float32` (casting hidden states to `bf16` inside `strong_wolfe` creates `~4e-4` staircase bumps that stall line-search on iteration 1 with zero parameter movement).
- **Tied `embed_tokens` / `lm_head` offload safety:** On LLMs with tied input/output word tables (like `Qwen3.5-2B`), offload only `layers[0..layer_idx-1]` — never move `embed_tokens` to CPU while `lm_head` stays on GPU.
- **Constant effective batch size across GPUs:** Never silently lower effective `bs` on smaller-VRAM GPUs; always hold effective `bs` fixed via gradient accumulation so every cut and wire scope trains on identical token budgets.
- **Unbiased LR screening, 1D-vs-2D scaling & complete EMA evaluation:**
  - Screen LRs on **raw (non-EMA) weights with flat post-warmup LR** (never a sluggish EMA shadow or early-decaying cosine screen), and iterate outward (`while best_lr == edge`) until every start reaches a true interior minimum.
  - In `SpectralMuonAdamW`, scale 1D parameters (RMSNorm/LayerNorm/biases) down to match 2D Muon's `~1/sqrt(m*n)` per-entry RMS (e.g., `adam_lr ≈ 0.005 * muon_lr`) so 1D dials never explode.
  - Whenever evaluating `use_ema=True` on multi-module scopes (e.g., Layer 22 + Layer 23 + norm), swap EMA states into **every** edited module (and reload `best_ema_snap` into all modules *before* computing final `clean_train_kl`/`held_kl`).
- **Stratified slicing, multi-language packing & top-`k` index safety:**
  - Slice top-`k` *before* sorting indices (`sorted(ranked[:k])`, never `sorted(ranked)[:k]`) and assert positive selectivity (`mean_logratio > 0`) on every capability branch.
  - Always use stratified per-domain slices (never `[:128]` on an unshuffled concatenated training tensor) for `clean_train_kl`, and interleave or quota-slice multi-language blocks so one high-density language cannot fill the entire token budget.
- **Strict zero-data & determinism claims:** Never tune Stage-1 hyperparameters (`ridge`) on held real text or pick a winning Stage-1 engine on test suites. Only claim `0.0` run-to-run determinism for stages where `set_exact_determinism(True)`, fixed solver hyperparameters (`bs`, `history_size`), and an explicit `run1 == run2 == 0.0` test actually passed.
- **Draconian LLM Tree Mapping (`L=16` Wide-Short + Pure-Weight ATPG + Exact 3-Matmul P2C):**
  - Never rely on `512–1,024` long `128`-token serial rollouts (touches only `0.2%–0.4%` of a `248k` vocabulary and stalls at `~0.956` / `38` strong sign flips). Instead, stream **wide-and-short `16`-token continuations** (`8,192–16,384 × 16`, `bs=128`, `256` pure-weight dictionary clusters) via forward hooks during generation (`0` second pass, `0` RAM bloat, `0.0` determinism).
  - Close tail specialist neurons (`row_corr < 0.99`) using **Pure-Weight Dictionary-Key ATPG** (`W_lm @ (g_fin * W_down[:, i])` and `(W_embed @ W_gate[i])_+ * |W_embed @ W_up[i]|`, alternating even/odd trigger keys cleanly into `Half A`/`Half B`).
  - Certify **BOTH** same-rung siblings (`min/p01/med` per-neuron row correlation, `0` flips `|R|>0.15`) **AND** all `M_child × M_parent` live causal `Parent → Child` edges via the exact 3-matmul live SwiGLU derivative identity (`Sg2A2`, `SguA2`, `Su2A2` — verify `>0.9999` against float64 centered finite-difference).
  - Never apply signed low-rank factorizations (like SVD) to non-negative curvature weights inside SPD solvers (negative entries explode PCG); use strictly non-negative cluster/NMF modes with exact Cholesky, and unit-test every cluster-only math path locally with a tiny dummy `W_lm` before GPU submission.
