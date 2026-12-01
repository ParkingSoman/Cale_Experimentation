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

## 5. Co-Adapted Reading + Writing Solver Hygiene
1. Always include the kept-drift cancellation term when re-solving outgoing writes after surviving reads move: `target = W2_D @ aD_orig - W2_K @ (aK_new - aK_orig)`.
2. Never subtract different-sample Gram matrices (`G_master + (G_probe_new - G_probe_orig)` creates negative eigenvalues and explodes multi-round solves); use strictly-PSD residual updates or direct coupled solves (`J^T J` CG / direct joint L-BFGS).
3. For single-layer co-adapted solves, match the layer's full output **right after the next one-way valve** rather than compressing through the frozen classifier head (`25×` denser spatial constraints per probe, zero class-head bias), and audit finite probe count (`N` vs. free surviving parameters on light cuts like `n11`/`n64`) before diagnosing a solver flaw.
4. Flatten per-child `3×3` basis contractions into 2D BLAS matmuls `(512, nD*9) @ (nD*9, nK*9)` instead of 5D `einsum`, and include `n11` + `nK`-scaled ridge strictly on `held`.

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
