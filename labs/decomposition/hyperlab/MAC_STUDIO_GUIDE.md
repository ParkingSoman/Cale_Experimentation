# Mac Studio HyperLab Guide

A straightforward reference for running HyperLab fast and safely on the **Mac Studio (`Apple M5 Max`, 48 GB RAM, 40-core GPU, 18-core CPU)**.

> Every command below uses `~/Cale_Experimentation/...` so it works from **any directory** on your laptop without `No such file or directory` errors.

---

## 1. Quick Start

```bash
# Shortcut (optional, saves typing in your current shell)
CTL=~/Cale_Experimentation/labs/decomposition/hyperlab/studio_ctl.sh

# 1. Check what's running on the Studio
bash "$CTL" daemon status
bash "$CTL" gpu-status

# 2. Restart the warm Studio daemon (picks up new code, 1.1s boot, 0s reload after)
bash "$CTL" daemon stop
bash "$CTL" daemon start

# 3. Run a full locked-pipeline law trial inside the warm daemon (~100s total, 0.04s scoring)
bash "$CTL" law depth_quad --use-daemon
```

---

## 2. How the Studio Pipeline Works

1. **Auto-detected hardware profile (`hardware_profile.py`):** On the 48 GB Studio, HyperLab automatically enables `studio_48g` (`6 GiB` Metal cache, 35B parent kept resident, 4-bit child packing, `B=48` max eval batch, 4 child slots, Lightning MTP enabled). On a 24 GB laptop, it automatically falls back to `laptop_24g`.
2. **Warm daemon (`hyper_daemon.py`):** Keeps the 35B parent, MTP head, and up to 4 child slots warm in RAM over Unix socket `/tmp/cale_hyperlab.sock`. Trials sent with `--use-daemon` skip the 15–20s cold load.
3. **One-time warm caches (`studio_cache.py`):** Pre-built flat `.npy` mmaps (`vault_69babafcc456_hot/` + `studio_cache/`) eliminate ZIP decompression, precompute the exact 7-moment depth-law basis (`0.04s` scoring for all 7 built-in depth laws), and cache 40L `(H_x, U_x)` and sorted teacher activations for coupled OBS.
4. **Unified `B=44` Super-Arena + MTP tail (`hyper_arena.py`, `hyper_mtp.py`):** Runs all 44 verbatim eval tasks (`Micro18 + CB + HT1-6 + V1-V12 + X1-X6`) in one continuous batch with deep shared-prefix caching (`~6s` prefill) and hands off the final `B=1` straggler to Lightning MTP (`~141 tok/s`).
5. **Fast sync (`studio_ctl.sh`):** Auto-picks local LAN (`studio-lan`) and falls back to Tailscale (`studio`), syncing `labs/` code only (never `out/`).

---

## 3. Command Cheat Sheet

| Goal | Command |
|---|---|
| Sync code from laptop → Studio | `bash ~/Cale_Experimentation/labs/decomposition/hyperlab/studio_ctl.sh sync` |
| Start / stop / check warm daemon | `bash ~/Cale_Experimentation/labs/decomposition/hyperlab/studio_ctl.sh daemon {start\|stop\|status\|logs}` |
| Run a neuron law trial (warm daemon) | `bash ~/Cale_Experimentation/labs/decomposition/hyperlab/studio_ctl.sh law <law_name> --use-daemon` |
| Run a neuron law trial (standalone) | `bash ~/Cale_Experimentation/labs/decomposition/hyperlab/studio_ctl.sh law <law_name>` |
| Run any Python script on Studio | `bash ~/Cale_Experimentation/labs/decomposition/hyperlab/studio_ctl.sh run labs/decomposition/.../script.py [args]` |
| Run unified `B=44` eval via daemon | `ssh studio "cd ~/Cale_Experimentation/labs/decomposition && out/fast/env/bin/python -Bu -m hyperlab.cli eval-unified --ckpt <ckpt_dir>"` |
| Manage warm child slots (`0.0s` swap) | `ssh studio "cd ~/Cale_Experimentation/labs/decomposition && out/fast/env/bin/python -Bu -m hyperlab.cli slot {list\|load\|swap\|save\|drop}"` |
| Build / rebuild Studio warm caches | `bash ~/Cale_Experimentation/labs/decomposition/hyperlab/studio_ctl.sh warm-cache` |
| Check GPU wired limit & RAM | `bash ~/Cale_Experimentation/labs/decomposition/hyperlab/studio_ctl.sh gpu-status` |
| Run M5 Max hardware roofline profiler | `bash ~/Cale_Experimentation/labs/decomposition/hyperlab/studio_ctl.sh roofline --skip-obs` |

### Valid Built-In Laws for `law <law_name>`
- Instant `0.04s` scoring (7-moment exact cache): `l2_baseline`, `depth_lin`, `depth_quad`, `depth_gt64`, `depth_log`, `depth_gt192`, `depth_gate`
- Live 35B forward/backward scoring: `gate_tree_closure`

---

## 4. Expected Timings (Sanity Check)

If a run is much slower than this, something is wrong (usually another GPU job contending for RAM):

| Step | Expected Time on Studio |
|---|---|
| Daemon boot (once) | `~1.1s` |
| Law scoring (any of the 7 depth laws) | `~0.04s` |
| 40L Coupled OBS build (`R2`, `40,859` tok) | `~45s` (`~1.15s/layer`) |
| Full 44-task verbatim eval (`Micro18+CB+HT+V12+X6`) | `~55–65s` (`~6s` prefill + `~50–60s` decode) |
| Full `neuron_law_lab` trial via warm daemon | `~100–110s` |
| One-time `warm-cache` rebuild (only needed if vault changes) | `~60s` |

---

## 5. Rules of Thumb for Scripts & Agents

- **Check for active GPU jobs first:** Before starting a heavy run, check `ssh studio "ps aux | grep python | grep -v grep"`. Two simultaneous 35B+6B processes will cross the 43 GB wired GPU limit and either swap or OOM.
- **Never hardcode laptop memory brakes:** In any new script, call `apply_metal_profile()` from `hyperlab.hardware_profile` instead of `mx.set_cache_limit(64 << 20)`, and use `maybe_clear_cache()` instead of mid-loop `mx.clear_cache()`. Only use `maybe_clear_cache(force=True)` at major phase boundaries (e.g., between a 40L build and a `B=44` eval).
- **Keep Lightning MTP working on custom MLPs:** If you install a `HyperSinkMLPBlock` onto `net.layers[li].mlp`, wrap it in `MTPCompatMLP(blk)` (from `hyperlab.hyper_moe`). Raw `.switch_mlp` attributes trigger oMLX's speculative verifier hijack.
- **Test side-by-side without disrupting the main daemon:** Pass `--sock /tmp/cale_hyperlab_v2.sock` to `hyperlab.cli` or `neuron_law_lab.py --use-daemon` to spin up an isolated test daemon without stopping `/tmp/cale_hyperlab.sock`.
- **When to rebuild `studio_cache`:** Only if `vault_69babafcc456` or `rec_cache_v1` changes. Cache keys automatically hash `(vault, max_tokens, hess_mode, a_hess, damp_x, rec_cache mtime)`.
- **Escape hatches (for A/B debugging):** `neuron_law_lab.py` accepts `--no-studio-cache`, `--no-unified-arena`, and `--no-mtp`. Environment overrides: `HYPERLAB_PROFILE=studio|laptop`, `HYPERLAB_CACHE_LIMIT_MB=<int>`, `HYPERLAB_CHILD_BITS=4|6`.
