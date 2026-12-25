#!/usr/bin/env bash
# Exact reproduction script for the 5.90B Qwen4 Reasoning Core (`R2_FullH_a05`, MLX).
# Run from the repository root on Apple Silicon (M-series Mac with 24-48 GB unified RAM)
# after setting up the HyperLab MLX environment under `labs/decomposition/out/fast/env`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${HYPERLAB_PYTHON:-$REPO_ROOT/labs/decomposition/out/fast/env/bin/python}"
cd "$REPO_ROOT/labs/decomposition"

echo "=== Step 1: Pure-CPU verification (no GPU / no 35B parent required) ==="
HYPERLAB_CPU_ONLY=1 python3 hyperlab/test_hyperlab_cpu.py
HYPERLAB_CPU_ONLY=1 python3 hyperlab/export_standalone_6b.py --self-test

if [[ "${1:-}" == "--cpu-only" ]]; then
  echo "CPU self-tests passed. Re-run without --cpu-only on Apple Silicon with 35B parent cached to build & export."
  exit 0
fi

echo "=== Step 2: Build 5.90B R2_FullH_a05 zero-SGD checkpoint (MLX) ==="
"$PY" -Bu hyperlab/m5_recovery_dagger_lab.py --arm r2_fullh_a05

echo "=== Step 3: Export standalone MLX bundle (4-bit MoE + SSD-mmap PLE) ==="
"$PY" -Bu hyperlab/export_standalone_6b.py \
  --ckpt core_6b_recovery_r2_fullh_a05 \
  --bits 4 \
  --out-dir "$REPO_ROOT/labs/decomposition/out/standalone_release/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX"
