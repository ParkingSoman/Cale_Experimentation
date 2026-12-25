#!/usr/bin/env bash
# Exact reproduction script for the 6B Programmable Specialist Cartridges (5.97B, 87.5% routed deleted).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${HYPERLAB_PYTHON:-$REPO_ROOT/labs/decomposition/out/fast/env/bin/python}"
cd "$REPO_ROOT/labs/decomposition"

echo "=== Step 1: Pure-CPU unit tests & zero-overlap audit ==="
HYPERLAB_CPU_ONLY=1 python3 -m unittest hyperlab.smorgasbord.test_smorgasbord -v
HYPERLAB_CPU_ONLY=1 python3 -m hyperlab.smorgasbord.run audit

if [[ "${1:-}" == "--cpu-only" ]]; then
  echo "CPU tests + zero-overlap audit passed. Re-run without --cpu-only on Apple Silicon to carve & eval."
  exit 0
fi

echo "=== Step 2: Carve & evaluate 6B specialists, 1-trace Math, Math+Python, and Math G_pull ==="
"$PY" -Bu -m hyperlab.smorgasbord.batch_runner hyperlab/smorgasbord/specs/wave2a_6b.json --timeout 295
"$PY" -Bu -m hyperlab.smorgasbord.batch_runner hyperlab/smorgasbord/specs/wave2b_6b.json --timeout 295
"$PY" -Bu -m hyperlab.smorgasbord.batch_runner hyperlab/smorgasbord/specs/wave2c_6b.json --timeout 295
"$PY" -Bu -m hyperlab.smorgasbord.batch_runner hyperlab/smorgasbord/specs/wave4a_trace_scaling.json --timeout 295
"$PY" -Bu -m hyperlab.smorgasbord.batch_runner hyperlab/smorgasbord/specs/wave5_algebra.json --timeout 295
"$PY" -Bu -m hyperlab.smorgasbord.math_gpull_experiment

echo "=== Step 3: Regenerate strictly audited SUMMARY.md & interactive smorgasbord.html ==="
HYPERLAB_CPU_ONLY=1 python3 -m hyperlab.smorgasbord.atlas_viewer
