#!/usr/bin/env bash
# Exact reproduction script for the 99.5% & 99.9% routed-deleted Micro-Jev classifiers (MLX).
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

echo "=== Step 2: Score prompt+decision tokens & build Micro-Jev cartridges + controls ==="
"$PY" -Bu -m hyperlab.smorgasbord.run score jev_shell,jev_router,jev_legal,jev_bug,jev_entail --k 20 --include-prompt --tag-suffix _full
"$PY" -Bu -m hyperlab.smorgasbord.batch_runner hyperlab/smorgasbord/specs/wave1b_jev_v2.json --timeout 295

echo "=== Step 3: Regenerate strictly audited SUMMARY.md & smorgasbord.html ==="
HYPERLAB_CPU_ONLY=1 python3 -m hyperlab.smorgasbord.atlas_viewer
