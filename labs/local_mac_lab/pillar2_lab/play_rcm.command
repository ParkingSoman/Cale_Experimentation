#!/bin/bash
# One-click macOS launcher for the Apple M5 RCM Playground
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$SCRIPT_DIR/rcm_playground.py" --port 47840 --open "$@"
