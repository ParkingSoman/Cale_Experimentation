#!/usr/bin/env bash
# Exact reproduction script for the 2.961B pure-BF16 Reasoning Core (`U17D_1_Raw32K`, 36L, PLE=OFF).
# Extraction runs on a CUDA GPU (H100/Blackwell); cold standalone verification runs natively on Apple Silicon.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT="${U17D_CKPT:-$REPO_ROOT/labs/local_mac_lab/pillar2_lab/out/ckpts/u17d_1_36l_raw32k_milestone1_sub3b_bf16.safetensors}"
TOK_DIR="${U17D_TOK_DIR:-$REPO_ROOT/labs/local_mac_lab/kit_v2}"

if [[ "${1:-}" == "--build-gpu" ]]; then
  echo "=== Building U17D_1_Raw32K (2.961B, 36L, pure BF16, zero SGD) on CUDA GPU ==="
  cd "$REPO_ROOT/labs/unified_smooth_lab"
  python3 exp_u17d_onpol_hc_sub3b_and_24l_untouched_attn_sub1p8b_bf16.py
  exit 0
fi

echo "=== Cold-verifying U17D_1_Raw32K standalone BF16 checkpoint on Apple Silicon / PyTorch ==="
if [[ ! -f "$CKPT" ]]; then
  echo "Checkpoint not found at $CKPT."
  echo "Download it first via: hf download parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16 --local-dir qwen4-3b-core"
  echo "Then re-run with: U17D_CKPT=qwen4-3b-core/u17d_1_36l_raw32k_milestone1_sub3b_bf16.safetensors bash $0"
  exit 1
fi

cd "$REPO_ROOT/labs/local_mac_lab"
python3 verify_cold_standalone_rcm.py \
  --ckpt "$CKPT" \
  --tok_dir "$TOK_DIR" \
  --out_json /tmp/u17d_cold_verify.json
