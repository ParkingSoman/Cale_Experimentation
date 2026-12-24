#!/bin/bash
# Run only inside a new dedicated Colab runtime.
set -eu
cd "$(dirname "$0")"
export HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false
export QWEN_CACHE="$PWD/cache"
mkdir -p "$QWEN_CACHE" out/weights
python3 -m pip install -q transformers==5.27.0 safetensors einops huggingface_hub hf_transfer tiktoken blobfile flash-linear-attention
python3 -u - <<'PY'
from huggingface_hub import snapshot_download
import os
snapshot_download("Qwen/Qwen4-35B-A3B",local_dir=os.environ["QWEN_CACHE"],
                  allow_patterns=["model-*.safetensors","model.safetensors.index.json","*.json","tokenizer-compat/tokenizer.json","tiktoken.model","tokenization_qwen4.py","encoding_qwen4.py"])
PY
mkdir -p ple
for file in cache/model-0000{1..9}-of-00033.safetensors cache/model-00010-of-00033.safetensors; do
    test -f "$file"
    ln -s "../$file" "ple/${file##*/}"
done
export PATHWAYS_ROOT="$PWD" QWEN_LAB="$PWD"
nice -n 12 python3 -u extract.py
python3 - <<'PY'
from common import OUT,load
previous=load(OUT/"attested/audit.json")
if load(OUT/"weights/source.json")!=previous["source"]:
    raise ValueError("Pristine source hashes changed")
for name,receipt in previous["receipts"].items():
    new=load(OUT/"weights"/(name+".receipt.json"))
    if new["checkpoint"]!=receipt["checkpoint"]:
        raise ValueError(f"Weight identity changed {name}")
print("Verified four byte-identical checkpoints")
PY
