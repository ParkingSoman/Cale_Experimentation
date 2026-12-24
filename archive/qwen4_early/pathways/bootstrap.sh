#!/bin/bash
set -euo pipefail
cd /content/pathways
nvidia-smi --query-gpu=name,memory.free --format=csv
df -h /content
python3 -m pip install -q 'transformers==5.27.0' safetensors einops huggingface_hub hf_transfer tiktoken blobfile datasets flash-linear-attention
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
python3 -u - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
import time, json, hashlib
cache=Path('/content/cache/qwen4_35b_a3b')
ref=json.loads(Path('out/provenance.json').read_text())
revs=set(ref['shard_revisions'].values())
assert len(revs)==1
rev=revs.pop()
for i in range(3):
    try:
        snapshot_download("Qwen/Qwen4-35B-A3B",revision=rev,local_dir=cache,max_workers=6,
                          allow_patterns=["*.safetensors","*.json","tokenization_qwen4.py","encoding_qwen4.py","tiktoken.model","tokenizer-compat/*"])
        break
    except Exception:
        if i==2: raise
        time.sleep(10)
for name,digest in ref['files'].items():
    if name.startswith(str(cache)):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
for shard in ref["shard_revisions"]:
    assert (cache/shard).is_file()
print("Pinned revision ready", rev)
PY
