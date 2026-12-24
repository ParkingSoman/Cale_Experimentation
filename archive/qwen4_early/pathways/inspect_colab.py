"""Read-only inventory. Run using colab exec -s qwen4_g4 -f inspect_colab.py."""

import subprocess as _pathways_subprocess

print(
    _pathways_subprocess.getoutput("""
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
df -h /content
ls -lat /content | head -34
ls -lt /content/us_out | head -22
find /content -name 'model-00001*.safetensors' -o -iname '*ngram*' | head
""")
)
