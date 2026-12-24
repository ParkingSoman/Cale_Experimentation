"""Colab kernel entrypoint for the isolated recovery VM."""

import subprocess
import pathlib

root = pathlib.Path("/content")
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
    text=True,
).strip()
print(gpu)
assert ("H100" in gpu or "RTX PRO 6000 Blackwell" in gpu) and int(
    gpu.split(",")[-1]
) > 76000
subprocess.run(["tar", "xzf", "/content/lab.tar.gz", "-C", "/content"], check=True)
cmd = """set -eu
cd /content
cp -rn us_workspace/. frozen/
mkdir -p us_out
bash pathways/bootstrap.sh
export OMP_NUM_THREADS=6
python3 -u purification_campaign/restore.py
sha256sum us_out/*oracle_spec.pt
touch us_out/READY
"""
assert not (root / "recovery.log").exists()
with open(root / "recovery.log", "w") as log:
    job = subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print("Recovery PID", job.pid)
