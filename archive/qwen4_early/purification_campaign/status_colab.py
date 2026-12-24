import subprocess
from pathlib import Path

print(
    subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv"],
        text=True,
    )
)
for log in sorted(Path("/content").glob("recovery*.log")):
    print(log, log.read_text(errors="replace")[-850:])
for fn in Path("/content/us_out").glob("*"):
    print(fn.name, fn.stat().st_size)
