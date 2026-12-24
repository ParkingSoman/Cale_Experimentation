"""Conservative admission checks for a shared Apple Silicon host."""

import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

GIB = 1 << 30


def guard(need=0, path=Path(__file__).parent, reserve=1.125 * GIB):
    free = shutil.disk_usage(path).free
    if free < need + reserve:
        raise RuntimeError(
            f"Need {need / GIB:.2f} GiB plus {reserve / GIB:.2f} GiB headroom, {free / GIB:.2f} GiB available"
        )
    if sys.platform != "darwin":
        return
    pressure = int(
        subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"])
    )
    if pressure == 2:
        import time

        mx = sys.modules.get("mlx.core")
        if mx is not None:
            mx.clear_cache()
        # A resident model can itself cause a warning on a 24 GB Mac.
        # Keep the separate process check and refuse critical pressure.
        if mx is not None and mx.get_active_memory() > 5 * GIB:
            vm = subprocess.check_output(["vm_stat"], text=True)
            page = int(re.search(r"page size of (\d+)", vm)[1])
            available = (
                sum(
                    int(re.search("^" + k + r":\s+(\d+)", vm, re.M)[1])
                    for k in ("Pages free", "File-backed pages")
                )
                * page
            )
            if available > 1.5 * GIB:
                pressure = 1
        for _ in range(6 if pressure == 2 else 0):
            time.sleep(2)
            pressure = int(
                subprocess.check_output(
                    ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]
                )
            )
            if pressure != 2:
                break
    if pressure > 1:
        raise RuntimeError("Yielding to host memory pressure")
    rows = subprocess.check_output(["ps", "-axo", "pid=,rss=,command="], text=True)
    for row in rows.splitlines():
        parts = row.strip().split(None, 2)
        if len(parts) != 3 or int(parts[0]) == os.getpid():
            continue
        command = parts[2].lower()
        if any(
            x in command for x in ("python", "mlx_lm", "llama-server", "ollama runner")
        ):
            if int(parts[1]) > 1300000 or (
                any(
                    x in command
                    for x in (
                        "local_purify_and_forge_m5.py",
                        "m5_control.py",
                        "stream_m5.py",
                        "metric_pullback_audit.py",
                        "eval_rcm_m5.py",
                        "real_world_gauntlet.py",
                        "friday_core/forge.py",
                    )
                )
                and int(parts[1]) > 40000
            ):
                raise RuntimeError(
                    f"Yielding to local job {parts[0]} ({int(parts[1]) / 1048576:.2f} GiB RSS)"
                )


if __name__ == "__main__":
    guard()
    print("M5 admission checks passed")


def admit():
    import time

    for i in range(120):
        try:
            guard()
            return
        except RuntimeError as e:
            if i % 12 == 0:
                print(e, flush=True)
            time.sleep(10)
    guard()
