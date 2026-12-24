"""Distinguish a stable MLX resident footprint from active pressure or competing jobs."""

import os
import re
import shutil
import subprocess
import time
import runtime

original = runtime.guard


def state():
    vm = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", vm)[1])

    def count(k):
        return int(re.search("^" + k + r":\s+(\d+)", vm, re.M)[1]) * page

    return (
        count("Pages free") + count("File-backed pages"),
        count("Swapouts"),
        count("Pageouts"),
    )


def pressure():
    return int(
        subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"])
    )


def check():
    import mlx.core as mx

    if mx.get_active_memory() < 10 << 30 or pressure() != 2:
        return original()
    mx.clear_cache()
    free, swap, page = state()
    if free > 1.5 * (1 << 30) or free < 1 << 30:
        return original()
    time.sleep(0.35)
    now, sw, pg = state()
    if min(free, now) < 1 << 30 or sw != swap or pg != page or pressure() != 2:
        return original()
    if shutil.disk_usage(runtime.OUT).free < 2 << 30:
        return original()
    for line in subprocess.check_output(
        ["ps", "-axo", "pid=,rss=,command="], text=True
    ).splitlines():
        v = line.split(None, 2)
        if len(v) != 3 or int(v[0]) == os.getpid():
            continue
        if int(v[1]) > 1300000 or (
            int(v[1]) > 40000
            and any(
                k in v[2].lower()
                for k in ("python", "mlx_lm", "llama-server", "ollama runner")
            )
        ):
            return original()


def install():
    import native_routes
    import native_probe
    import gauntlet

    for mod in [runtime, native_routes, native_probe, gauntlet]:
        mod.guard = check
