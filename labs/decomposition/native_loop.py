"""Supervise one native worker within the approved window. Resume completed cases safely."""

import fcntl
import subprocess
import sys
import time
from fast import BASE
from runtime import load, save, OUT, HERE


def main():
    with (BASE / "supervisor.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        end = load(OUT / "window.json")["end"]
        failures = 0
        while time.time() < end:
            job = "native_baseline.py"
            if (BASE / "reference/counts.json").exists():
                job = "native_search.py"
                if not (HERE / job).exists():
                    save(
                        BASE / "status.json",
                        dict(phase="reference complete", time=time.time()),
                    )
                    return
            with (BASE / "worker.log").open("a") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-Bu", str(HERE / job)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                save(
                    BASE / "status.json",
                    dict(phase=job, pid=proc.pid, start=time.time(), end=end),
                )
                while proc.poll() is None:
                    if time.time() >= end:
                        proc.terminate()
                        proc.wait()
                        break
                    time.sleep(10)
            if time.time() >= end:
                break
            if not proc.returncode:
                failures = 0
                if job == "native_search.py":
                    break
                continue
            tail = (BASE / "worker.log").read_text()[-600:]
            if "Yielding to" in tail or "GiB headroom" in tail:
                save(
                    BASE / "status.json",
                    dict(phase="resource pause", time=time.time(), end=end),
                )
                time.sleep(60)
                continue
            failures += 1
            if failures >= 3:
                save(
                    BASE / "status.json",
                    dict(phase="worker error", error=tail, time=time.time()),
                )
                raise RuntimeError(tail)
            time.sleep(20)
        save(BASE / "status.json", dict(phase="finished", time=time.time(), end=end))


if __name__ == "__main__":
    main()
