"""Run the first four-skill screen, reusing verified measurements on retry."""

import argparse
from pathlib import Path
import subprocess
import sys
import time
from lab import HERE, OUT, save, load
from resources import admit


def wait_for_local_jobs():
    # A resident Mac model can drop below the RSS gate when its pages are compressed.
    # The outer lab's evaluation process may also relaunch between cases.
    for i in range(180):
        rows = subprocess.check_output(
            ["ps", "-axo", "pid=,command="], text=True
        ).splitlines()
        busy = [
            row.split(None, 1)[0]
            for row in rows
            if any(
                s in row
                for s in (
                    "evaluate.py weights/",
                    "battery.py weights/",
                    "friday_core/forge.py",
                )
            )
            and "python" in row.lower()
        ]
        if not busy:
            admit()
            return
        if i % 12 == 0:
            print("Waiting for local research worker", busy, flush=True)
        time.sleep(10)
    raise RuntimeError("Local research worker still active")


def execute(*args):
    """Release Metal allocations between stages. Retry only on host admission failures."""
    for attempt in range(5):
        wait_for_local_jobs()
        cmd = [sys.executable, "-B", "-u", *map(str, args)]
        print("Running", *cmd, flush=True)
        with subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE
        ) as proc:
            last = ""
            for line in proc.stdout:
                print(line, end="", flush=True)
                if line.strip():
                    last = line.strip()
        if proc.returncode == 0 and Path(last).exists():
            return Path(last).resolve()
        if not any(k in last for k in ("Yielding to", "Local memory pressure")):
            raise RuntimeError(last)
        time.sleep(10)
    raise RuntimeError("Local jobs still active. Rerun to resume.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--cap", type=int, default=10)
    parser.add_argument("--width", type=int, default=1984)
    args = parser.parse_args()
    parent = args.parent or execute("cli.py", "provisional")
    if load(parent)["precision"] != "nf4":
        raise ValueError("pilot.py is for the local quantized model")
    fit = execute("cli.py", "steer-fit", parent, "-n", 4)
    atlas = execute("cli.py", "steer-basis", fit)
    result = execute("screen.py", fit, atlas, "--cap", args.cap, "--width", args.width)
    save(
        OUT / "latest-screen.json",
        dict(parent=str(parent), fit=str(fit), atlas=str(atlas), screen=str(result)),
    )


if __name__ == "__main__":
    main()
