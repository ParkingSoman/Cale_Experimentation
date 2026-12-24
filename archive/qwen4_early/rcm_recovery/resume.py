"""Resume interrupted cold runs only after the shared M5 has headroom again."""

import subprocess
import sys
import time
from common import OUT, ROOT, P2, LAB, load
from measure import cases
from resources import admit

RUNS = {
    "aimer_256x16_m5": OUT / "weights/aimer_256x16.safetensors",
    "u17d": P2 / "out/ckpts/u17d_1_36l_raw32k_milestone1_sub3b_bf16.safetensors",
    "friday": LAB / "friday_ship_track/ckpts/friday_purified_sub3b_bf16.safetensors",
}


def main():
    runs = []
    for name, model in RUNS.items():
        path = OUT / f"{name}.json"
        runs.append(
            (
                path,
                [str(ROOT / "measure.py"), str(model), str(path)],
                {c["id"] for c in cases()},
            )
        )
    if "--controls" in sys.argv:
        for label in ("base", "shared", "vocab", "shared_vocab"):
            runs.append(
                (
                    OUT / "graded" / f"m5_{label}.json",
                    [str(ROOT / "mac_controls.py"), label],
                    {c["id"] for c in cases() if c["kind"] in ("probe", "trivia")},
                )
            )
    for path, args, expected in runs:
        for attempt in range(10):
            if path.exists() and set(load(path)["rows"]) == expected:
                break
            admit()
            job = subprocess.run(
                [sys.executable, "-B", *args],
                stderr=subprocess.PIPE,
                text=True,
            )
            if job.returncode == 0:
                break
            if not any(x in job.stderr for x in ("Yielding to ", "GiB headroom")):
                raise RuntimeError(job.stderr)
            print(job.stderr.splitlines()[-1], flush=True)
            time.sleep(10)
        else:
            raise RuntimeError("M5 still shared after repeated attempts")


if __name__ == "__main__":
    main()
