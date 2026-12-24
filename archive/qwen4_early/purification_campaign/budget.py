"""Local monitor, stop only the owned runtime, including on lost telemetry."""

import json
import re
import subprocess
import time
from pathlib import Path

SESSION = "cale_recover_1216"
OUT = Path(__file__).resolve().parent / "out"


def read():
    r = subprocess.check_output(["colab", "usage"], text=True, timeout=20)
    return [
        float(re.search(key + r":\s*([0-9.]+)", r).group(1))
        for key in ["Current balance", "Usage rate", "Active assignments"]
    ]


def stop():
    for attempt in range(3):
        try:
            subprocess.run(["colab", "stop", "-s", SESSION], timeout=45, check=True)
            return
        except subprocess.SubprocessError:
            if attempt == 2:
                raise
            time.sleep(5)


def monitor():
    failures = 0
    started = time.monotonic()
    max_rate = 0.0
    while True:
        if (OUT / "released").exists():
            return
        try:
            balance, rate, active = read()
            if not active or not rate:
                raise ValueError("No live rate")
            now = time.time()
            ledger = OUT / "usage.jsonl"
            with ledger.open("a") as f:
                print(
                    json.dumps(dict(at=now, balance=balance, rate=rate, active=active)),
                    file=f,
                )
            phase = (
                (OUT / "phase").read_text().strip()
                if (OUT / "phase").exists()
                else "restore"
            )
            limit = {"restore": 15, "atlas": 40, "trials": 95, "confirm": 120}[phase]
            max_rate = max(max_rate, rate)
            estimated = max_rate * (time.monotonic() - started + 150) / 3600
            if max(estimated, 240.32 - balance) + rate * 150 / 3600 >= limit:
                print("Stopping at phase reserve", phase, balance, flush=True)
                break
            failures = 0
        except Exception as e:
            print(e, flush=True)
            failures += 1
            if failures >= 3:
                break
        if (OUT / "released").exists():
            return
        time.sleep(20)
    stop()


if __name__ == "__main__":
    monitor()
