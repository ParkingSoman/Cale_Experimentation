#!/usr/bin/env python3
"""Lightweight Colab GPU anti-idle keepalive daemon.

Sends a tiny 0.3s `print('keepalive')` ping every `--interval` seconds (default 240s)
whenever `run_colab_us.py` is NOT currently active, preventing Colab from reclaiming
the GPU during long blind-loop thinking/coding phases without touching VRAM.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

COLAB_BIN = Path.home() / ".local" / "bin" / "colab"


def _run_colab_us_active() -> bool:
    res = subprocess.run(["pgrep", "-f", "run_colab_us.py|warm_a100.py"], capture_output=True)
    return res.returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=str, default="qwen4_g4")
    ap.add_argument("--interval", type=int, default=240)
    args = ap.parse_args()
    colab = str(COLAB_BIN) if COLAB_BIN.exists() else "colab"
    print(f"[keepalive] Watching session={args.session} every {args.interval}s", flush=True)
    first_tick = True
    while True:
        if not first_tick:
            time.sleep(args.interval)
        first_tick = False
        if _run_colab_us_active():
            print(f"[keepalive] {time.strftime('%H:%M:%S')} run_colab_us active — skipping ping", flush=True)
            continue
        try:
            r = subprocess.run(
                [colab, "exec", "-s", args.session, "--timeout", "30"],
                input="print('keepalive_ok')\n",
                capture_output=True, text=True, timeout=45,
            )
            ok = (r.returncode == 0 and "keepalive_ok" in (r.stdout or ""))
            print(f"[keepalive] {time.strftime('%H:%M:%S')} ping ok={ok} rc={r.returncode}", flush=True)
        except Exception as e:
            print(f"[keepalive] {time.strftime('%H:%M:%S')} ping err={e}", flush=True)


if __name__ == "__main__":
    main()
