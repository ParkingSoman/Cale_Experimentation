"""Capture pre-question heads in small resumable chunks. Yield to other local model runs."""

import os
import re
import subprocess
import time
import threading
from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
from cases import KANT_AXES, make
from kant_capture import (
    HERE,
    OUT,
    inputs,
    digest,
    open_teacher,
    check_identity,
    save_json,
)
from head_probe import forward

ROOT = OUT / "philosophy_v1"
SLOTS = (-3, -2, -1, 0)


def busy():
    proc = subprocess.run(
        [
            "pgrep",
            "-if",
            r"python[^ ]* .*(head_|[Kk]ant|qwen4|[Ss]teer|quick_bridge|philosophy/|collect[.]py|explore[.]py)",
        ],
        text=True,
        capture_output=True,
    )
    if proc.returncode not in (0, 1):
        raise RuntimeError("Cannot verify exclusive use")
    return any(int(i) != os.getpid() for i in proc.stdout.split())


def resident():
    for i in range(150):
        vm = subprocess.check_output(["vm_stat"], text=True)
        if int(re.search(r"Pages wired down:\s+(\d+)", vm)[1]) < 400000 and not busy():
            break
        if i % 15 == 0:
            print("Waiting for resident model slot", flush=True)
        time.sleep(2)
    else:
        raise SystemExit("Model in use")

    def guard():
        while True:
            time.sleep(0.75)
            if busy():
                print("Yielding memory to other experiment", flush=True)
                os._exit(75)

    threading.Thread(target=guard, daemon=True).start()
    eng = open_teacher()
    check_identity(eng)
    return eng


def observe(eng, rows):
    import mlx.core as mx

    sizes = np.array([len(ids) for ids, _ in rows])
    order = np.argsort(sizes, kind="stable")
    pos = np.array([p for _, p in rows]) + sizes.max() - sizes
    j = mx.array((pos[order, None] + SLOTS).astype(np.int32))
    bi = mx.arange(len(rows))[:, None]
    heads = []

    def capture(idx, z, n):
        assert idx == len(heads)
        heads.append(z[bi, j].astype(mx.float16))
        return z

    m = forward(eng, rows, capture)
    assert len(heads) == 40
    return np.asarray(mx.stack(heads, axis=2))[np.argsort(order)], m


def collect(eng):
    ROOT.mkdir(exist_ok=True)
    manifest = dict(
        source={
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("cases.py"),
                HERE / "head_probe.py",
                HERE / "kant_capture.py",
            ]
        },
        checkpoint=digest(OUT / "checkpoint.json"),
        batch=4,
        positions=list(SLOTS),
    )
    path = ROOT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Changed source")
    save_json(path, manifest)
    for axis in KANT_AXES[::-1]:
        for split in ("train", "dev"):
            ps = make(axis, split)
            rows = inputs(eng, ps)
            save_json(ROOT / f"{axis}_{split}.json", [asdict(p) for p in ps])
            # Prefix through the operation is identical under the two questions.
            for j in range(0, len(rows), 4):
                for k in (j, j + 1):
                    a, e = rows[k]
                    b, f = rows[k + 2]
                    assert a[: e + 1] == b[: f + 1]
            rows = [
                (ids[: end + 1], end) for k, (ids, end) in enumerate(rows) if k % 4 < 2
            ]
            for start in range(0, len(rows), 32):
                path = ROOT / f"{axis}_{split}_{start}.npy"
                if path.exists():
                    continue
                records = [
                    observe(eng, rows[j : j + 4])[0]
                    for j in range(start, start + 32, 4)
                ]
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, np.concatenate(records))
                tmp.replace(path)
                print(axis, split, start + 32, flush=True)
                del records


if __name__ == "__main__":
    collect(resident())
