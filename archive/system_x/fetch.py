"""Download one immutable Granite snapshot, with no duplicate weight cache."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GIB = 1 << 30
REVISIONS = {
    "1": "0da7a48b0276d500ce5922fd2b33944091fc6c09",
    "3": "a02780686e08a03fe0d2679a293b5c74a90efa89",
}
DATASETS = {
    "wiki": (
        ROOT.parent / "tree/data/wikitext2_train.txt",
        "2e07fe932e1b0d9384b9bb821c9ad5567cdb89b62399b8f55415b0d82c6a15a7",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet",
    ),
    "gsm": (
        ROOT.parent / "qwen4_35b_lab/friday_core/datasets/gsm8k.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
    ),
}


def dataset(key, download=False):
    source, digest, url = DATASETS[key]
    local = ROOT / "weights" / source.name
    for path in (source, local):
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            return path
    if not download:
        raise ValueError(f"Missing {key} dataset. Run fetch.py first.")
    data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
    if key == "wiki":
        import io

        import pyarrow.parquet as pq

        data = "\n".join(
            filter(bool, pq.read_table(io.BytesIO(data))["text"].to_pylist())
        ).encode()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected {key} revision")
    local.write_bytes(data)
    return local


def guard(required=0):
    for attempt in range(61):
        try:
            return _check(required)
        except RuntimeError as exc:
            if attempt == 60 or required > 0:
                raise
            if attempt % 6 == 0:
                print("Pausing for another job:", exc, flush=True)
            time.sleep(5)


def _check(required):
    free = shutil.disk_usage(ROOT).free
    if free < required + 2 * GIB:
        raise RuntimeError(
            f"Insufficient disk: {free / GIB:.2f} GiB free, need {required / GIB:.2f} + 2 GiB"
        )
    if sys.platform == "darwin":
        pressure = subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]
        )
        if int(pressure) != 1:
            raise RuntimeError("Memory pressure elevated, resume once normal")


def fetch(size, metadata_only=False):
    repo = {"1": "granite-3.1-1b-a400m-instruct", "3": "granite-3.1-3b-a800m-instruct"}[
        size
    ]
    dest = ROOT / "weights" / size
    dest.mkdir(exist_ok=True, parents=True)
    base = "https://huggingface.co/"
    name = "ibm-granite/" + repo
    pin = dest / "snapshot.json"
    frozen = ROOT / "pins" / f"granite-{size}.json"
    if not pin.exists():
        shutil.copyfile(frozen, pin)
    m = json.loads(pin.read_text())
    if (
        m != json.loads(frozen.read_text())
        or m["revision"] != REVISIONS[size]
        or m["repo"] != name
    ):
        raise ValueError("Unexpected model")
    print(m["repo"], m["revision"], flush=True)
    if metadata_only:
        m["files"] = {
            k: f for k, f in m["files"].items() if not k.endswith(".safetensors")
        }
    guard(
        sum(
            max(f["size"] - (dest / k).stat().st_size, 0)
            if (dest / k).exists()
            else f["size"]
            for k, f in m["files"].items()
        )
    )
    for k, f in sorted(m["files"].items(), key=lambda z: z[1]["size"]):
        path = dest / k
        if not path.exists() or path.stat().st_size != f["size"]:
            print(k, f["size"], flush=True)
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "4",
                    "-C",
                    "-",
                    "-o",
                    str(path),
                    base + name + "/resolve/" + m["revision"] + "/" + k,
                ],
                check=True,
            )
        assert path.stat().st_size == f["size"], k
        with path.open("rb") as fd:
            if "lfs" in f:
                assert (
                    hashlib.file_digest(fd, "sha256").hexdigest() == f["lfs"]["sha256"]
                ), k
            else:
                assert (
                    hashlib.sha1(b"blob %d\0" % f["size"] + fd.read()).hexdigest()
                    == f["blobId"]
                ), k
    for key in DATASETS:
        dataset(key, download=True)
    print("Verified requested files", flush=True)


def stream_weights(meta):
    """Read verified contiguous BF16 safetensors into unified memory one tensor at a time."""
    import math
    import struct

    import mlx.core as mx
    import numpy as np

    weights = {}
    for name, info in meta["files"].items():
        if not name.endswith(".safetensors"):
            continue
        url = f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}/{name}"
        print("Streaming", name, flush=True)
        guard()
        sha = hashlib.sha256()
        with subprocess.Popen(
            ["curl", "-fsSL", "--speed-limit", "16384", "--speed-time", "90", url],
            stdout=subprocess.PIPE,
        ) as proc:

            def read(n):
                data = proc.stdout.read(n)
                if len(data) != n:
                    raise EOFError(name)
                sha.update(data)
                return data

            (n,) = struct.unpack("<Q", read(8))
            if n > 10**7:
                raise ValueError("header")
            head = json.loads(read(n))
            head.pop("__metadata__", None)
            pos = 0
            for k, t in sorted(head.items(), key=lambda e: e[1]["data_offsets"][0]):
                start, end = t["data_offsets"]
                if (
                    start != pos
                    or t["dtype"] != "BF16"
                    or k in weights
                    or end - start != math.prod(t["shape"]) * 2
                    or not 0 < end - start < 512 << 20
                ):
                    raise ValueError((k, t))
                if start // (512 << 20) != end // (512 << 20):
                    print(
                        "Verified layout through",
                        round(start / 1e9, 2),
                        "GB",
                        flush=True,
                    )
                    guard()
                buf = read(end - start)
                weights[k] = (
                    mx.array(np.frombuffer(buf, dtype=np.uint16))
                    .view(mx.bfloat16)
                    .reshape(t["shape"])
                )
                mx.eval(weights[k])
                pos = end
            if (
                proc.stdout.read(1)
                or proc.wait()
                or pos + n + 8 != info["size"]
                or sha.hexdigest() != info["lfs"]["sha256"]
            ):
                raise ValueError("Weight integrity error")
    return weights


if __name__ == "__main__":
    fetch(sys.argv[1], "--metadata" in sys.argv)
