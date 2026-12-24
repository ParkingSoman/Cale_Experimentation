"""Bounded-memory download of split -b 96M -d -a 3 outputs with resumable append."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from common import OUT, load, checkpoint

BASE = "/content/rcm_recovery_01a280d5/out"
NAME = "aimer_256x16"
SIZE = 96 * 1024**2


def download(remote, local, size=None):
    for i in range(4):
        try:
            subprocess.run(
                [
                    "colab",
                    "download",
                    "-s",
                    "qwen4_g4",
                    BASE + "/" + remote,
                    str(local),
                ],
                check=True,
                timeout=180,
                stdout=subprocess.DEVNULL,
            )
            if size is None or local.stat().st_size == size:
                return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass
        time.sleep(5 * (i + 1))
    raise RuntimeError(remote)


def main():
    folder = OUT / "weights"
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in (".manifest.json", ".receipt.json"):
        download("weights/" + NAME + suffix, folder / (NAME + suffix))
    receipt = load(folder / (NAME + ".receipt.json"))
    size = receipt["bytes"]
    path = folder / (NAME + ".safetensors")
    tmp = path.with_suffix(".partial")
    if not path.exists():
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset != size and offset % SIZE:
            raise RuntimeError("incomplete chunk")
        with tempfile.TemporaryDirectory(dir=folder) as td:
            part = Path(td) / "part"
            for pos in range(offset, size, SIZE):
                if shutil.disk_usage(folder).free < size - pos + SIZE + (2 << 30):
                    raise RuntimeError("insufficient disk space")
                download(f"parts/{NAME}_{pos // SIZE:03d}", part, min(SIZE, size - pos))
                with tmp.open("ab") as f, part.open("rb") as chunk:
                    shutil.copyfileobj(chunk, f)
                print(tmp.stat().st_size, size, flush=True)
        if any(receipt[k] != v for k, v in checkpoint(tmp).items()):
            raise ValueError("remote receipt mismatch")
        tmp.rename(path)
    if any(receipt[k] != v for k, v in checkpoint(path).items()):
        raise ValueError("receipt mismatch")
    print(path, receipt["checkpoint"])


if __name__ == "__main__":
    main()
