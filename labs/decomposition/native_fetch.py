"""Fetch immutable unpruned MLX checkpoint with size and object checks on every file."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import time

BASE = Path(__file__).resolve().parent / "out/native"
ROOT = BASE / "weights"
REV = "76f060eeaa45d813cbf7c19f6e378d9580cd533c"
ID = "mchen04/Qwen4-35B-A3B-4bit-MLX"


def valid(path, item):
    if not path.exists() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as f:
        if item.get("lfs"):
            return hashlib.file_digest(f, "sha256").hexdigest() == item["lfs"]["sha256"]
        h = hashlib.sha1(f"blob {item['size']}\0".encode())
        h.update(f.read())
        return h.hexdigest() == item["blobId"]


def fetch(item):
    name = item["rfilename"]
    dest = ROOT / name
    if ROOT not in dest.resolve().parents:
        raise ValueError(name)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if valid(dest, item):
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        if not valid(part, item):
            resume = (
                ["-C", "-"]
                if part.exists() and part.stat().st_size < item["size"]
                else []
            )
            if shutil.disk_usage(ROOT).free < 5 * 2**30:
                raise RuntimeError("low disk")
            cmd = [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--connect-timeout",
                "20",
                "--speed-time",
                "90",
                "--speed-limit",
                "8192",
                *resume,
                "-o",
                str(part),
                f"https://huggingface.co/{ID}/resolve/{REV}/{name}",
            ]
            subprocess.run(cmd, check=False)
        if valid(part, item):
            part.replace(dest)
            print("verified", name, item["size"], flush=True)
            return
        time.sleep(2**attempt)
    raise ValueError(name)


if __name__ == "__main__":
    meta = json.loads((BASE / "hub.json").read_text())
    if meta["sha"] != REV or meta["id"] != ID:
        raise ValueError("Unexpected revision")
    items = [
        s
        for s in meta["siblings"]
        if not s["rfilename"].startswith(("recipe/", "reproduce.py", ".git"))
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, sorted(items, key=lambda x: x["size"])))
    (BASE / "verified.json").write_text(
        json.dumps(dict(model=ID, revision=REV, files=items), indent=2)
    )
