"""Fetch the original 40 unquantized expert banks, omitting all PLE shards."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import re

OUT = Path(__file__).resolve().parent / "out"
REF = json.loads((OUT.parents[1] / "pathways/out/provenance.json").read_text())
revs = set(REF["shard_revisions"].values())
assert len(revs) == 1
BASE = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{revs.pop()}/"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(n):
    name = f"model-{n:05}-of-00033.safetensors"
    assert name in REF["shard_revisions"] and 11 <= n <= 31
    p = OUT / f"weights/{n}.safetensors"
    url = BASE + name
    head = subprocess.check_output(
        ["curl", "-sSfI", "--max-time", "30", "--retry", "2", url], text=True
    )
    sha = re.search(r'(?im)^x-linked-etag: *"?([a-f0-9]{64})', head)
    if not sha:
        raise ValueError("Missing public LFS digest")
    if not p.exists():
        if shutil.disk_usage(OUT).free < 25 * (1 << 30):
            raise RuntimeError("disk reserve")
        tmp = p.with_suffix(".tmp")
        subprocess.run(
            ["curl", "-fLsS", "--retry", "2", "--max-time", "900", url, "-o", str(tmp)],
            check=True,
        )
        if digest(tmp) != sha[1]:
            raise ValueError(name)
        tmp.rename(p)
    elif digest(p) != sha[1]:
        raise ValueError(name)
    print(n, p.stat().st_size, sha[1], flush=True)
    p.with_suffix(".sha256").write_text(sha[1])


if __name__ == "__main__":
    index = OUT / "model.index.json"
    assert (
        digest(index)
        == REF["files"]["/content/cache/qwen4_35b_a3b/model.safetensors.index.json"]
    )
    todo = list(range(16, 22)) + list(range(11, 16)) + list(range(22, 32))
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for _ in pool.map(fetch, todo):
            pass
