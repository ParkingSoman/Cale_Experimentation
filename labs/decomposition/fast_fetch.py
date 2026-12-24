"""Fetch the immutable oMLX Qwen4 checkpoint. No remote Python execution."""

import concurrent.futures
from pathlib import Path
import json
import native_fetch

BASE = Path(__file__).resolve().parent / "out/fast/oQ3e-mtp"
ROOT = BASE / "weights"
REV = "95e250a45e26d247056b33964ccea908bc3ac1cf"
ID = "mlx-community/Qwen4-35B-A3B-oQ3e-mtp"


def main():
    meta = json.loads((BASE / "hub.json").read_text())
    if meta["sha"] != REV or meta["id"] != ID:
        raise ValueError("wrong identity")
    native_fetch.ID, native_fetch.ROOT, native_fetch.REV = ID, ROOT, REV
    items = [s for s in meta["siblings"] if not s["rfilename"].startswith(".git")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(native_fetch.fetch, sorted(items, key=lambda x: x["size"])))
    (BASE / "verified.json").write_text(
        json.dumps(dict(model=ID, revision=REV, files=items), indent=2)
    )


if __name__ == "__main__":
    main()
