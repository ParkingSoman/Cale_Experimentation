#!/usr/bin/env python3
"""Stage isolated `zero_text_stream` code + read-only helpers + 25MB PLE absorber into `~/uva-gpu/outbox/zt_bundle`."""
from __future__ import annotations

import shutil
from pathlib import Path

ZT_DIR = Path(__file__).resolve().parent
LAB_DIR = ZT_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
GC_DIR = LAB_DIR / "geometry_canvas"

from colab_zt import READONLY_GC_FILES, READONLY_MAC_FILES

def main() -> None:
    outbox = Path.home() / "uva-gpu" / "outbox" / "zt_bundle"
    if outbox.exists():
        shutil.rmtree(outbox)
    outbox.mkdir(parents=True, exist_ok=True)

    for p in sorted(ZT_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(ZT_DIR).parts
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".safetensors", ".pt", ".npz"):
            continue
        if rel_parts and rel_parts[0] in ("out", "checkpoints"):
            continue
        dst = outbox / "zero_text_stream" / p.relative_to(ZT_DIR)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)

    for rel in READONLY_GC_FILES:
        src = GC_DIR / rel
        if src.exists():
            dst = outbox / "geometry_canvas" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    for rel in READONLY_MAC_FILES:
        src = MAC_DIR / rel
        if src.exists():
            dst = outbox / "local_mac_lab" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    ple_src = MAC_DIR / "kit" / "ple_stream_3gram_bf16.safetensors"
    if ple_src.exists():
        shutil.copy2(ple_src, outbox / "ple_stream_3gram_bf16.safetensors")

    n_files = sum(1 for _ in outbox.rglob("*") if _.is_file())
    sz_mb = sum(p.stat().st_size for p in outbox.rglob("*") if p.is_file()) / (1024 ** 2)
    print(f"[pack_uva_bundle] Staged {n_files} files ({sz_mb:.2f} MiB) -> {outbox}")


if __name__ == "__main__":
    main()
