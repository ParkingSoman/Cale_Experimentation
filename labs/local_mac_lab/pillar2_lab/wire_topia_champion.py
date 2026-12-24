#!/usr/bin/env python3
"""Wire a verified local M5 RCM checkpoint + tokenizer into ~/.topia/models/ (or $TOPIA_HOME)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
CKPTS_DIR = THIS_DIR / "out" / "ckpts"
DEFAULT_TOK_DIR = THIS_DIR.parent / "kit" / "tokenizer"


def pick_default_ckpt() -> Path:
    for pref in ("u24", "u23", "u17d_1"):
        for p in sorted(CKPTS_DIR.glob("*.safetensors")):
            if pref in p.stem:
                return p
    cands = sorted(CKPTS_DIR.glob("*.safetensors"))
    if not cands:
        raise FileNotFoundError(f"No .safetensors checkpoints found in {CKPTS_DIR}")
    return cands[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--topia-home", type=str, default=os.environ.get("TOPIA_HOME") or str(Path.home() / ".topia"))
    args = ap.parse_args()

    ckpt = Path(args.ckpt).expanduser().resolve() if args.ckpt else pick_default_ckpt().resolve()
    man = ckpt.with_suffix(".manifest.json")
    if not ckpt.exists() or not man.exists():
        raise FileNotFoundError(f"Missing checkpoint or manifest: {ckpt}")

    models_dir = Path(args.topia_home).expanduser().resolve() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for dst, src in (
        (models_dir / "topia0.safetensors", ckpt),
        (models_dir / "topia0.manifest.json", man),
        (models_dir / "tokenizer", DEFAULT_TOK_DIR.resolve()),
    ):
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
        print(f"[wired] {dst} -> {src}")


if __name__ == "__main__":
    main()
