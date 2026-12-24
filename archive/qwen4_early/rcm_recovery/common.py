"""Persistent receipts. Paths are separate from the original experiments."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LAB = Path(os.environ.get("QWEN_LAB", ROOT.parent))
TOPIA = Path(os.environ.get("TOPIA_ROOT", Path.home() / "topia"))
KIT = LAB / "local_mac_lab/kit/tokenizer"
US = LAB / "unified_smooth_lab"
P2 = LAB / "local_mac_lab/pillar2_lab"
FRIDAY = LAB / "friday_core"
OUT = ROOT / "out"
PATHWAYS = Path(os.environ.get("PATHWAYS_ROOT", LAB / "pathways"))
sys.path[:0] = list(map(str, (PATHWAYS, US, TOPIA, FRIDAY)))


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def read(path):
    return Path(path).read_text(encoding="utf8")


def load(path):
    return json.loads(read(path))


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def checkpoint(path):
    manifest = path.with_suffix(".manifest.json")
    m = load(manifest)
    with open(path, "rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 2 <= length <= 64 * 1024**2:
            raise ValueError("invalid header length")
        h = json.loads(f.read(length))
    h.pop("__metadata__", None)
    total = 0
    end = 0
    for key, t in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        kind = t["dtype"]
        count = math.prod(t["shape"])
        start, stop = t["data_offsets"]
        if (
            start != end
            or stop - start != count * {"BF16": 2, "F32": 4, "I64": 8, "I32": 4}[kind]
        ):
            raise ValueError("corrupt tensor " + key)
        end = stop
        if kind in ("BF16", "F32"):
            total += count
        if "ple_embedding" in key or "ple_absorber" in key or ".ple." in key:
            raise ValueError("PLE in standalone export")
    if (
        end + 8 + length != path.stat().st_size
        or total != m["total_real_bf16_params"]
        or m["ple_enabled"] is not False
        or m["quantization"] != "none_pure_bf16"
    ):
        raise ValueError("invalid checkpoint or manifest")
    return dict(
        params=total,
        bytes=path.stat().st_size,
        checkpoint=sha(path),
        manifest=sha(manifest),
    )
