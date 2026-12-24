"""Shared provenance, offline mode and immutable run outputs."""

import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
MAC = LAB / "local_mac_lab"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
CAMP = LAB / "purification_campaign"
KIT = MAC / "kit"
BB = KIT / "qwen4_backbone_1.81B_bf16.safetensors"
P2 = MAC / "pillar2_lab"
sys.path[:0] = [
    str(p)
    for p in (
        OUT / "deps",
        CAMP,
        LAB / "rcm_recovery",
        P2,
        LAB / "friday_core",
        LAB / "pathways",
        Path.home() / "topia",
    )
]
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MPLCONFIGDIR=str(OUT / "mpl")
)
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")


def load(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def source(*files):
    return digest({str(p): sha(p) for p in files})


def verify(path, expected=None):
    st = path.stat()
    stamp = f"{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"
    receipt = OUT / (path.name + ".verified")
    if receipt.exists() and load(receipt)["stamp"] == stamp:
        got = load(receipt)["sha"]
    else:
        prior = MAC / "downstream_microscope/cache" / (path.name + ".verified")
        got = (
            expected
            if expected
            and prior.exists()
            and prior.read_text() == stamp + ":" + expected
            else sha(path)
        )
        save(receipt, dict(stamp=stamp, sha=got))
    if expected and got != expected:
        raise ValueError(f"Unverified weights: {path}")
    return got


def provenance(precision):
    base = CAMP / "out"
    ref = load(base / "stream_original_trace.json")
    cfg = [
        KIT / "config.json",
        *sorted(p for p in (KIT / "tokenizer").iterdir() if p.is_file()),
        base / "model.index.json",
        P2 / "mlx_rcm_runtime.py",
        P2 / "mlx_qwen4_ops.py",
        CAMP / "stream_m5.py",
        CAMP / "paged.py",
        Path.home() / "topia/topia/protocol/tokenizer.py",
    ]
    data = dict(
        backbone=verify(BB, ref["backbone"]),
        config=source(*cfg),
        precision=precision,
        ple=False,
    )
    if precision == "bf16":
        data["banks"] = [
            verify(base / f"weights/{i}.safetensors", ref["shards"][str(i)])
            for i in range(11, 32)
        ]
    elif precision == "nf4":
        data["banks"] = [
            verify(MAC / f"teacher_quarry_nf4/quarry_L{i:02d}.safetensors")
            for i in range(40)
        ]
    else:
        raise ValueError(precision)
    return digest(data)
