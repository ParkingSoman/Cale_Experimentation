"""Save model and executable identities without reading credentials or prompts."""

from importlib.metadata import version
from pathlib import Path
import json
import struct
import math
import hashlib
from probes import record

ROOT = Path(__file__).resolve().parent
CACHE = Path("/content/cache/qwen4_35b_a3b")
LAB = Path("/content/us_workspace")
EXPORTS = Path("/content/us_out")


def identity(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ledger(file):
    with file.open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return sum(
        math.prod(t["shape"])
        for t in header.values()
        if t.get("dtype") in ("BF16", "F32", "F16", "F64")
    )


def run():
    names = [
        "bf16_fast_engine",
        "qwen4_protocol_and_graders",
        "export_rcm_from_h100",
        "routed_subspace_core",
        "triton_blackwell_kernels",
        "purify_pafc_stage1f_bf16",
        "purify_pafc_stage1i_bf16",
        "exp_u16_36l_selfhealing_sub3b_sub2b_bf16",
        "diag_rebalance_confidence_xray_bf16",
    ]
    files = [f for name in names for f in LAB.rglob(name + ".py")]
    files.extend(ROOT.glob("*.py"))
    files.extend(
        [
            CACHE / "config.json",
            CACHE / "tiktoken.model",
            CACHE / "model.safetensors.index.json",
            EXPORTS / "pafc_stage1n_pareto_oracle_spec.pt",
        ]
    )
    revisions = {}
    shards = sorted(
        set(
            json.loads((CACHE / "model.safetensors.index.json").read_text())[
                "weight_map"
            ].values()
        )
    )
    for shard in shards:
        root = CACHE if (CACHE / shard).exists() else ROOT / "ple"
        meta = root / ".cache/huggingface/download" / (shard + ".metadata")
        revisions[shard] = meta.read_text().splitlines()[0] if meta.exists() else None
    old = {}
    for key in ["u17d_1", "u20_1", "u20_3", "u23_crown"]:
        for f in EXPORTS.glob(key + "_*.safetensors"):
            old[f.stem] = dict(
                parameters=ledger(f),
                bytes=f.stat().st_size,
                manifest_sha=identity(f.with_suffix(".manifest.json")),
            )
    record(
        ROOT / "out/provenance.json",
        dict(
            versions={
                k: version(k)
                for k in (
                    "torch",
                    "transformers",
                    "numpy",
                    "scipy",
                    "safetensors",
                    "triton",
                )
            },
            files={str(f): identity(f) for f in files},
            shard_revisions=revisions,
            existing=old,
        ),
    )


if __name__ == "__main__":
    run()
