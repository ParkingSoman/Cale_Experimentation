"""Create a reconstruction manifest without duplicating the 65 GiB expert cache."""

import hashlib
import json
from pathlib import Path
from math import prod
from collections import Counter

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
LAB = HERE.parent


def header(path):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        h = json.loads(f.read(size))
    h.pop("__metadata__", None)
    assert path.stat().st_size == 8 + size + max(
        v["data_offsets"][1] for v in h.values()
    )
    return h


def build():
    index = json.loads((OUT / "model.index.json").read_text())["weight_map"]
    versions = json.loads((LAB / "pathways/out/provenance.json").read_text())
    kit = LAB / "local_mac_lab/kit/qwen4_backbone_1.81B_bf16.safetensors"
    backbone = header(kit)
    weights = {}
    banks = {}
    for n in range(11, 32):
        path = OUT / f"weights/{n}.safetensors"
        name = f"model-{n:05d}-of-00033.safetensors"
        info = header(path)
        selected = [
            k
            for k in info
            if k.startswith("model.language_model.layers.") and ".mlp.experts." in k
        ]
        for k in selected:
            if (
                index[k] != name
                or info[k]["dtype"] != "BF16"
                or k in banks
                or k in backbone
            ):
                raise ValueError(k)
            banks[k] = info[k]
        weights[str(path.relative_to(HERE))] = dict(
            source=name,
            digest=path.with_suffix(".sha256").read_text().strip(),
            bytes=path.stat().st_size,
            keys=selected,
        )
    if len(banks) != 80:
        raise ValueError("Missing banks")
    layers = []
    for i in range(40):
        prefix = f"model.language_model.layers.{i}.mlp.experts."
        count = sum(
            prod(banks[prefix + p]["shape"]) for p in ["gate_up_proj", "down_proj"]
        )
        assert count == 805306368
        layers.append(count)
    sources = set(versions["shard_revisions"].values())
    assert len(sources) == 1
    results = json.loads((OUT / "stream_original_trace.json").read_text())
    assert results["shards"] == {Path(k).stem: v["digest"] for k, v in weights.items()}
    assert (
        results["backbone"]
        == json.loads((LAB / "rcm_recovery/out/weights_audit.json").read_text())[
            "backbone"
        ]
    )
    bytype = Counter()
    for k, v in {**banks, **backbone}.items():
        bytype[v["dtype"]] += prod(v["shape"])
    data = dict(
        role="stabilized reference, reconstruction only",
        eligible_for_release=False,
        source="Qwen/Qwen4-35B-A3B",
        revision=sources.pop(),
        layers=40,
        ple=False,
        shared_down_scales=[0.5, 0.25, 0.0, 0.0],
        expert_parameters=layers,
        total_stored_elements=sum(bytype.values()),
        by_dtype=dict(bytype),
        backbone=dict(
            file="../" + str(kit.relative_to(LAB)), sha256=results["backbone"]
        ),
        weights=weights,
        index_sha256=hashlib.sha256(
            (OUT / "model.index.json").read_bytes()
        ).hexdigest(),
    )
    (OUT / "stabilized_manifest.json").write_text(json.dumps(data, indent=2))
    print(data["by_dtype"], data["total_stored_elements"])


if __name__ == "__main__":
    build()
