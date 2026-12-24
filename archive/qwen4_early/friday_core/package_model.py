"""Assemble one offline, experimental Topia artifact without copying its weights."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
KIT = ROOT.parent / "local_mac_lab/kit"


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def audit(path, manifest):
    with path.open("rb") as src:
        length = struct.unpack("<Q", src.read(8))[0]
        headers = json.loads(src.read(length))
    headers.pop("__metadata__", None)
    counts = {}
    for k, v in headers.items():
        dt = v["dtype"]
        counts[dt] = counts.get(dt, 0) + math.prod(v["shape"])
        if dt == "F32" and not k.endswith((".dt_bias", ".A_log")):
            raise ValueError(k)
    if set(counts) - {"BF16", "F32", "I64", "I32"}:
        raise ValueError(counts)
    if counts["BF16"] + counts.get("F32", 0) != manifest["total_real_bf16_params"]:
        raise ValueError("Parameter count mismatch")
    if path.stat().st_size != 8 + length + max(
        v["data_offsets"][1] for v in headers.values()
    ):
        raise ValueError("Incomplete checkpoint")
    if manifest["training_steps"] or manifest["end_to_end_unquantized"]:
        raise ValueError("Review source metadata")
    return counts


def package(arm):
    w = ROOT / "weights" / f"{arm}.safetensors"
    target = ROOT / "release" / arm
    manifest = w.with_suffix(".manifest.json")
    m = json.loads(manifest.read_text())
    counts = audit(w, m)
    if (
        m["tier"] != arm
        or m["calibration_sha256"]
        != json.loads((ROOT / "calibration.json").read_text())["fingerprint"]
    ):
        raise ValueError("Mismatched candidate")
    parity = json.loads((OUT / f"{arm}.parity.json").read_text())
    if (
        not parity["parity"]
        or Path(parity["path"]) != w.resolve()
        or parity["params"] != m["total_real_bf16_params"]
    ):
        raise ValueError("Deployment parity required")
    target.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        KIT / "tokenizer",
        target / "tokenizer",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
    )
    shutil.copyfile(ROOT / "datasets/Qwen4-LICENSE", target / "LICENSE")
    m.update(
        release_status="experimental",
        inference_float_counts=counts,
        ple_off_shared_scales={"0": 0.5, "1": 0.25, "2": 0.0, "3": 0.0},
        skipped_layers=[3, 16, 24, 30],
        gating_rank=192,
        correction_rank=192,
        fallback_width=768,
        calibration_policy="conversation and family split",
        extraction="geometric, no optimizer",
        source_experts_pristine_bf16=False,
    )
    (target / manifest.name).write_text(json.dumps(m, indent=2))
    report = target / "benchmarks"
    report.mkdir()
    for path in (
        ROOT / "external.json",
        ROOT / "calibration.json",
        OUT / f"{arm}.interview.json",
        OUT / f"{arm}_variants" / f"gauntlet_{arm}_variants_seed20261219.json",
        ROOT / "BENCHMARK.md",
    ):
        if path.is_file():
            shutil.copyfile(
                path,
                report
                / (
                    "external-subset.json"
                    if path == ROOT / "external.json"
                    else path.name
                ),
            )
    if not (report / "BENCHMARK.md").is_file():
        raise FileNotFoundError("Missing benchmark report")
    for comparison in ("A", "B", "C", "U17D", "Q35"):
        evidence = report / comparison
        evidence.mkdir()
        for src in (
            OUT / comparison / "external.json",
            OUT / comparison / f"gauntlet_{comparison}_seed42.json",
            OUT / f"{comparison}.parity.json",
            OUT / f"{comparison}.m5.json",
            OUT / comparison / "SHA256SUMS",
            OUT / comparison / f"{comparison}.manifest.json",
            OUT / comparison / "source.json",
            OUT / f"{comparison}.layout.json",
            OUT / f"{comparison}_full.screen.json",
        ):
            if src.is_file():
                shutil.copyfile(
                    src,
                    evidence
                    / (
                        "unstaged-weight.sha256"
                        if src.name == "SHA256SUMS"
                        else src.name
                    ),
                )
    for src in OUT.glob("u17d*json"):
        if "generations" not in src.name:
            shutil.copyfile(src, report / "U17D" / src.name)
    shutil.copyfile(
        ROOT.parents[3] / "topia/eval/gauntlet_out/gauntlet_u17d_1_before_seed42.json",
        report / "U17D" / "gauntlet_u17d_1_before_seed42.json",
    )
    for name in ("parent", "no_ple", "stage1n_1.0"):
        src = ROOT.parent / "pathways" / "out" / f"{name}.json"
        shutil.copyfile(src, report / ("pathways_" + src.name))
    (target / "NOTICE").write_text(
        "Derived from Qwen/Qwen4-35B-A3B (Qwen Team), Apache License 2.0.\n"
        "Changes by Cale include a compact text vocabulary, layer and neuron selection, "
        "counterfactual filtering, geometric low-rank factors and residual correction. "
        "Original tokenizer files are included. Training steps = 0. "
        "The backbone came from local BF16 weights. Routed expert weights were reconstructed "
        "from a local NF4 cache. This model has a quantized ancestor.\n"
    )
    (target / "README.md").write_text(
        f"# Cale candidate {arm}\n\nExperimental checkpoint for Topia on Apple Silicon. "
        f"Load `{w.name}` with `MLXTopiaEngine` and the adjacent tokenizer folder with "
        f"`load_topia_tokenizer`. Keep the manifest next to the weights. No parent model is needed.\n\n"
        f"Contains {counts['BF16']:,} BF16 parameters and {counts.get('F32', 0):,} FP32 DeltaNet stability parameters. "
        "No packed weights are used during inference. See NOTICE for source precision. "
        "This candidate failed the reasoning and tool-use targets. See [the results](benchmarks/BENCHMARK.md).\n"
    )
    if target.stat().st_dev != w.stat().st_dev:
        raise ValueError("Staging must stay on one filesystem")
    os.link(w, target / w.name)
    checks = [
        f"{digest(path)}  {path.relative_to(target)}\n"
        for path in sorted(target.rglob("*"))
        if path.is_file()
    ]
    (target / "SHA256SUMS").write_text("".join(checks))
    print(target, counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=("A", "B", "C"))
    package(ap.parse_args().arm)
