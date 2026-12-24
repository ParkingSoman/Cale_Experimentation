"""Diagnostic serialization of one failed 3B configuration outside release paths."""

import gc
import json
import hashlib
import torch
from h100 import CACHE, ROOT, OUT, Qwen4BF16Engine, purified, enforce_exact_det
from probes import evaluate, record
from selection import KEEP
from study import Study, collect
from export_rcm_from_h100 import export_standalone_rcm_bf16
from cold import cold_generator

FILE = ROOT / "diagnostics" / "failed_3B.safetensors"


@torch.no_grad()
def build():
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    trials = json.loads((OUT / "trials.json").read_text())
    source = trials["source"]
    route = json.loads((OUT / "sensitivity.json").read_text())["arm"].split("_")[-1]
    layout = next(
        r for r in json.loads((OUT / "ladder.json").read_text()) if r["target"] == 3
    )
    if layout["passes"]:
        raise ValueError("Only use this diagnostic for failed configurations")
    with purified(engine, source["scale"]):
        study = Study(engine, collect(engine), [], source)
        ops = study.build(
            {int(i): shape for i, shape in layout["layout"].items()}, route
        )
        manifest = export_standalone_rcm_bf16(
            engine,
            ops,
            FILE,
            keep_layers=KEEP,
            drop_fa_indexer=True,
            manifest_extra=dict(
                release=False, pathway_source=source, estimated=layout["params"]
            ),
        )
        record(OUT / "roundtrip_manifest.json", manifest)


@torch.no_grad()
def main():
    enforce_exact_det(0)
    if not FILE.exists():
        build()
    gc.collect()
    torch.cuda.empty_cache()
    with FILE.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    live = json.loads((OUT / "trials" / "budget_3B.json").read_text())["rows"]
    cold = evaluate(cold_generator(FILE), OUT / "roundtrip_3B.json", checksum)
    matched = [a["reply"] == b["reply"] for a, b in zip(live, cold, strict=True)]
    record(
        OUT / "roundtrip_summary.json",
        dict(
            sha256=checksum,
            bytes=FILE.stat().st_size,
            matched=matched,
            n_identical=sum(matched),
            n=len(matched),
        ),
    )
    print("Exact reply matches", sum(matched), len(matched), flush=True)


if __name__ == "__main__":
    main()
