"""Post-expiration replication from public weights. Never substitute the raw parent for Stage1N."""

import json
import torch
from h100 import (
    CACHE,
    OUT,
    OperatorHooks,
    Qwen4BF16Engine,
    enforce_exact_det,
    generator,
)
from probes import evaluate
from deliberate import IndependentPLE, verify, run
from repair import depth, compact_vocab
from study import Study, collect


@torch.no_grad()
def main():
    enforce_exact_det(0)
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    native = IndependentPLE(engine)
    verify(engine, "parent_b12", native, "parent", 12)
    parent = run(engine, "parent", native)
    del native
    run(engine, "raw_no_ple", OperatorHooks())
    stats = collect(engine)
    study = Study(engine, stats, parent, dict(key="raw_no_ple"))
    ladder = json.loads((OUT / "ladder.json").read_text())
    arm = next(r for r in ladder if r["target"] == 3)
    route = json.loads((OUT / "sensitivity.json").read_text())["arm"].split("_")[-1]
    with compact_vocab(engine) as remap:
        hook = depth(engine)
        hook.core_ops = study.build(
            {int(i): shape for i, shape in arm["layout"].items()}, route
        )
        evaluate(
            generator(engine, hook, remap), OUT / "raw_3B.json", "raw_3B", batch=12
        )
        run(engine, "raw_3B", hook, remap)


if __name__ == "__main__":
    main()
