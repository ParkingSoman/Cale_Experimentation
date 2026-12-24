"""Cold-start oMLX's exact on-demand path with a bounded number of slots per layer."""

import sys
import time
from functools import partial
from unittest.mock import patch
from fast import Fast, BASE, backend
from fast_fetch import ROOT
from runtime import run, load, save, guard
from evidence import trace, read_rows, metrics
from trials import suite

LAB = BASE / "search/original/frontier/demand"


def cold(slots=8, root=ROOT):
    if not 8 <= slots <= 256:
        raise ValueError(slots)
    guard()
    if root != ROOT and load(root / "export.json")["mode"] != "compact":
        raise ValueError("Streaming requires a physically compact router")
    backend(root)
    sys.path.append(str(BASE.parent / "offload-deps"))
    import mlx.core as mx
    import mlx_vlm.utils as v
    from omlx.patches.moe_expert_offload import (
        CheckpointExpertStore,
        OffloadSwitchGLU,
        _GLUStoreView,
    )

    store = CheckpointExpertStore(root)
    # Leave tensors lazy until the stock bank references are gone.
    with patch.object(
        v, "load_model_weights", partial(v.load_model_weights, lazy=True)
    ):
        engine = Fast(root)
    for i, layer in enumerate(engine.model.layers):
        disk = _GLUStoreView(store, f"language_model.model.layers.{i}.mlp.switch_mlp")
        layer.mlp.switch_mlp = OffloadSwitchGLU(
            layer.mlp.switch_mlp, slots, disk, floor=8
        )
    engine.effort = load(BASE / "reference/freeze.json")["effort"]
    mx.eval(engine.model.parameters())
    mx.clear_cache()
    print("demand cold", slots, engine.stats(), flush=True)
    return engine


def counters(engine):
    banks = [layer.mlp.switch_mlp.cache for layer in engine.model.layers]
    return {
        k: int(sum(getattr(b, k) for b in banks))
        for k in ("hits", "misses", "fetched_bytes")
    }


def probe():
    from admission import check
    import mlx.core as mx

    slots = 8
    path = LAB / f"slots{slots}"
    original = read_rows(BASE / "reference/dev")
    cases = {c["id"]: c for c in suite()}
    start = time.monotonic()
    e = cold(slots)
    save(
        path / "cold.json",
        dict(
            slots=slots,
            stats=e.stats(),
            startup_s=time.monotonic() - start,
            identity=e.identity,
        ),
    )
    for fam, enabled in [
        ("knowledge", False),
        ("math", True),
        ("language", True),
        ("programming", False),
        ("recovery", True),
        ("ambiguity", True),
    ]:
        c = cases["dev-411-03-" + fam]
        key = c["id"] + ("-on" if enabled else "-off")
        log = path / "cost" / (key + ".json")
        if log.exists():
            continue
        check()
        if (p := path / "dev" / (key + ".json")).exists():
            p.rename(path / f"interrupted-{time.time_ns()}.json")
        before = counters(e)
        row = run(e, path / "dev", [c], (enabled,))[key]
        after = counters(e)
        cost = {k: after[k] - v for k, v in before.items()}
        cost.update(
            stats=e.stats(),
            same=trace(row) == trace(original[key]),
            passed=row["passed"],
            reference=original[key]["passed"],
            seconds=row["elapsed"],
        )
        save(log, cost)
        print("demand", key, cost, flush=True)
        # Bound an unusually slow path, preserving its traces.
        if row["elapsed"] > 250:
            break
    events = {p.stem: load(p) for p in (path / "cost").glob("*.json")}
    save(
        LAB / "summary.json",
        dict(
            events=events,
            metrics=metrics(read_rows(path / "dev")),
            peak=mx.get_peak_memory(),
        ),
    )


if __name__ == "__main__":
    probe()
