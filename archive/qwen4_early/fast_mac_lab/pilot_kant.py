"""Fast development-only trials. Never load test data, run full validation or publish."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from kant_capture import (
    HERE,
    OUT,
    SITES,
    check_identity,
    digest,
    inputs,
    open_teacher,
    save_json,
)
from kant_metrics import GATES, SEED, discrimination, fit, read_axis, unit
from kant_pairs import KANT_AXES
from qualify_kant import PILOT, promising, screen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("axis", choices=KANT_AXES)
    ap.add_argument("--site", choices=SITES, default="operation")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.03])
    ap.add_argument(
        "--vector",
        type=Path,
        help="Optional training-only 40 x 2048 direction array (.npy)",
    )
    args = ap.parse_args()
    if not all(np.isfinite(s) and s > 0 for s in args.strengths):
        ap.error("Strengths must be finite and positive")
    base = OUT / "attempt_1"
    site = SITES.index(args.site)
    axis = args.axis
    seed = SEED + KANT_AXES.index(axis)
    ps, x, _ = read_axis(base, "train", axis)
    dev, dx, _ = read_axis(base, "dev", axis)
    data = fit(ps, x[:, :, site], seed, "normalized")
    data["suffix"] = np.array(True)
    if args.vector:
        v = np.load(args.vector, allow_pickle=False)
        if v.shape != (40, 2048):
            ap.error("Expected [40, 2048] in layer order")
        data["v"] = unit(v.astype(np.float32))
        projections = np.einsum(
            "nsld,ld->nsl", x[:, :, site] - data["center"], data["v"]
        )
        data["sd"] = np.maximum(projections.std((0, 1)), 1e-7)
        # Split-half fit statistics do not describe externally supplied vectors.
    metrics = discrimination(data, dx[:, :, site])
    if args.vector:
        del metrics["reproducibility"], metrics["layer_cosine"]
    del x, dx
    config = dict(
        axis=axis,
        site=args.site,
        seed=seed,
        indices=PILOT,
        checkpoint=digest(OUT / "checkpoint.json"),
        dev=digest(base / "dev" / "inputs.json"),
        direction=hashlib.sha256(
            data["v"].tobytes() + data["scale"].tobytes()
        ).hexdigest(),
        scripts={
            name: digest(HERE / name)
            for name in (
                "pilot_kant.py",
                "qualify_kant.py",
                "kant_metrics.py",
                "kant_capture.py",
            )
        },
    )
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    root = OUT / "pilots" / key
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / "inputs.json", dict(**config, development=metrics))
    eng = None
    for strength in args.strengths:
        path = root / f"result_{strength}.json"
        if path.exists():
            print("Cached", json.loads(path.read_text()))
            continue
        if eng is None:
            eng = open_teacher()
            check_identity(eng)
            rows = inputs(eng, dev)
        start = time.perf_counter()
        result = screen(eng, root, axis, dev, rows, site, data, strength)
        result.update(
            strength=strength,
            auroc=metrics["auroc"],
            promising=promising(result) and metrics["auroc"] >= GATES["auroc"],
            seconds=round(time.perf_counter() - start, 2),
        )
        save_json(path, result)
        print(result, flush=True)
    print(root)


if __name__ == "__main__":
    main()
