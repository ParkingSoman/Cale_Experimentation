"""Evaluate frozen contrast sets in the standalone MLX process."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import time

import numpy as np

from kant_capture import digest, save_json
from plane_tasks import suite
from plane_runtime import HERE, ROOT, encode, forward, load, tokenizer

ARMS = {
    "plane": ("plane", None),
    "x_only": ("plane", 1),
    "y_only": ("plane", 0),
    **{arm: (arm, None) for arm in ("shuffle", "head_random", "random_0", "random_1")},
}


def measure(rows, scores, path):
    labels = np.array([it.gold for it in rows])
    margins = scores[:, 0].astype(float) - scores[:, 1]
    hits = np.where(labels, margins, -margins) > 0
    cells = np.array([it.cell for it in rows])
    report = dict(
        n=len(rows),
        correct=int(hits.sum()),
        accuracy=float(hits.mean()),
        true=int((margins > 0).sum()),
        ties=int((margins == 0).sum()),
        by_cell={
            c: float(hits[cells == c].mean()) for c in sorted(set(cells.tolist()))
        },
        unique_final_states=int(len(np.unique(path[:, -1], axis=0))),
        unique_margins=int(len(np.unique(margins))),
        margin_range=[float(margins.min()), float(margins.max())],
        layer_spread=np.linalg.norm(path.astype(float).std(0), axis=-1).tolist(),
    )
    if rows[0].group in ("test", "pilot"):
        report["perfect_quartets"] = int(hits.reshape(-1, 4).all(1).sum())
        report["mean_interaction"] = float((margins * np.where(labels, 1, -1)).mean())
    return report


def evaluate(group, rows, ids, output):
    report, raw = {}, {}
    current = None
    for name, (arm, drop) in ARMS.items():
        if current != arm:
            model = load(arm)
            current = arm
        start = time.perf_counter()
        batches = [forward(model, ids[i : i + 4], drop) for i in range(0, len(ids), 4)]
        scores, path = [np.concatenate(parts) for parts in zip(*batches)]
        elapsed = time.perf_counter() - start
        r = measure(rows, scores, path)
        r["seconds"] = elapsed
        raw[name + "_scores"], raw[name + "_path"] = scores, path
        report[name] = r
        print(
            group,
            name,
            r["correct"],
            "/",
            len(rows),
            "True:",
            r["true"],
            "distinct:",
            r["unique_margins"],
            "range:",
            r["margin_range"],
            "sec:",
            round(elapsed, 3),
            flush=True,
        )
    np.savez_compressed(output / f"{group}.npz", **raw)
    save_json(output / f"{group}.json", report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    rows = suite()
    if Counter(it.group for it in rows) != {
        "pilot": 16,
        "test": 128,
        "negation": 32,
        "contradiction": 32,
    }:
        raise ValueError("Changed suite")
    tok = tokenizer()
    all_ids = [encode(tok, it.text) for it in rows]
    if len(set(map(tuple, all_ids))) != len(rows):
        raise ValueError("Duplicate prompts")
    output = ROOT / "direct"
    output.mkdir(exist_ok=True)
    files = [
        HERE / f
        for f in ("eval_kant.py", "eval_plane.py", "plane_tasks.py", "plane_runtime.py")
    ] + [ROOT / "export.json"]
    config = dict(
        files={p.name: digest(p) for p in files},
        arms=ARMS,
        batch=4,
        items=[dict(**asdict(it), ids=ids) for it, ids in zip(rows, all_ids)],
    )
    manifest = output / "suite.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(
        json.dumps(config)
    ):
        raise ValueError("Frozen evaluation changed. Use a new output directory.")
    save_json(manifest, config)
    for group in ("pilot", "test", "negation", "contradiction"):
        selected = [(it, ids) for it, ids in zip(rows, all_ids) if it.group == group]
        evaluate(group, *zip(*selected), output)
        if args.pilot:
            break


if __name__ == "__main__":
    main()
