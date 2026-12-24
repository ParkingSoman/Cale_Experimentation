"""Development-only search over layer amplitudes and where to steer. No test access."""

import argparse
from pathlib import Path
import json
import numpy as np
from kant_capture import (
    OUT,
    HERE,
    check_identity,
    digest,
    inputs,
    open_teacher,
    save_json,
    run_batches,
)
from kant_metrics import SEED, GATES, fit, read_axis, discrimination
from kant_pairs import KANT_AXES
from qualify_kant import PILOT, promising, causal_metrics, make_hook


def amplitude(data, x, mode):
    diff = np.linalg.norm((x[:, 0] - x[:, 1]).mean(0), axis=-1)
    layer = np.arange(40)
    if mode == "gap":
        return diff
    if mode == "rise":
        return np.maximum(
            diff * 0.03, np.diff(diff / data["scale"], prepend=0) * data["scale"]
        )
    if mode == "middle":
        return diff * (0.02 + np.exp(-0.5 * ((layer - 15) / 4) ** 2)).astype(np.float32)
    if mode == "early":
        return data["scale"] * (0.01 + np.exp(-0.5 * ((layer - 8) / 4) ** 2)).astype(
            np.float32
        )
    return data["scale"]


def trial(eng, root, axis, dev, rows, data, site, mode, strength, auc):
    name = f"{axis}_{site}_{mode}_{strength}"
    dest = root / (name + ".json")
    if dest.exists():
        return json.loads(dest.read_text())
    out = dict(axis=axis, site=site, mode=mode, strength=strength, auroc=auc, stages=[])
    for ii in (PILOT[:4], PILOT[4:], list(range(32))):
        batch = [rows[2 * i + j] for i in ii for j in (0, 1)]
        if len(ii) == 32 or not out["stages"]:
            vals = {"plus": [], "minus": []}
            selected = []
        selected.extend(ii)
        for arm in vals:
            hook, seen = make_hook(eng, site, data, strength, arm)
            m, _ = run_batches(eng, batch, intervention=hook)
            assert seen == set(range(40))
            vals[arm].extend(m.tolist())
        result = causal_metrics([dev[i] for i in selected], vals)
        out["stages"].append(dict(**result, margins={k: v[:] for k, v in vals.items()}))
        print(
            name,
            len(selected),
            result["hits"],
            round(result["shift"], 2),
            round(auc, 3),
            flush=True,
        )
        if not promising(result) or auc < GATES["auroc"]:
            break
    out["passed"] = len(selected) == 32 and promising(result) and auc >= GATES["auroc"]
    save_json(dest, out)
    return out


def new_root(label):
    root = OUT / label
    root.mkdir(exist_ok=True)
    manifest = dict(
        checkpoint=digest(OUT / "checkpoint.json"),
        seed=SEED,
        indices=list(PILOT),
        sources={
            p.name: digest(p)
            for p in [Path(__file__), HERE / "qualify_kant.py", *HERE.glob("kant_*.py")]
        },
    )
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Use a new search label")
    save_json(path, manifest)
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument(
        "--modes",
        nargs="+",
        choices=["rise", "middle", "gap", "early"],
        default=["rise", "middle", "gap"],
    )
    ap.add_argument("--axes", nargs="+", choices=KANT_AXES, default=KANT_AXES[::-1])
    ap.add_argument("--sites", nargs="+", type=int, choices=[0, 1], default=[0, 1])
    args = ap.parse_args()
    eng = open_teacher()
    check_identity(eng)
    root = new_root(args.label)
    for axis in args.axes:
        ps, x, _ = read_axis(OUT / "attempt_1", "train", axis)
        dev, dx, _ = read_axis(OUT / "attempt_1", "dev", axis)
        rows = inputs(eng, dev)
        for site in args.sites:
            data = fit(ps, x[:, :, site], SEED + KANT_AXES.index(axis), "normalized")
            auc = discrimination(data, dx[:, :, site])["auroc"]
            for mode in args.modes:
                scaled = dict(data, scale=amplitude(data, x[:, :, site], mode))
                for strength in dict(
                    rise=[1.0, 2.5],
                    middle=[0.15, 0.4],
                    gap=[0.06, 0.16],
                    early=[0.025, 0.06],
                )[mode]:
                    trial(eng, root, axis, dev, rows, scaled, site, mode, strength, auc)


if __name__ == "__main__":
    main()
