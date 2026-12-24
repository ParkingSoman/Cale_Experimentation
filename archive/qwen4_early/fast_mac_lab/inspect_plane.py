"""Post-hoc upper bounds from saved trajectories. Never export or select a readout."""

import json
import numpy as np
from safetensors import safe_open
from kant_capture import save_json, digest
from plane_runtime import ROOT


def best_count(points, gold):
    """Exact in-sample ceiling for any bias-free pair of linear readouts in 2D.

    A prediction can only change when the difference vector crosses a
    perpendicular to one of the states. Check all open intervals. Ties count
    as wrong, so a boundary cannot improve on both neighboring intervals.
    """
    z = np.asarray(points, dtype=float)
    angles = np.arctan2(z[:, 1], z[:, 0])
    boundaries = np.unique(np.r_[angles + np.pi / 2, angles - np.pi / 2] % (2 * np.pi))
    mid = (boundaries + np.r_[boundaries[1:], boundaries[0] + 2 * np.pi]) / 2
    margin = z @ np.stack([np.cos(mid), np.sin(mid)])
    return int(np.max(np.sum(margin * np.where(gold, 1.0, -1.0)[:, None] > 0, axis=0)))


def main():
    root = ROOT / "direct"
    manifest = json.loads((root / "suite.json").read_text())
    export = json.loads((ROOT / "export.json").read_text())
    if digest(ROOT / "export.json") != manifest["files"]["export.json"]:
        raise ValueError("Different experiment")
    report = {}
    for group in ("pilot", "test", "negation", "contradiction"):
        gold = np.array(
            [it["gold"] for it in manifest["items"] if it["group"] == group]
        )
        report[group] = {}
        with np.load(root / f"{group}.npz") as raw:
            for name in export["arms"]:
                file = ROOT / f"{name}.safetensors"
                if digest(file) != export["arms"][name]["sha256"]:
                    raise ValueError(name)
                with safe_open(str(file), framework="numpy") as f:
                    w = f.get_tensor("answer").astype(float)
                z = raw[name + "_path"][:, -1].astype(float)
                np.testing.assert_allclose(z @ w.T, raw[name + "_scores"], atol=1e-8)
                parts = z * (w[0] - w[1])
                observed = np.sign(parts.sum(axis=-1))
                report[group][name] = dict(
                    n=len(gold),
                    correct=int(np.sum(observed == np.where(gold, 1, -1))),
                    same_decision_without_final_y=int(
                        np.sum(np.sign(parts[:, 0]) == observed)
                    ),
                    linear_ceiling_with_gold=best_count(z, gold),
                )
        print(group, report[group])
    save_json(root / "readout_diagnostic.json", report)


if __name__ == "__main__":
    main()
