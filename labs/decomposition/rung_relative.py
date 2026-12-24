"""Dimensionless family costs. Identical local order, no minimum-width quota."""

import json
import numpy as np
from rung_prices import R, OUT, save, cache_path, merge50


def relative(per_route=False):
    scales = []
    for i in range(40):
        with np.load(R / f"L{i}.npz") as f:
            typical = np.median(f["energy"].astype(float), axis=1)
            eligible = f["eligible"]
        if per_route:
            with np.load(cache_path(i)) as f:
                mass = np.bincount(
                    f["ix"].ravel(),
                    weights=f["w"].astype(float).ravel() ** 2,
                    minlength=256,
                )
            typical = typical / np.maximum(mass, 1e-16)
        assert np.all(typical[eligible] > 0)
        scales.append(1 / np.where(eligible, typical, 1)[:, None])
    return scales


if __name__ == "__main__":
    for key in ("relative", "per-route"):
        mask = merge50("blind", relative(key == "per-route"))
        rec = save(key, mask)
        (OUT / f"{key}.json").write_text(json.dumps(rec, indent=2, allow_nan=False))
