"""Fifty percent only. Keep each exact conditional path but change its physical unit."""

import numpy as np
import json
from rung_math import HOME, RULES
from rung_cache import sha, cache_path
from tree_heap import merge

OUT = HOME / "fifty"
R = HOME / "rank"


def exposures(mask):
    widths = 512 - mask.sum(2)
    measurements = {}
    for name in ("native", "language"):
        path = HOME.parent / "diagnostic8192"
        weighted = []
        for i in range(40):
            with np.load(
                cache_path(i) if name == "native" else path / f"L{i}.npz"
            ) as f:
                w = f["w"].astype("f")
                weighted.append((widths[i, f["ix"].astype("i")] * w).sum(1) / w.sum(1))
        x = np.array(weighted)
        measurements[name] = dict(
            mean=x.mean(1).tolist(),
            below64=float((x.min(0) <= 64).mean()),
            quartiles=x.reshape(4, 10, -1).mean((1, 2)).tolist(),
            worst=int(x.mean(1).argmin()),
            floor=float(x.mean(1).min()),
        )
    return measurements


def gains():
    """Isotropic channel error through each of the two first downstream mixers.
    The graph does not store the final output mixer. Use the last observed
    mixer as a proxy there, and disclose the approximation.
    """
    result = []
    for i in range(40):
        with (
            np.load(HOME / "graph" / f"L{i}.npz") as a,
            np.load(HOME / "graph" / f"L{min(39, i + 1)}.npz") as b,
        ):
            result.append(
                np.mean(
                    [(a["mi"].astype(float) @ b[k]) ** 2 for k in ("again", "mgain")]
                )
            )
    return np.array(result)


def merge50(rule, scales):
    orders = []
    costs = []
    for i, scale in enumerate(scales):
        path = R / f"L{i}.npz"
        assert sha(path) == json.loads(path.with_suffix(".json").read_text())["hash"]
        with np.load(path) as f:
            c = f[rule].astype(float) * scale
            c[~f["eligible"]] = np.inf
            orders.append(f[rule + "_order"])
            costs.append(c)
    order = np.concatenate(orders)
    cost = np.concatenate(costs)
    seq, price = merge(cost, order, 2621440)
    assert np.isfinite(price).all()
    mask = np.zeros(order.size, bool)
    mask[seq] = True
    assert mask.sum() == 2621440
    return mask.reshape(40, 256, 512)


def save(name, m):
    path = OUT / f"{name}.npz"
    if path.exists():
        with np.load(path) as f:
            assert np.array_equal(m, f["drop"])
    else:
        np.savez_compressed(path, drop=m)
    z = exposures(m)
    z.update(sha=sha(path), removed=int(m.sum()), empty=int(m.all(2).sum()))
    for key in ("native", "language"):
        print(
            name,
            key,
            round(z[key]["below64"], 4),
            np.round(z[key]["quartiles"], 1),
            z[key]["worst"],
            round(z[key]["floor"], 1),
        )
    return z


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    factor = gains()
    report = dict(mixing=factor.tolist())
    for rule in RULES:
        with np.load(R / "cut-50.npz") as f:
            old = f[rule]
        report[rule] = save(rule, old)
        report["reader-" + rule] = save("reader-" + rule, merge50(rule, factor))
    (OUT / "selection.json").write_text(json.dumps(report, indent=2))
