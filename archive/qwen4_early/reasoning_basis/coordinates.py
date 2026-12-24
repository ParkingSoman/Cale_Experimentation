"""Offline width curves on measured traces. No model loads or held-out answers."""

from pathlib import Path
import numpy as np
from lab import HERE, OUT, digest, load, sha, save
from geometry_lab import matrix, flat, unit
from pack import WIDTHS

BUDGETS = (*WIDTHS, 256, 128)


def curves(root, methods=None):
    root = Path(root)
    report = load(root / "report.json")
    available = [
        k[:-4]
        for k in report["files"]
        if not k.startswith(("faculty-", "layer-")) and not k.endswith("_strict.npy")
    ]
    if not methods:
        methods = available
    if not set(methods) <= set(available):
        raise ValueError(f"Available full bases: {available}")
    if report.get("fit"):
        fit = load(root.parent / "fit.json")
        if fit["key"] != report["fit"]:
            raise ValueError("wrong fit")
        path = root.parent / "fit.npz"
        if sha(path) != fit["file"]:
            raise ValueError("fit changed")
        with np.load(path) as f:
            probes = {"states": flat(f["states"]), "contrasts": flat(f["vectors"])}
        provenance = fit["file"]
    else:
        path = root / "covariances.npy"
        provenance = sha(path)
        if report["covariances"] != provenance:
            raise ValueError("covariance changed")
        cv = np.load(path, mmap_mode="r")
        probes = {"states": cv[1], "reader": cv[2], "writer": cv[3], "nuisance": cv[0]}
    key = digest(
        [sha(root / "report.json"), sha(HERE / "coordinates.py"), methods, provenance]
    )
    path = OUT / "curves" / f"{key[:16]}.json"
    if path.exists():
        return load(path)
    if report.get("fit"):
        probes = {k: unit(v).T @ unit(v) for k, v in probes.items()}
    result = {}
    for method in methods:
        q = matrix(root, method)
        if q.shape[0] != q.shape[1]:
            raise ValueError("expected a complete ordered basis")
        row = {}
        for name, cov in probes.items():
            if np.trace(cov) <= 0:
                continue
            energy = np.einsum("ij,ij->j", q, cov @ q, dtype=np.float64)
            curve = np.cumsum(energy) / np.trace(cov, dtype=np.float64)
            if abs(curve[-1] - 1) > 1e-4:
                raise ValueError("energy not conserved")
            curve = np.minimum(np.maximum.accumulate(curve), 1)
            row[name] = {
                str(k): round(float(curve[k - 1]), 7) for k in BUDGETS if k <= len(q)
            }
        result[method] = row
    value = dict(key=key, scope="discovery energy fractions only", methods=result)
    save(path, value)
    return value
