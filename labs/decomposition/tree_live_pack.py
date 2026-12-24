"""Materialize matched online runs and validate parent payments by direct reconstruction."""

from pathlib import Path
import sys
import time
import numpy as np
from scipy.linalg import solve, solve_triangular
from scipy.sparse import coo_matrix
from tree_live_basis import LIVE, ANCHOR
from tree_live_data import Inputs
from tree_pack import tiles
from tree_run import save, load, sha, steady, worker
from tree_global import global_mask
from tree_parent_fit import residualize, gram, optimal, squared, best_scalar


def refit(data, e, order, index, z, prior, write, s, p, beta, saved, cost):
    """Independent ridge refit and best possible rescaling along the chosen broadcast."""
    j = order[index]
    keep = np.ones(512, bool)
    keep[order[: index + 1]] = False
    x = z[:, keep]
    res, a, off = residualize(
        x, z[:, j], data.history[p].astype(float), data.routes[e], ANCHOR
    )
    g, b = gram(res, off)
    c = beta / s
    norm = write @ write
    scale = max(0.0, best_scalar(g, b, c))
    joint = optimal(g, b) if beta.any() else c

    def score(t):
        return float(norm * squared(res, off, t * c))

    direct = score(1.0)
    return dict(
        step=int(prior),
        expert=int(e),
        channel=int(j),
        paid=bool(beta.any()),
        reported=float(cost),
        refit=direct,
        sibling=score(0.0),
        best_scale=float(scale),
        best_in_direction=score(scale),
        joint_four=float(norm * squared(res, off, joint)),
        off_route=float(norm * (c @ off @ c)),
        rel_error=float(abs(cost - direct) / max(direct, 1e-12)),
        coeff_error=float(
            np.max(np.abs(a[:, 0] - a[:, 1:] @ c - saved[keep]), initial=0.0)
        ),
    )


def pack(mode, limit=65536, maximum=65536):
    start = time.monotonic()
    source = LIVE / f"{mode}-40-{maximum}"
    record = load(source / "report.json")
    assert record["n"] >= limit and sha(source / "steps.npz") == record["steps"]
    dest = LIVE / f"{mode}-{limit}"
    dest.mkdir(exist_ok=True)
    with np.load(source / "steps.npz") as f:
        seq = f["seq"][:limit]
        coeff = f["coeff"][:limit]
        p = f["parent"][:limit]
        beta = f["beta"][:limit]
        costs = f["cost"][:limit]
    assert len(np.unique(seq)) == limit
    mask = np.zeros((40, 256, 512), bool)
    mask.ravel()[seq] = True
    full_energy = np.stack(
        [np.load(LIVE / f"basis{i}.npz")["energy"] for i in range(40)]
    )
    np.savez_compressed(
        dest / "masks.npz", tree=mask, energy=global_mask(full_energy, limit)
    )
    save(
        dest / "selection.json",
        dict(
            sha=sha(dest / "masks.npz"),
            source=record["steps"],
            layers=mask.sum((1, 2)).tolist(),
            experts=int(mask.any(2).sum()),
            empty=int(mask.all(2).sum()),
            count=limit,
        ),
    )
    updates = source / ("updates.npz" if limit == maximum else f"prefix-{limit}.npz")
    if limit == maximum:
        assert sha(updates) == record["updates"]
    with np.load(updates) as f:
        ids = f["ids"]
        delta = f["delta"]
    np.savez(dest / "delta.npz", layer=ids // 768, unit=ids % 768, value=delta)
    data = Inputs(40)
    history = np.zeros((768 * 40, 2048), "f")
    reports = []
    sample_error = 0.0
    experts = seq // 512
    sample = np.zeros(limit, bool)
    if limit == maximum:
        sample[np.linspace(0, limit - 1, 192, dtype=int)] = True
    checks = []
    for i in range(40):
        steady()
        dual = {}
        sibling = {}
        with np.load(LIVE / f"basis{i}.npz") as f:
            scales = f["s"]
        for e in np.flatnonzero(mask[i].any(1)):
            idx = np.flatnonzero(experts == 256 * i + e)
            order = seq[idx] % 512
            live = np.flatnonzero(~mask[i, e])
            n = len(idx)
            scale = scales[e]
            path = coeff[idx].astype(float)
            triangular = np.eye(n) - path[:, order]
            assert (
                not np.tril(triangular, -1).any() and (triangular.diagonal() == 1).all()
            )
            raw, d, _ = data.open(256 * i + e)
            scaled = d[order] * scale[order, None]
            current = solve_triangular(
                triangular, scaled, trans="T", unit_diagonal=True, check_finite=False
            )
            pay = beta[idx]
            if sample[idx].any():
                z = (raw / scale).astype("f").astype(float)
                for b in np.flatnonzero(sample[idx]):
                    t = idx[b]
                    checks.append(
                        refit(
                            data,
                            256 * i + e,
                            order,
                            b,
                            z,
                            t,
                            current[b],
                            scale[order[b]],
                            p[t],
                            beta[t],
                            path[b],
                            costs[t],
                        )
                    )
            pos = pay != 0
            if pos.any():
                links = p[idx][pos]
                assert links.max() < i * 768
                touched, inv = np.unique(links, return_inverse=True)
                mat = coo_matrix(
                    (pay[pos], (inv, np.where(pos)[0])), shape=(len(touched), n)
                ).tocsr()
                history[touched] += mat @ (current / scale[order, None])
            if len(live):
                matrix = solve_triangular(
                    triangular, path[:, live], unit_diagonal=True, check_finite=False
                )
                ratio = scale[order, None] / scale[None, live]
                dual[e] = (matrix * ratio).T[:, np.argsort(order)]
                if mode == "dynamic" and limit == maximum:
                    z = (raw / scale).astype("f").astype(float)
                    k = z.T @ z
                    dropped = np.sort(order)
                    kss = k[np.ix_(live, live)] + np.eye(len(live)) * 0.15
                    sibling[e] = solve(
                        kss,
                        k[np.ix_(live, dropped)],
                        assume_a="pos",
                        check_finite=False,
                    ) * (scale[dropped] / scale[live, None])
                if len(dual) == 1:
                    ref = d * scale[:, None]
                    for j, f in zip(order, path, strict=True):
                        ref += f[:, None] * ref[j]
                    pred = d[live] + dual[e] @ d[np.sort(order)]
                    expected = ref[live] / scale[live, None]
                    sample_error = max(
                        sample_error,
                        float(
                            np.linalg.norm(pred - expected) / np.linalg.norm(expected)
                        ),
                    )
        row = dict(
            layer=i,
            children=int(mask[i].sum()),
            dual=tiles(dest / f"D{i}.npz", mask[i], dual),
        )
        if mode == "dynamic" and limit == maximum:
            row["sibling"] = tiles(dest / f"S{i}.npz", mask[i], sibling)
        reports.append(row)
        print(
            "pack",
            mode,
            limit,
            i,
            row["children"],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    diff = float(
        np.linalg.norm(history[ids] - delta) / max(np.linalg.norm(delta), 1.0e-15)
    )
    if checks:
        save(dest / "refit.json", checks)
        print(
            "refit",
            len(checks),
            max(x["rel_error"] for x in checks),
            max(x["coeff_error"] for x in checks),
            flush=True,
        )
    assert diff < 1.0e-4 and sample_error < 1.0e-5, (diff, sample_error)
    save(
        dest / "transport.json",
        dict(
            selection=sha(dest / "masks.npz"),
            layers=reports,
            delta=sha(dest / "delta.npz"),
            direct_parent_relative=diff,
            largest_sample_write_error=sample_error,
            source=sha(Path(__file__)),
        ),
    )
    save(
        dest / "complete.json",
        dict(
            selection=sha(dest / "selection.json"),
            transport=sha(dest / "transport.json"),
        ),
    )
    print("compiled", mode, limit, diff, sample_error, flush=True)


if __name__ == "__main__":
    with worker():
        for arg in sys.argv[1:]:
            mode, n = arg.split("-")
            pack(mode, int(n))
