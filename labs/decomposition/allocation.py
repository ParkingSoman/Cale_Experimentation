"""Allocate an exact global removal budget to reduce worst stage loss within any layer."""

import numpy as np
from runtime import save
from surgery import EMPTY, select, survivors, STAGES


def estimate(loss, cut):
    mask = np.zeros(loss.shape[1:], bool)
    for i, ids in enumerate(cut):
        mask[i, ids] = True
    total = (loss * mask).sum(-1)
    worst = total.max(1)
    return dict(
        worst=float(worst.max()),
        by_stage=dict(zip(STAGES, worst.tolist())),
        layers=list(map(len, cut)),
        mean=float(total.mean()),
    )


def constrained(data, n, base=EMPTY, protect=False):
    z = data["damage"]
    loss = z / np.maximum(z.sum(2, keepdims=True), 1e-12)
    # Within-layer order by cost across stages. Penalty is monotone along each prefix.
    # Penalize the maximum cumulative deficit, not just a single expert's score.
    weights = np.array([1, 0.45, 2, 1.6, 1.4, 1.2] if protect else [1] * 6)
    penalty = loss * weights[:, None, None]
    cost = penalty.sum(0)
    for i, ids in enumerate(base):
        cost[i, ids] = -1
    order = cost.argsort(1, kind="stable")
    cumulative = np.take_along_axis(penalty, order[None], axis=2).cumsum(2)
    bucket = cumulative.max(0) + 0.1 * cumulative.mean(0)
    for i, ids in enumerate(base):
        bucket[i, : len(ids)] = -1
    keep = sum(map(len, base)) + 40 * n
    if keep > 40 * 248:
        raise ValueError("budget exceeds capacity")
    picks = bucket[:, :248].ravel().argsort(kind="stable")[:keep]
    depth = np.bincount(picks // 248, minlength=40)
    cut = [sorted(order[i, :size].tolist()) for i, size in enumerate(depth)]
    survivors(cut)
    assert (
        all(set(a) <= set(b) for a, b in zip(base, cut)) and sum(map(len, cut)) == keep
    )
    return cut, estimate(loss, cut)


def offers(data, base, root):
    for n in (128, 192, 64, 160):
        for protect in (False, True):
            label = ("protect" if protect else "minimax") + str(n)
            c, v = constrained(data, n, base, protect)
            save(
                root / "frontier" / "allocation" / (label + ".json"),
                dict(cut=c, estimate=v),
            )
            yield label, c, None


if __name__ == "__main__":
    from fast_fetch import BASE

    folder = BASE / "search/original"
    data = dict(np.load(folder / "stats.npz"))
    z = data["damage"]
    loss = z / np.maximum(z.sum(2, keepdims=True), 1e-12)
    records = {}
    for n in (64, 128, 192, 160):
        b = select(data, "interaction", n)
        records["best" + str(n)] = estimate(loss, b)
    for name, cut, _ in offers(data, EMPTY, folder):
        records[name] = estimate(loss, cut)
    for k, r in records.items():
        print(
            k,
            min(r["layers"]),
            max(r["layers"]),
            round(r["worst"], 3),
            np.array(list(r["by_stage"].values())).round(3),
        )
    save(folder / "frontier" / "allocation" / "estimates.json", records)
