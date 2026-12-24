"""Interleave the next eligible removal from every expert, never sort future costs."""

from pathlib import Path
import hashlib
import json
import heapq
import numpy as np
from tree_order import DIR

G = DIR.parent / "global"
CUTS = (65536, 524288, 1310720, 2621440)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, v):
    p.write_text(json.dumps(v, indent=1, allow_nan=False))


def select(values, n):
    mask = np.zeros(values.size, bool)
    mask[np.argsort(values.ravel(), kind="stable")[:n]] = True
    return mask.reshape(values.shape)


def merge(cost, order, limit):
    count = np.zeros(len(order), "i")
    queue = [(float(row[0]), j) for j, row in enumerate(cost)]
    heapq.heapify(queue)
    out = np.empty(limit, "i")
    errors = np.empty(limit, "f")
    for pos in range(limit):
        best, j = queue[0]
        k = int(count[j])
        out[pos] = j * order.shape[1] + int(order[j, k])
        errors[pos] = best
        count[j] = k + 1
        if k + 1 < order.shape[1]:
            heapq.heapreplace(queue, (float(cost[j, k + 1]), j))
        else:
            heapq.heappop(queue)
    return out, errors


def main():
    order = []
    cost = []
    initial = []
    energy = []
    old = []
    records = []
    for i in range(40):
        p = DIR / f"L{i}.npz"
        rec = json.loads((DIR / f"L{i}.json").read_text())
        assert sha(p) == rec["sha"]
        records.append(rec)
        with np.load(p) as f:
            order.append(f["order"])
            cost.append(f["cost"])
            initial.append(f["initial"])
        with np.load(G / f"L{i}.npz") as f:
            energy.append(f["energy"])
            old.append(f["score"])
    order = np.concatenate(order)
    cost = np.concatenate(cost)
    initial = np.stack(initial)
    assert np.array_equal(cost[:, 0], initial.reshape(-1, 512).min(1))
    assert np.isfinite(cost).all() and np.all(cost >= 0)
    seq, errors = merge(cost, order, max(CUTS))
    assert len(np.unique(seq)) == len(seq)
    np.savez(DIR / "sequence.npz", seq=seq, score=errors)
    local, locerr = merge(
        cost[12 * 256 : 13 * 256], order[12 * 256 : 13 * 256], CUTS[0]
    )
    np.savez(DIR / "local.npz", seq=local + 12 * 131072, score=locerr)
    energy = np.stack(energy)
    old = np.stack(old)
    ranks = np.argsort(order, axis=1).reshape(initial.shape)
    for n in CUTS:
        tree = np.zeros(initial.size, bool)
        tree[seq[:n]] = True
        tree = tree.reshape(initial.shape)
        once = select(initial, n)
        alternative = select(old, n)
        mag = select(energy, n)
        num = tree.sum(2)
        assert np.array_equal(tree, ranks < num[..., None])
        for label, mask in [("rec", tree), ("once", once)]:
            if label == "once" and n != CUTS[0]:
                continue
            path = DIR / f"{label}-{n}"
            path.mkdir(exist_ok=True)
            np.savez_compressed(path / "masks.npz", tree=mask, energy=mag)
            report = dict(
                tile_mib=round(
                    float(np.sum(((num + 31) // 32) * ((512 - num + 31) // 32))) / 512,
                    1,
                ),
                target=n,
                sha=sha(path / "masks.npz"),
                same_oneshot=int((mask & once).sum()),
                same_previous=int((mask & alternative).sum()),
                same_energy=int((mask & mag).sum()),
                experts=int(mask.any(2).sum()),
                empty=int(mask.all(2).sum()),
                layers=mask.sum((1, 2)).tolist(),
                first14=int(mask[:14].sum()),
                fraction=float(mask.sum() / mask.size),
                decreasing=int((np.diff(errors[:n]) < 0).sum()),
            )
            save(path / "selection.json", report)
            print(
                label,
                n,
                {k: v for k, v in report.items() if k not in ("sha", "layers")},
                flush=True,
            )
    local_mask = np.zeros(initial.shape, bool)
    local_mask[12].ravel()[local] = True
    assert local_mask.sum() == CUTS[0]
    local_dir = DIR / "local-65536"
    local_dir.mkdir(exist_ok=True)
    np.savez_compressed(
        local_dir / "masks.npz", tree=local_mask, energy=select(energy, CUTS[0])
    )
    save(
        local_dir / "selection.json",
        dict(
            target=CUTS[0],
            sha=sha(local_dir / "masks.npz"),
            experts=int(local_mask.any(2).sum()),
            empty=int(local_mask.all(2).sum()),
        ),
    )
    save(
        DIR / "queue.json",
        dict(
            source=sha(Path(__file__)),
            paths=[v["sha"] for v in records],
            sequence=sha(DIR / "sequence.npz"),
            local=sha(DIR / "local.npz"),
            same_parents=sum(r["check"]["same_parents"] for r in records if r["check"]),
            paid=sum(r["paid"] for r in records),
        ),
    )


if __name__ == "__main__":
    main()
