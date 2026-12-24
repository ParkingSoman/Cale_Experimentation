"""Route support on every edge of the original 25 percent pilot."""

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent / "out/neuron_tree"
STUDY = ROOT / "singletons"
LIVE = ROOT / "live"


def audit():
    with np.load(STUDY / "rec-1310720/masks.npz") as f:
        mask = f["tree"]
    routes = np.zeros((40 * 256, 16384), bool)
    for i in range(40):
        with np.load(ROOT / f"roots16384/L{i}.npz") as x:
            routes[i * 256 + x["ix"].astype(int), np.arange(16384)[:, None]] = True
    paid_count = routed = dead = all_dead = 0
    samples = []
    for i in range(1, 40):
        with np.load(STUDY / f"L{i}.npz") as x:
            parents, beta = x["parent"].astype(int), x["beta"]
        for e in np.flatnonzero(mask[i].any(-1)):
            cut = mask[i, e]
            paid = beta[e, cut] != 0
            p = parents[e, cut]
            r = paid & (p % 768 >= 512)
            active = paid.any(1)
            if not active.any():
                continue
            positions = np.flatnonzero(routes[i * 256 + e])
            samples.extend([len(positions)] * int(active.sum()))
            paid_count += int(active.sum())
            links, inv = np.unique(p[r], return_inverse=True)
            dest = links // 768 * 256 + links % 768 - 512
            overlap = routes[dest[:, None], positions].any(1)
            zero = np.zeros_like(paid)
            zero[r] = ~overlap[inv]
            routed += int(r.sum())
            dead += int(zero.sum())
            all_dead += int((active & ~(paid & ~zero).any(1)).sum())
            if (i, e) == (13, 246):
                assert cut[141]
                with np.load(LIVE / "basis13.npz") as f:
                    ids = f["top"][246, 141, :16].astype(int)
                example = dict(
                    n=len(positions),
                    old=parents[e, 141].tolist(),
                    candidates=[
                        dict(
                            rank=k + 1,
                            parent=int(a),
                            overlap=int(
                                routes[a // 768 * 256 + a % 768 - 512, positions].sum()
                            )
                            if a % 768 >= 512
                            else None,
                        )
                        for k, a in enumerate(ids)
                    ],
                )
    result = dict(
        children=paid_count,
        median=float(np.median(samples)),
        routed=routed,
        zero=dead,
        all_zero=all_dead,
        example=example,
    )
    print(result)
    (LIVE / "overlap.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    audit()
