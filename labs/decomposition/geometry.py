"""Check whether router geometry predicts low utilization across held-out layers."""

import numpy as np
from fast_fetch import ROOT, BASE
from runtime import load, save
from surgery import header


def gates():
    index = load(ROOT / "model.safetensors.index.json")["weight_map"]
    metadata = {}
    for i in range(40):
        key = f"language_model.model.layers.{i}.mlp.gate.weight"
        p = ROOT / index[key]
        if p not in metadata:
            metadata[p] = header(p)
        info = metadata[p][key]
        assert info["dtype"] == "BF16" and info["shape"] == [256, 2048]
        with p.open("rb") as f:
            offset = int.from_bytes(f.read(8), "little") + 8 + info["data_offsets"][0]
            f.seek(offset)
            raw = np.frombuffer(f.read(256 * 2048 * 2), dtype="<u2")
            yield (raw.astype("uint32") << 16).view(np.float32).reshape(256, 2048)


def features():
    for x in gates():
        norm = np.linalg.norm(x, axis=1)
        u = x / norm[:, None]
        center = x.mean(0)
        sim = u @ u.T
        np.fill_diagonal(sim, -1)
        yield np.stack(
            [
                norm,
                u @ center,
                np.linalg.norm(x - center, axis=1),
                sim.max(1),
                np.partition(sim, -8, axis=1)[:, -8:].mean(1),
                np.max(abs(x), axis=1),
            ],
            axis=1,
        )


def measure():
    where = BASE / "search/original"
    y = np.load(where / "stats.npz")["exposure"]
    X = np.stack(list(features()))
    X = (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-8)
    names = [
        "norm",
        "projection_on_mean",
        "centered_norm",
        "nearest_cos",
        "top8_cos",
        "max_coord",
    ]

    def report(z):
        rz = z.argsort(1).argsort(1)
        ry = y.argsort(1).argsort(1)
        return dict(
            rank_correlation=float(np.corrcoef(rz.ravel(), ry.ravel())[0, 1]),
            mean_dormant=float(z[y == 0].mean()),
            mean_top_quartile=float(z[ry >= 192].mean()),
            low8_dormant=int((y[rz < 8] == 0).sum()),
            high8_dormant=int((y[rz >= 248] == 0).sum()),
        )

    scores = {name: report(X[:, :, i]) for i, name in enumerate(names)}
    z = np.log1p(y)
    pred = np.zeros_like(z)
    for i in range(40):
        mask = np.arange(40) != i
        coeff = np.linalg.lstsq(
            X[mask].reshape(-1, len(names)), z[mask].ravel(), rcond=None
        )[0]
        pred[i] = X[i] @ coeff
    scores["leave_one_layer_out"] = report(pred)
    save(where / "geometry.json", scores)
    np.savez_compressed(where / "geometry.npz", X=X, pred=pred)
    for name, row in scores.items():
        print(name, *[round(x, 3) for x in row.values()])


def clusters():
    where = BASE / "search/original"
    data = np.load(where / "stats.npz")
    e = data["exposure"]
    raw = []
    rng = np.random.default_rng(411)
    null = np.zeros(2000)
    for i, w in enumerate(gates()):
        w = w / np.linalg.norm(w, axis=1, keepdims=True)
        sim = w @ w.T
        np.fill_diagonal(sim, -1)
        nearest = sim.argmax(-1)
        for j in np.where(e[i] == 0)[0]:
            raw.append(
                (
                    float(sim[j, nearest[j]]),
                    i,
                    int(j),
                    int(nearest[j]),
                    int(e[i, nearest[j]]),
                )
            )
        # Conditional randomization preserves layer occupancy and each nearest-neighbor graph.
        for t in range(len(null)):
            mask = rng.permutation(e[i] == 0)
            null[t] += np.sum(mask & mask[nearest])
    report = dict(
        links=sorted(raw, reverse=True),
        count=len(raw),
        both_unused=sum(x[-1] == 0 for x in raw),
        permutation_mean=float(null.mean()),
        null95=np.percentile(null, [2.5, 97.5]).tolist(),
        permutation_max=int(null.max()),
    )
    save(where / "closest.json", report)
    return report


def paired_cuts(base, n=2):
    # Same number per layer, only unselected rows. Compare dormant neighborhoods to active ones.
    records = load(BASE / "search/original/closest.json")["links"]
    group = [list(row) for row in base]
    control = [list(row) for row in base]
    for layer in range(40):
        eligible = [
            entry
            for entry in records
            if entry[1] == layer and entry[2] not in base[layer]
        ]
        both = [x for x in eligible if x[-1] == 0]
        others = [x for x in eligible if x[-1] > 0]
        for cos, _, j, _, _ in both[: min(n, len(others))]:
            group[layer].append(j)
            k = min(others, key=lambda x: abs(x[0] - cos))
            others.remove(k)
            control[layer].append(k[2])
    return [[sorted(r) for r in model] for model in (group, control)]


if __name__ == "__main__":
    measure()
    clusters()
