"""Read-only discovery diagnostics on a partial or completed fit. No model loads."""

import argparse
from pathlib import Path
from itertools import permutations
import numpy as np
from lab import load
from pack import mapped
from steer import candidate_vectors, SKILLS
from geometry_lab import flat, unit, span_energy


def ranks(x):
    rows = unit(flat(x))
    values = np.linalg.eigvalsh((rows @ rows.T).astype(np.float64))[::-1].clip(min=0)
    if not values.sum():
        raise ValueError("no contrast")
    curve = np.cumsum(values) / values.sum()
    return {f"rank{p}": int(np.searchsorted(curve, p / 100) + 1) for p in (50, 90, 99)}


def crossfit(pairs, widths=(16, 32, 64, 128)):
    """Alternating cases. Targets use the opposite polarity on binary problems.
    Train-only PCA and contrasts have the same rank. No held-out fitting.
    """
    rng = np.random.default_rng(173)

    def contrasts(a):
        diff = a[:, :, 0] - a[:, :, 1]
        return unit(flat((diff - diff.mean(1, keepdims=True)).mean(0)))

    def axes(rows, k):
        vals, vec = np.linalg.eigh((rows @ rows.T).astype("d"))
        mask = vals > max(1e-8, vals[-1] * 1e-7)
        mat = rows.T @ vec[:, mask][:, ::-1][:, :k]
        return np.linalg.qr(mat)[0].astype("f")

    folds = []
    for i in (0, 1):
        train, test = pairs[i::2], pairs[1 - i :: 2]
        y = contrasts(test)
        k = max(widths)
        rand = np.linalg.qr(rng.standard_normal((y.shape[1], k), dtype="f"))[0]
        bases = {"random": rand}
        for name, rows in (
            ("steering", contrasts(train)),
            ("paired_pca", unit(flat(train[:, :, 0] - train[:, :, 1]))),
            ("pca", unit(flat(train[:, :, 0]))),
        ):
            # Row space eigendecomposition, with no covariance over test cases.
            bases[name] = axes(rows, k)
        metrics = {
            str(w): {name: span_energy(y, q[:, :w]) for name, q in bases.items()}
            for w in widths
            if all(q.shape[1] >= w for q in bases.values())
        }
        if len(train) == 2:
            # Exhaust the mismatched assignments between the two training replicates.
            # Applying the same permutation to both leaves the span invariant.
            null = {w: [] for w in metrics}
            for perm in list(permutations(range(4)))[1:]:
                q = axes(contrasts(np.stack([train[0], train[1, list(perm)]])), k)
                for w in metrics:
                    if q.shape[1] >= int(w):
                        null[w].append(span_energy(y, q[:, : int(w)]))
            for w, v in null.items():
                if len(v) == 23:
                    metrics[w].update(
                        shuffled_mean=float(np.mean(v)), shuffled_best=max(v)
                    )
        folds.append(metrics)
    return {
        w: {
            method: round(float(np.mean([fold[w][method] for fold in folds])), 5)
            for method in folds[0][w]
            if method in folds[1][w]
        }
        for w in folds[0]
        if w in folds[1]
    }


def inspect(root):
    if (root / "fit.json").is_file():
        meta = load(root / "fit.json")
        with np.load(root / "fit.npz") as f:
            vectors, agreement = f["vectors"], f["agreement"]
        partial = False
        n = meta["n"]
    else:
        data = mapped(root / "prefill.safetensors", "trace-residual")
        n = len(data) // 8
        states = (data.astype("u4") << 16).view("f")
        vectors, agreement = candidate_vectors(
            states.reshape(n, 4, 2, *states.shape[1:])
        )
        partial = True
    out = {
        "partial": partial,
        "layers": vectors.shape[1],
        "pairs_per_skill": n,
        "scope": "discovery contrasts only",
        "spectrum": ranks(vectors),
        "skills": {},
    }
    for j, name in enumerate(SKILLS):
        a = agreement[j, :39]
        layer, stream = np.unravel_index(a.argmax(), a.shape)
        out["skills"][name] = dict(
            median_cosine=round(float(np.median(a)), 4),
            max_cosine=round(float(a.max()), 4),
            layer=int(layer),
            stream=int(stream),
            **ranks(vectors[j]),
        )
    if partial and n >= 4 and n % 2 == 0:
        out["split_half_energy"] = crossfit(states.reshape(n, 4, 2, *states.shape[1:]))
    return out


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(inspect(p.parse_args().root), indent=2))
