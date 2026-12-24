"""Pre-projection diagnostic. Refit after leaving out a form, using no model or test data."""

import numpy as np
from cases import FAMILIES, KANT_AXES
from collect import ROOT
from kant_capture import save_json
from kant_metrics import unit, auc


def diagnostic(train, dev):
    # Shape [domain, reasoning family, instance, polarity of operation, layer, channel].
    # Questions and their reversals share the very same causal prefix.
    tr = train.reshape(4, 4, 4, 2, 40, 4096)
    dx = dev.reshape(4, 4, 2, 40, 4096)
    delta = (tr[:, :, :, 0] - tr[:, :, :, 1]).mean(2)

    def norm(a):
        return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)

    means = norm(norm(delta).mean(0))

    def fold(f, ids):
        v = unit(means[ids].sum(0))
        t = np.einsum("abnsld,ld->abnsl", tr, v)[:, ids].reshape(-1, 40)
        d = np.einsum("nsld,ld->nsl", dx[f], v)
        score = ((d - t.mean(0)) / np.maximum(t.std(0), 1e-7)).mean(-1)
        return auc(score[:, 0], score[:, 1])

    return [
        dict(
            familiar=fold(i, list(range(4))),
            unseen=fold(i, [j for j in range(4) if j != i]),
        )
        for i in range(4)
    ]


def read_site(axis, split):
    chunks = []
    for j in range(0, 128 if split == "train" else 32, 32):
        x = np.load(ROOT / f"{axis}_{split}_{j}.npy", mmap_mode="r")
        chunks.append(x[:, 3].astype("f"))
    return np.concatenate(chunks)


if __name__ == "__main__":
    report = {}
    for i, axis in enumerate(KANT_AXES):
        result = diagnostic(read_site(axis, "train"), read_site(axis, "dev"))
        report[axis] = dict(zip(FAMILIES[i], result))
        print(
            axis,
            [np.mean([r[k] for r in result]) for k in ["familiar", "unseen"]],
            report[axis],
        )
    save_json(ROOT / "generalization.json", report)
