"""Compare matched donor swaps of the selected, random and complementary head groups."""

import numpy as np
from head_capture import ROOT
from head_probe import forward, regions, bank
from kant_capture import HERE, digest, open_teacher, check_identity, inputs, save_json
from kant_pairs import KANT_AXES, build
from kant_metrics import SEED
from qualify_kant import PILOT


def groups(mask, heads, seed):
    rng = np.random.default_rng(seed)
    random = np.zeros_like(mask)
    for idx, n in enumerate(heads):
        blocks = mask[idx].reshape(n, -1)
        assert np.all(blocks == blocks[:, 0:1])
        random[idx] = np.repeat(rng.permutation(blocks[:, 0]), blocks.shape[1])
    return {"selected": mask, "random": random, "complement": ~mask}


def swaps(eng, dev, arms):
    import mlx.core as mx

    results = {k: [] for k in ["clean", *arms]}
    for start in range(0, len(dev), 2):
        rows = inputs(eng, dev[start : start + 2])
        mask = regions(rows)["evidence"]
        order = np.argsort([len(r[0]) for r in rows], kind="stable")
        donor = mx.array(np.argsort(order)[order ^ 1].astype(np.int32))
        clean = {}

        def capture(idx, z, n):
            clean[idx] = z
            return z

        results["clean"].extend(forward(eng, rows, capture).tolist())
        gate = mx.array(mask[order, ..., None])
        for k, selected in arms.items():
            choice = mx.array(selected)

            def swap(idx, z, n):
                return mx.where(gate & choice[idx], clean[idx][donor], z)

            results[k].extend(forward(eng, rows, swap).tolist())
        clean.clear()
    direction = np.array([p.polarity for p in dev])[:, None] * np.array([1, -1])
    metrics = {}
    for k in arms:
        shift = (np.array(results["clean"]) - results[k]).reshape(-1, 2) * direction
        metrics[k] = dict(
            mean_shift=float(shift.mean()),
            prompts=int((shift > 0).sum()),
            pairs=int((shift > 0).all(1).sum()),
        )
    return dict(margins=results, metrics=metrics)


def main():
    eng = open_teacher()
    check_identity(eng)
    heads = [n for _, _, n in bank(eng)]
    for i, axis in enumerate(KANT_AXES):
        path = ROOT / "sparse" / f"{axis}_word_4.npz"
        dev = [p for p in build("dev", 1) if p.axis == axis]
        seed = SEED + i
        arms = groups(np.load(path)["mask"], heads, seed)
        out = swaps(eng, [dev[j] for j in PILOT[:4]], arms)
        print(axis, out["metrics"], flush=True)
        save_json(
            path.with_suffix(".groups.json"),
            dict(
                seed=seed,
                source=digest(HERE / "head_groups.py"),
                candidate=digest(path),
                indices=list(PILOT[:4]),
                **out,
            ),
        )


if __name__ == "__main__":
    main()
