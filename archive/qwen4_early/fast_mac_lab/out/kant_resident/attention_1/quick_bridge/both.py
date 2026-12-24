"""Only development data. Compare original head directions with matched controls."""

from bridge import (
    OUT,
    resident,
    feature,
    build,
    PILOT,
    KANT_AXES,
    fixed,
    causal_metrics,
    save_json,
    load,
    select,
    HEADS,
    pilot,
)
from kant_metrics import SEED, unit
import numpy as np

indices = [4, 5, 14, 15, 18, 19, 24, 25]
assert not set(indices) & set(PILOT)
assert not {i // 4 for i in indices} & {i // 4 for i in PILOT}
eng = resident()
for i, region, scale in [(2, "both", 1.5), (1, "both", 1.5)]:
    a = KANT_AXES[i]
    dev = [p for p in build("dev", 1) if p.axis == a]
    f = feature(a)
    if i == 1:
        pilot(eng, dev, f, region, "add", scale)
        import json
        from qualify_kant import promising

        if not promising(
            json.loads((OUT / f"{a}_both_add_1.5.json").read_text())["stages"][-1]
        ):
            continue
    ps = [dev[j] for j in indices]
    rng = np.random.default_rng(SEED + i)
    flips = np.concatenate([rng.permutation([1, -1] * 8) for _ in range(4)]).repeat(2)
    z = load(a, "train", "word")
    shuffle = select((z[:, 0] - z[:, 1]) * flips[:, None, None].astype("f"), HEADS, 4)[
        0
    ]
    del z
    random = unit(rng.standard_normal(f["v"].shape).astype("f") * f["mask"])
    for label, v in [("axis", f["v"]), ("random", random), ("shuffle", shuffle)]:
        dest = OUT / f"repeat_both_{a}_{label}.json"
        if dest.exists():
            continue
        m = fixed(eng, ps, f, region, "add", scale, v)
        metrics = causal_metrics(ps, m)
        save_json(
            dest,
            dict(
                margins=m,
                metrics=metrics,
                indices=indices,
                seed=SEED + i,
                region=region,
                scale=scale,
                sha=f["sha"],
            ),
        )
        print(a, label, metrics, flush=True)
