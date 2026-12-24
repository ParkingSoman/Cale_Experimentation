"""Follow up only on three failed word-level candidates. No held-out access."""

import numpy as np
import json
from bridge import (
    OUT,
    resident,
    feature,
    diagnose,
    save_json,
    build,
    PILOT,
    pilot,
    KANT_AXES,
    digest,
)
from head_fit import project
from kant_metrics import unit

eng = resident()
axes = KANT_AXES[1:]
dev = {a: [p for p in build("dev", 1) if p.axis == a] for a in axes}
base = {a: feature(a) for a in axes}
balanced = {}
for a in axes:
    src = OUT / f"{a}_balanced.npz"
    d = dict(np.load(src))
    assert digest(src) == json.loads(src.with_suffix(".json").read_text())["sha"]
    balanced[a] = dict(**d, axis=a + "_balanced", sha=digest(src))
    projected = project(eng, d["v"])
    np.savez(
        OUT / f"{a}_model.npz",
        v=unit(projected),
        scale=d["gap"] * np.linalg.norm(projected, axis=1),
        source=digest(src),
        verified=False,
    )
    path = OUT / f"{a}_diagnostic.json"
    if not path.exists():
        save_json(path, diagnose(eng, [dev[a][i] for i in PILOT[:4]], base[a]))
for i, region, mode, s in [
    (0, "start", "add", 1.5),
    (1, "word", "clamp", 1.25),
    (2, "last", "add", 1.5),
]:
    a = axes[i]
    pilot(eng, dev[a], base[a], region, mode, s)
for fam, regions, mode, s in [
    (balanced, ["near", "word", "both"], "add", 1.5),
    (base, ["span"] * 3, "add", 0.8),
    (balanced, ["word"] * 3, "clamp", 1.25),
    (base, ["near", "near", "both"], "add", 1.5),
    (balanced, ["start", "near", "last"], "add", 2.5),
]:
    for a, r in zip(axes, regions):
        pilot(eng, dev[a], fam[a], r, mode, s)
