"""Matched within-expert survivor tests. Intervene on packed channels and restore."""

from contextlib import contextmanager
from pathlib import Path
import numpy as np
import mlx.core as mx
from tree_run import worker, sha, load, save
from rung_rank import RANK
from rung_math import HOME
from rung_fold import selection
from rung_run import build, freeze, digest, parse
from rung_long import long_work


def matched(rule, cut):
    # Pair a consensus survivor with a survivor unique to the model under test.
    # Match exactly on expert + layer and within 10% on original routed write energy.
    live = ~selection(rule, cut)
    other = ~selection("guided" if rule == "blind" else "blind", cut)
    rows = []
    for i in range(40):
        path = RANK / f"L{i}.npz"
        if sha(path) != load(path.with_suffix(".json"))["hash"]:
            raise ValueError(path)
        with np.load(path) as f:
            norm = f["energy"]
            val = f["value"]
        for e in range(256):
            common = np.flatnonzero(live[i, e] & other[i, e])
            unique = np.flatnonzero(live[i, e] & ~other[i, e])
            if not len(common) or not len(unique):
                continue
            a = norm[e, common]
            b = norm[e, unique]
            keys = np.argsort(b)
            k = np.searchsorted(b[keys], a)
            near = np.clip(np.stack([k - 1, k], 1), 0, len(keys) - 1)
            rel = b[keys[near]] / np.maximum(a[:, None], 1e-25)
            error = np.abs(rel - 1)
            pick = np.where(error.min(1) <= 0.1, val[e, common], -1).argmax()
            if error[pick].min() > 0.1:
                continue
            u = unique[keys[near[pick, error[pick].argmin()]]]
            c = common[pick]
            rows.append((i, e, int(c), int(u), float(norm[e, c]), float(norm[e, u])))
    if not rows:
        raise ValueError("No matched carriers")
    return live, rows


@contextmanager
def intervention(e, live, rows, which):
    saved = []
    try:
        for i, layer in enumerate(e.model.model.layers):
            op = layer.mlp.switch_mlp
            saved.append((op, op.active))
            active = np.asarray(op.active).copy()
            for j, expert, c, u, _, _ in rows:
                if i != j:
                    continue
                unit = c if which == "common" else u
                assert live[i, expert, unit]
                position = live[i, expert, :unit].sum()
                active[expert].flat[np.flatnonzero(active[expert])[position]] = False
            op.active = mx.array(active)
        yield
    finally:
        for op, original in saved:
            op.active = original


def run(a):
    dest = HOME / "runs" / f"{a.cut}-{a.rule}-{a.arm}"
    live, rows = matched(a.rule, a.cut)
    e = build(a.rule, a.cut, a.arm, dest)
    path = dest / "necessity"
    save(path / "pairs.json", rows)
    before = [
        digest(dict(active=b.mlp.switch_mlp.active, **b.mlp.switch_mlp.tensors))
        for b in e.model.model.layers
    ]
    long_work(e, dest, a.tasks, a.seed)
    for arm in ("common", "unique", "restored"):
        d = path / arm
        freeze(
            d,
            dict(
                model=sha(dest / "frozen.json"),
                units=sha(path / "pairs.json"),
                code=sha(Path(__file__)),
                arm=arm,
            ),
        )
        if arm == "restored":
            for i, b in enumerate(e.model.model.layers):
                op = b.mlp.switch_mlp
                assert digest(dict(active=op.active, **op.tensors)) == before[i]
            long_work(e, d, a.tasks, a.seed)
        else:
            with intervention(e, live, rows, arm):
                long_work(e, d, a.tasks, a.seed)


if __name__ == "__main__":
    with worker():
        run(parse())
