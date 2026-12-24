"""Long autonomous work and independent nonlinear dictionary replay for the online comparison."""

import sys
import hashlib
from unittest.mock import patch
import numpy as np
import mlx.core as mx
from tree_live_basis import LIVE, ROOT
from tree_run import engine, steady, worker, save, evaluate, load
from tree_cycle import STOP
from tree_tiles import install
import tree_repeat as task
import time


def identify(name):
    if name == "parent":
        return None, "parent"
    if name in ("dynamic", "frozen", "coact"):
        return LIVE / f"{name}-65536", "dual"
    assert name in ("prune", "energy", "sibling")
    return LIVE / "dynamic-65536", name


def snapshot(e, ids, base=None):
    xs = []
    layers = e.model.model.layers
    originals = [layer.mlp for layer in layers]

    def wrap(mlp):
        def operate(x):
            ans = mlp(x)
            p = mx.softmax(mlp.gate(x), axis=-1, precise=True)
            ix = mx.argpartition(p, kth=-8, axis=-1)[..., -8:]
            xs.append((x, ans, ix))
            return ans

        return operate

    try:
        for layer, m in zip(layers, originals, strict=True):
            layer["mlp"] = wrap(m)
        y = e.model(ids, cache=e.model.make_cache(), logits_to_keep=1).logits
        mx.eval(y, *(v for row in xs for v in row))
    finally:
        for layer, m in zip(layers, originals, strict=True):
            layer["mlp"] = m
    assert len(xs) == 40
    if base is None:
        return xs
    rows = []
    for i, ((x, y, ix), (x0, y0, ix0)) in enumerate(zip(xs, base, strict=True)):
        same = originals[i](x0)

        def norm(a):
            return float(mx.sum(a.astype(mx.float32) ** 2).item())

        ref = norm(y0)
        routes = np.sort(np.asarray(ix), -1)
        old = np.sort(np.asarray(ix0), -1)
        rows.append(
            dict(
                layer=i,
                ref=ref,
                fixed=norm(same.astype(mx.float32) - y0),
                propagated=norm(y.astype(mx.float32) - y0),
                input=norm(x.astype(mx.float32) - x0),
                base_input=norm(x0),
                changed=int(np.any(routes != old, -1).sum()),
                output_sha=hashlib.sha256(
                    np.asarray(y.astype(mx.float32)).tobytes()
                ).hexdigest(),
            )
        )
    return rows


def drift(labels):
    e = engine("parent")
    inputs = np.load(ROOT / "roots.npy")
    for part in (0, 1):
        ids = mx.array(inputs[[3 + part * 51, 36 + part * 51]])
        base = snapshot(e, ids)
        for label in labels:
            folder = LIVE / label
            folder.mkdir(exist_ok=True)
            steady()
            arm = (
                task.model(e, label)
                if label in ("parent", "sibling", "prune", "energy")
                else install(e, folder, "dual")
            )
            with arm:
                rows = snapshot(e, ids, base)
            save(folder / f"drift{part}.json", rows)
            print("drift", part, label, sum(r["changed"] for r in rows), flush=True)
    for label in labels:
        folder = LIVE / label
        rows = load(folder / "drift0.json") + load(folder / "drift1.json")
        sums = {k: sum(r[k] for r in rows) for k in rows[0] if k != "output_sha"}
        save(
            folder / "drift.json",
            dict(
                count=40 * 512,
                changed=sums["changed"],
                relative_fixed=sums["fixed"] / sums["ref"],
                relative_propagated=sums["propagated"] / sums["ref"],
                relative_input=sums["input"] / sums["base_input"],
                output_sha=hashlib.sha256(
                    "".join(r["output_sha"] for r in rows).encode()
                ).hexdigest(),
            ),
        )


if __name__ == "__main__":
    kind, *names = sys.argv[1:]
    with (
        worker(),
        patch.object(task, "identify", identify),
        patch.object(task, "RESULT", LIVE / "answers"),
    ):
        if kind == "g1":
            task.g1(names[0])
        elif kind == "gold":
            task.gold(names)
        elif kind == "drift":
            drift(names)
        else:
            assert kind == "g4"
            if time.time() < STOP - 45:
                e = engine("parent")
                for name in names:
                    if time.time() >= STOP - 45:
                        break
                    steady()
                    with task.model(e, name):
                        evaluate(
                            e,
                            f"cycle-65536-{name}",
                            seed=73,
                            tasks=(4,),
                            until=min(time.time() + 360, STOP - 8),
                        )
