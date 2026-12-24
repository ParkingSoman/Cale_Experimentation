"""Test normalization as a mechanism by intervening on just one layer and timestep."""

from unittest.mock import patch
from stage_bank import Controller, schedule
from runtime import run, load, save
from evidence import trace
from trials import suite


def stable(e, root):
    import mlx.core as mx
    import mlx.nn as nn

    folder = root / "frontier/impulse"
    out = folder / "stable"
    if (out / "analysis.json").exists():
        return
    base = load(folder / "03-n1-delay0-random0/design.json")["layers"][0]
    loc = base[2].index(59)
    results = {}
    for block in ("03", "02"):
        case = next(c for c in suite() if c["id"] == f"dev-411-{block}-programming")
        key = case["id"] + "-on"
        pair = []
        for gate_id in (59, 105):
            path = out / f"{block}-{gate_id}"
            if not (path / "routes.json").exists():
                observed = []

                def pulse(ctl, x, **kw):
                    if (
                        ctl.e.steps
                        or ctl.fired
                        or x.size != 1
                        or int(x.item()) != ctl.end
                    ):
                        return ctl.model(x, **kw)
                    ctl.fired = True
                    m = ctl.model.layers[2].mlp
                    row = ctl.store.fetch_expert(
                        "language_model.model.layers.2.mlp.gate.weight", gate_id
                    )
                    w = mx.concatenate(
                        [m.gate.weight[:loc], row[None], m.gate.weight[loc + 1 :]]
                    )

                    class Normalize(nn.Module):
                        def __call__(self, x):
                            raw = x @ w.T
                            orig = mx.softmax(raw, axis=-1, precise=True)
                            idx = mx.argpartition(orig, kth=-8, axis=-1)[..., -8:]
                            z = mx.take_along_axis(raw, idx, axis=-1)
                            actual = mx.take_along_axis(orig, idx, axis=-1)
                            actual = actual / actual.sum(axis=-1, keepdims=True)
                            scores = mx.softmax(z.astype(mx.float32), axis=-1).astype(
                                raw.dtype
                            )
                            observed.append(
                                dict(
                                    ids=[base[2][i] for i in idx.reshape(-1).tolist()],
                                    raw=z.reshape(-1).tolist(),
                                    original=actual.reshape(-1).tolist(),
                                    stable=scores.reshape(-1).tolist(),
                                )
                            )
                            y = (m.switch_mlp(x, idx) * scores[..., None]).sum(axis=-2)
                            return y + m._shared_expert_scale(x) * m.shared_expert(x)

                    ctl.model.layers[2].mlp = Normalize()
                    try:
                        return ctl.model(x, **kw)
                    finally:
                        ctl.model.layers[2].mlp = m

                print("normalize top eight", block, gate_id, flush=True)
                with (
                    patch.object(Controller, "__call__", pulse),
                    schedule(e, dict(layers=[base] * 6)) as ctl,
                ):
                    ctl.fired = False
                    if (p := path / "dev" / (key + ".json")).exists():
                        import time

                        p.rename(path / f"partial-{time.time_ns()}.json")
                    run(e, path / "dev", [case], (True,))
                save(path / "routes.json", observed)
            pair.append(load(path / "dev" / (key + ".json")))
        results[block] = dict(
            same=trace(pair[0]) == trace(pair[1]),
            passed=[r["passed"] for r in pair],
            calls=[r["turns"][0]["calls"] for r in pair],
            routes=[
                load(out / f"{block}-{gate_id}" / "routes.json")
                for gate_id in (59, 105)
            ],
        )
        save(out / "progress.json", results)
    save(out / "analysis.json", results)
