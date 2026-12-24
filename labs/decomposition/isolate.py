"""Falsify single-expert attribution with the same active identities and order controls."""

from unittest.mock import patch
from stage_bank import Controller, schedule
from runtime import run, load, save
from evidence import trace
from trials import suite


def isolate(e, root):
    folder = root / "frontier" / "impulse"
    out = folder / "isolate"
    if (out / "analysis.json").exists():
        return
    cfg = load(folder / "03-n1-delay0-random0/design.json")
    before = cfg["layers"][0]
    altered = cfg["layers"][2]
    assert [
        (i, set(a) - set(b), set(b) - set(a))
        for i, (a, b) in enumerate(zip(before, altered))
        if a != b
    ] == [(2, {59}, {105})]
    case = next(c for c in suite() if c["id"] == "dev-411-03-programming")
    key = case["id"] + "-on"
    prior = trace(load(folder / "03-n0-delay0-random0" / "dev" / (key + ".json")))[0]
    results = {}
    for label in (
        "base",
        "sorted",
        "inplace",
        "gate_only",
        "bank_only",
        "permute",
        "noop",
        "delay",
        "early_control",
    ):
        path = out / label
        if (path / "result.json").exists():
            results[label] = load(path / "result.json")
            continue
        new = [list(row) for row in before]
        if label in ("sorted", "delay"):
            new = altered
        elif label in ("inplace", "bank_only"):
            new[2][new[2].index(59)] = 105
        elif label == "permute":
            new[2] = [59 if x == 105 else x for x in altered[2]]
        elif label == "noop":
            new[2][:2] = new[2][:2][::-1]
        elif label == "early_control":
            new[2] = list(reversed(new[2]))
        plan = dict(layers=[before, before, new, before, before, before])
        logs = []

        def pulse(ctl, x, **kw):
            if ctl.e.steps:
                return ctl.model(x, **kw)
            if x.size == 1 and ctl.countdown is None and int(x.item()) == ctl.end:
                ctl.countdown = int(label == "delay")
            probe = False
            if ctl.countdown is not None:
                if ctl.countdown == 0:
                    prior_gate = ctl.model.layers[2].mlp.gate.weight
                    ctl.move(2, False)
                    probe = True
                if ctl.countdown == -1:
                    ctl.move(0, False)
                ctl.countdown -= 1
            ctl.pos += x.size
            if not probe:
                return ctl.model(x, **kw)
            m = ctl.model.layers[2].mlp
            bank = m.switch_mlp
            import mlx.core as mx

            prior_after = m.gate.weight
            loc = before[2].index(59)
            if label == "gate_only":
                weight = ctl.store.fetch_expert(
                    "language_model.model.layers.2.mlp.gate.weight", 105
                )
                m.gate.weight = mx.concatenate(
                    [prior_gate[:loc], weight[None], prior_gate[loc + 1 :]]
                )
            elif label == "bank_only":
                m.gate.weight = prior_gate

            def record(h, index):
                ids = index.reshape(-1).tolist()
                z = m.gate(h)
                a = mx.softmax(z, axis=-1, precise=True)
                keep = mx.take_along_axis(a, index, axis=-1)
                weights = keep / keep.sum(axis=-1, keepdims=True)
                logs.append(
                    dict(
                        slots=ids,
                        expert_ids=[new[2][j] for j in ids],
                        normalized=m.norm_topk_prob,
                        raw=mx.take_along_axis(z, index, axis=-1).reshape(-1).tolist(),
                        scores=weights.reshape(-1).tolist(),
                    )
                )
                return bank(h, index)

            m.switch_mlp = record
            try:
                return ctl.model(x, **kw)
            finally:
                m.switch_mlp = bank
                m.gate.weight = prior_after

        print("order control", label, flush=True)
        with patch.object(Controller, "__call__", pulse), schedule(e, plan) as ctl:
            ctl.countdown = None
            if (p := path / "dev" / (key + ".json")).exists():
                import time

                p.rename(path / f"interrupted-{time.time_ns()}.json")
            row = run(e, path / "dev", [case], (True,))[key]
            events = ctl.log
        seq = trace(row)[0]
        results[label] = dict(
            routes=logs,
            passed=row["passed"],
            moves=events,
            divergence=next(
                (i for i, (a, b) in enumerate(zip(prior, seq)) if a != b), None
            ),
            calls=row["turns"][0]["calls"],
            reply=row["turns"][0]["reply"],
        )
        save(path / "result.json", results[label])
    save(out / "analysis.json", results)
