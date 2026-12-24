"""Matched inference on independently refreshed recursive masks. No fitting."""

from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import gc
import sys
import os
import time
import numpy as np
import mlx.core as mx
import tree_ground as ground
from tree_cycle import STOP, DICT
from tree_order import DIR as BASE
from tree_tiles import install
from tree_transport import probe, check
from tree_run import engine, worker, steady, save, load, sha, OUT, evaluate

BUDGET = int(os.getenv("TREE_BUDGET", "65536"))
RESULT = BASE / f"answers-{BUDGET}"
ORIGINAL = OUT / "gold"


def identify(name):
    if name == "parent":
        return None, "parent"
    if name in ("dual", "prune", "sibling", "energy"):
        return BASE / f"rec-{BUDGET}", name
    method, arm = name.split("_")
    assert method in ("local", "once")
    return BASE / f"{method}-{BUDGET}", arm


@contextmanager
def model(e, name):
    folder, arm = identify(name)
    if arm == "parent":
        yield
        return
    receipt = load(folder / "complete.json")
    assert receipt["transport"] == sha(folder / "transport.json")
    assert receipt["selection"] == sha(folder / "selection.json")
    with np.load(folder / "masks.npz") as f:
        mask = f["energy" if arm == "energy" else "tree"]
        assert int(mask.sum()) == BUDGET
    identity = e.identity
    e.identity = dict(
        identity,
        build=folder.name,
        transport=receipt["transport"],
        mask=sha(folder / "masks.npz"),
        arm=arm,
        removed=BUDGET,
        runner=sha(Path(__file__)),
        edit=sha(Path("tree_ground.py")),
    )
    try:
        if arm in ("dual", "sibling") and (folder / "delta.npz").exists():
            with install(e, folder, arm, verify=True) as errors:
                save(folder / f"tile-check-{arm}.json", errors)
                yield
        else:
            with patch.object(ground, "G", folder), ground.edit(e, arm):
                yield
    finally:
        e.identity = identity
        gc.collect()
        mx.clear_cache()


def summary():
    with patch.object(ground, "ROOT", RESULT):
        ground.summarize()
    raw = {}
    for f in RESULT.glob("answers-*.json"):
        scores = defaultdict(list)
        for x in load(f):
            scores[x["family"], x["pair"], x["kind"]].append(x["margin"])
        raw[f.stem[8:]] = {k: np.mean(v) for k, v in scores.items()}
    results = {}
    for a, b in [
        ("dual", "once_dual"),
        ("dual", "local_dual"),
        ("local_dual", "local_prune"),
        ("dual", "sibling"),
        ("dual", "prune"),
        ("dual", "energy"),
        ("sibling", "prune"),
    ]:
        if a not in raw or b not in raw:
            continue
        va, vb = raw[a], raw[b]
        by = defaultdict(list)
        for k in va:
            family, item, kind = k
            if kind != "solve":
                continue
            r = (family, item, "retrieve")
            by[family].append(
                (float(va[k] > 0) - float(vb[k] > 0), va[k] - vb[k], va[r] - vb[r])
            )
        values = np.array([np.mean(v, 0) for v in by.values()])
        indexes = np.random.default_rng(20261217).integers(
            0, len(values), (10000, len(values))
        )
        draws = values[indexes].mean(1)
        results[f"{a}-{b}"] = dict(
            mean=values.mean(0).tolist(),
            interval=np.quantile(draws, [0.025, 0.975], axis=0).tolist(),
            wins=[k[1] for k in va if k[-1] == "solve" and va[k] > 0 >= vb[k]],
            losses=[k[1] for k in va if k[-1] == "solve" and va[k] <= 0 < vb[k]],
        )
    save(RESULT / "matched.json", results)


def gold(arms):
    source = load(ORIGINAL / "settings.json")
    assert source["scorer"] == sha(Path("tree_choice.py"))
    spec = dict(
        cases=source["cases"],
        scorer=source["scorer"],
        program=sha(Path(__file__)),
        edit=sha(Path("tree_ground.py")),
        budget=BUDGET,
    )
    settings = RESULT / "settings.json"
    if settings.exists():
        assert load(settings) == spec
    save(settings, spec)
    e = engine("parent")
    e.effort = "off"
    reference = probe(e)
    for name in arms:
        path = RESULT / f"answers-{name}.json"
        if path.exists():
            continue
        start = time.time()
        steady()
        rows = []
        with model(e, name):
            save(RESULT / f"model-{name}.json", e.identity)
            if name != "parent":
                scores = probe(e, reference)
                save(RESULT / f"probe-{name}.json", scores)
            for j, q in enumerate(spec["cases"]):
                if time.time() >= STOP - 5:
                    return
                if j % 40 == 0:
                    steady()
                    print("answer", name, j, round(time.time() - start, 1), flush=True)
                rows.append(ground.measure(e, q))
            if name == "parent":
                assert rows == load(ORIGINAL / "answers-parent.json"), (
                    "Parent replay changed"
                )
        save(path, rows)
        summary()


def g1(name):
    label = f"cycle-{BUDGET}-{name}"
    folder = OUT / label
    if (folder / "seed73/G1_Creative_Animation/result.json").exists():
        return
    if time.time() > STOP - 45:
        return
    e = engine("parent")
    with model(e, name):
        ops = [L.mlp.switch_mlp for L in e.model.model.layers]
        shared = (
            [L.mlp.shared_expert.down_proj for L in e.model.model.layers]
            if identify(name)[1] == "dual"
            else []
        )
        tests = []
        for i in (0, 4, 12, 15, 20, 28, 39):
            tests.extend(check(ops[i].sw, ops[i], i))
        save(folder / "checks.json", dict(rows=tests, model=e.identity))
        # Warm the normal prefill shape on task-independent dictionary inputs.
        # No KV tensor crosses the task boundary.
        steady()
        ids = np.load(DICT / "roots.npy").reshape(-1)
        cache = e.model.make_cache()
        for a, b in [(0, 512), (512, 808), (808, 809)]:
            y = e.model(mx.array(ids[None, a:b]), cache=cache, logits_to_keep=1).logits
            mx.eval(y)
        del cache, y
        gc.collect()
        mx.clear_cache()
        time.sleep(4)
        steady()
        for op in ops + shared:
            op.calls = 0
        print("G1", name, e.stats(), flush=True)
        evaluate(e, label, seed=73, tasks=(1,), until=min(STOP, time.time() + 600))
        counts = dict(switch=[o.calls for o in ops], shared=[o.calls for o in shared])
        save(folder / "calls.json", counts)
        assert all(o.calls > 0 for o in ops + shared)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        with worker():
            if sys.argv[1] == "gold":
                gold(sys.argv[2:])
            else:
                assert sys.argv[1] == "g1"
                g1(sys.argv[2])
