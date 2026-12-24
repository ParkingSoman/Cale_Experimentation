"""Gold-based evaluation, independent of parent agreement. Frozen arms and novel paired answers."""

from contextlib import contextmanager
from collections import defaultdict
import gc
import sys
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
from tree_choice import pairs, measure
from tree_run import engine, worker, OUT, load, save, sha, steady, END
from tree_transport import Projection, SharedEdit, G
from tree_trial import digest
from tree_roots import KEYS
from tree_effect import intervention

ROOT = OUT / "gold"


@contextmanager
def edit(e, arm):
    if arm in ("survivor", "other", "unique", "single"):
        with intervention(e, OUT / "survival-branch", arm):
            yield
        return
    if arm == "parent":
        yield
        return
    if arm == "single256":
        spec = load(OUT / arm / "banks.json")
        assert sha(OUT / arm / "banks.safetensors") == spec["sha256"]
        sw = e.model.model.layers[12].mlp.switch_mlp
        restore = []
        try:
            b = mx.load(str(OUT / arm / "banks.safetensors"))
            for key in KEYS:
                mod = getattr(sw, key)
                for field in ("weight", "scales", "biases"):
                    restore.append((mod, field, getattr(mod, field)))
                    setattr(mod, field, b[f"L12.{key}.{field}"])
            restore.append((sw.down_proj, "bits", sw.down_proj.bits))
            sw.down_proj.bits = spec["down_bits"]
            assert digest(sw) == spec["bank_hashes"]["12"]
            yield
        finally:
            for mod, f, v in restore:
                setattr(mod, f, v)
        return
    assert arm in ("dual", "sibling", "prune", "energy", "layer_energy")
    saved = []
    try:
        pick = load(G / "selection.json")
        assert pick["sha"] == sha(G / "masks.npz")
        with np.load(G / "masks.npz") as f:
            cut = f[arm if arm in ("energy", "layer_energy") else "tree"]
        rec = load(G / "transport.json")
        if arm == "dual":
            assert rec["delta"] == sha(G / "delta.npy")
            delta = mx.array(np.load(G / "delta.npy")).astype(mx.float16)
            mx.eval(delta)
        for i, L in enumerate(e.model.model.layers):
            mlp = L.mlp
            sw = mlp.switch_mlp
            sh = mlp.shared_expert
            saved.append((mlp, sw, sh, sh.down_proj))
            data = None
            if arm in ("dual", "sibling"):
                path = G / f"{arm[0].upper()}{i}.npz"
                assert sha(path) == rec["layers"][i][arm]
                with np.load(path) as f:
                    data = dict(f)
            op = Projection(sw, cut[i], data)
            if arm == "dual":
                op.routing_bias = delta[i, 512:]
                sh["down_proj"] = SharedEdit(sh.down_proj, delta[i, :512])
            mlp["switch_mlp"] = op
            mx.clear_cache()
        yield
    finally:
        for mlp, sw, sh, down in saved:
            mlp["switch_mlp"] = sw
            sh["down_proj"] = down


def summarize():
    scores = {}
    ordered = {}
    for path in sorted(ROOT.glob("answers-*.json")):
        arms = defaultdict(list)
        rows = load(path)
        assert len(rows) == 160
        for r, q in zip(rows, load(ROOT / "settings.json")["cases"], strict=True):
            assert all(r[k] == v for k, v in q.items())
            arms[(r["kind"], r["family"], r["pair"])].append(r["margin"])
        assert all(len(v) == 2 for v in arms.values())
        ordered[path.stem[8:]] = arms
        scores[path.stem[8:]] = {k: np.mean(pair) for k, pair in arms.items()}
    results = {}
    base = scores["parent"]
    for name, v in scores.items():
        stats = {}
        assert v.keys() == base.keys()
        for kind in ("solve", "retrieve"):
            keys = [k for k in base if k[0] == kind]
            gains = [k[2] for k in keys if v[k] > 0 and base[k] <= 0]
            losses = [k[2] for k in keys if v[k] <= 0 and base[k] > 0]
            stats[kind] = dict(
                correct=sum(int(v[k] > 0) for k in keys),
                n=len(keys),
                ties=sum(int(v[k] == 0) for k in keys),
                both_orders_correct=sum(int(min(ordered[name][k]) > 0) for k in keys),
                individual_correct=sum(
                    int(m > 0) for k in keys for m in ordered[name][k]
                ),
                wins=gains,
                losses=losses,
                mean_margin=float(np.mean([v[k] for k in keys])),
                logloss=float(np.logaddexp(0, [-v[k] for k in keys]).mean()),
            )
        results[name] = stats
        print(
            name,
            [
                (s["correct"], s["n"], len(s["wins"]), len(s["losses"]))
                for s in stats.values()
            ],
            flush=True,
        )
    contrasts = {}
    for left, right in [
        *((arm, "parent") for arm in scores if arm != "parent"),
        ("dual", "sibling"),
        ("sibling", "prune"),
        ("dual", "prune"),
        ("dual", "energy"),
        ("prune", "energy"),
        ("prune", "layer_energy"),
        ("layer_energy", "energy"),
        ("other", "survivor"),
        ("single", "unique"),
    ]:
        if not {left, right}.issubset(scores):
            continue
        by = defaultdict(list)
        for k in base:
            kind, fam, item = k
            if kind != "solve":
                continue
            copy = ("retrieve", fam, item)
            a = scores[left]
            b = scores[right]
            by[fam].append(
                [float(a[k] > 0) - float(b[k] > 0), a[k] - b[k] - a[copy] + b[copy]]
            )
        values = np.array([np.mean(v, axis=0) for v in by.values()])
        indices = np.random.default_rng(20261217).integers(
            0, len(values), size=(10000, len(values))
        )
        draws = values[indices].mean(axis=1)
        contrasts[left + "-" + right] = dict(
            mean=values.mean(0).tolist(),
            interval=np.quantile(draws, [0.025, 0.975], axis=0).tolist(),
            wins=[
                k[-1]
                for k in base
                if k[0] == "solve" and scores[left][k] > 0 >= scores[right][k]
            ],
            losses=[
                k[-1]
                for k in base
                if k[0] == "solve" and scores[left][k] <= 0 < scores[right][k]
            ],
        )
    save(ROOT / "summary.json", dict(arms=results, contrasts=contrasts))


def main(arms):
    ex = list(pairs())
    ids = defaultdict(list)
    for r in ex:
        if r["pair"] not in ids[r["family"]]:
            ids[r["family"]].append(r["pair"])
    cases = [r for r in ex if r["pair"] in ids[r["family"]][:2]]
    assert len(cases) == 160 and len(ids) == 20
    spec = dict(
        cases=cases,
        program=sha(Path(__file__)),
        scorer=sha(Path("tree_choice.py")),
        global_masks=sha(G / "masks.npz"),
    )
    if (ROOT / "settings.json").exists():
        assert load(ROOT / "settings.json") == spec
    save(ROOT / "settings.json", spec)
    e = engine("parent")
    e.effort = "off"
    for name in arms:
        f = ROOT / f"answers-{name}.json"
        if f.exists():
            continue
        rows = []
        start = time.time()
        steady()
        with edit(e, name):
            for j, q in enumerate(cases):
                if time.time() >= END - 5:
                    return
                if j % 40 == 0:
                    steady()
                    print("gold", name, j, round(time.time() - start, 2), flush=True)
                rows.append(measure(e, q))
        gc.collect()
        mx.clear_cache()
        assert e.ple.rows_read > 0
        save(f, rows)
        summarize()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with worker():
            main(sys.argv[1:])
    else:
        summarize()
