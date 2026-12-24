"""Freeze survival depth and energy-matched intervention lists without loading evaluation data."""

from pathlib import Path
from unittest.mock import patch
import sys
import time
import numpy as np
import mlx.core as mx
import tree_metal as m
from tree_roots import worker, OUT, lazy, array, save, sha
from tree_run import steady, load
from tree_lineage import ancestry, ROOT
from contextlib import nullcontext


def masks(inside, energy, length, maximum=32):
    """Greedy nearest within common support. Each channel participates at most once."""
    s = np.log(np.maximum(energy, 1e-30))
    length_log = np.log(np.maximum(length, 1e-30))
    a = np.flatnonzero(inside)
    b = np.flatnonzero(~inside)
    de = np.abs(s[a, None] - s[b])
    dl = np.abs(length_log[a, None] - length_log[b])
    x, y = np.nonzero((de <= np.log(1.05)) & (dl <= np.log(1.1)))
    keep = np.zeros(len(s), bool)
    cut = keep.copy()
    n = 0
    for k in np.argsort(2 * de[x, y] + dl[x, y], kind="stable"):
        u, v = a[x[k]], b[y[k]]
        if keep[u] or cut[v]:
            continue
        keep[u] = cut[v] = True
        n += 1
        if n >= maximum:
            break
    return keep, cut


def matching(record):
    energy = record["energy"]
    length = record["length"]
    inside = np.zeros_like(energy, dtype=bool)
    np.put_along_axis(inside, record["w128"].astype("i"), True, axis=1)
    a, b = [
        np.stack(v)
        for v in zip(
            *(
                masks(y, e, length_log)
                for y, e, length_log in zip(inside, energy, length)
            )
        )
    ]
    ones = np.zeros_like(inside)
    np.put_along_axis(ones, record["once"].astype("i"), True, axis=1)
    assert not (a & b).any() and (a <= inside).all() and not (b & inside).any()
    assert np.array_equal(a.sum(1), b.sum(1))
    return dict(survivor=a, other=b, unique=inside & ~ones, single=ones & ~inside)


def characterize(net, i, root, path):
    original = m.compile_batch
    collected = []

    def collect(gate, up, write, x, w, p, parent, readers, width, *args, **kwargs):
        g = x @ m.tr(gate)
        u = x @ m.tr(up)
        size, c, f, r, z = m.stats(g, u, w, p, gate @ m.tr(parent))
        length = m.norm(write)
        energy = (size * length) ** 2
        density = mx.sum((c * c * f + r * r) * (1 - mx.eye(512)), axis=-1)
        cost = energy / (1 + density)
        order = mx.argsort(-cost, axis=-1)
        one = mx.sort(order[:, :128], axis=1)
        fan = (
            mx.sum((m.unit(write) @ m.tr(readers)) ** 2, axis=-1)
            if readers is not None
            else mx.zeros_like(length)
        )
        strength = mx.sum(z**4, axis=1)
        payload = [energy, length, density, one, fan, strength]
        mx.eval(*payload)
        collected.append([array(v) for v in payload])
        return original(
            gate, up, write, x, w, p, parent, readers, width, *args, **kwargs
        )

    with np.load(root / f"L{i}.npz") as z:
        hist = np.bincount(z["ix"].ravel(), minlength=256)
        inverse = np.argsort(np.argsort(hist, kind="stable"))
    with patch.object(m, "compile_batch", collect):
        history = m.fold_layer(net, i, root, 128, "family", bits=4)
    d = {f"w{h.shape[-1]}": h for h in history}
    for k, v in zip(
        ("energy", "length", "density", "once", "read", "concentration"),
        zip(*collected),
    ):
        d[k] = np.concatenate(v, axis=0)[inverse].astype("i2" if k == "once" else "f")
    d.update(matching(d))
    d["counts"] = hist
    np.savez(path, **d)
    return d


def summarize(d):
    e = d["energy"].astype("d")
    people = d["survivor"]
    control = d["other"]
    full = np.zeros_like(people)
    np.put_along_axis(full, d["w128"].astype("i"), True, axis=1)

    def avg(k, where):
        return float(d[k][where].mean())

    mag = np.zeros_like(people)
    np.put_along_axis(mag, np.argsort(-e, axis=1)[:, :128], True, axis=1)
    return dict(
        pairs=int(people.sum()),
        unmatched=int((people.sum(1) == 0).sum()),
        survival_share=float(e[full].sum() / e.sum()),
        energy_overlap=float((full & mag).sum() / full.sum()),
        one_overlap=float(1 - d["unique"].sum() / full.sum()),
        relative_energy=float(e[people].sum() / e[control].sum()),
        matched_share=float(e[people].sum() / e.sum()),
        means={
            k: [avg(k, people), avg(k, control)]
            for k in ("length", "density", "read", "concentration")
        },
    )


def run(version):
    root = ROOT if version == "branch" else OUT / "roots32768"
    assert not load(root / "complete.json")["diagnostic"]
    folder = OUT / f"survival-{version}"
    folder.mkdir(exist_ok=True, parents=True)
    header = dict(
        roots=sha(root / "complete.json"),
        files={
            x: sha(Path(x))
            for x in (
                "tree_survival.py",
                "tree_metal.py",
                "tree_lineage.py",
                "tree_math.py",
            )
        },
    )
    if (folder / "source.json").exists():
        assert load(folder / "source.json") == header
    save(folder / "source.json", header)
    net, _ = lazy()
    start = time.monotonic()
    rows = []
    with ancestry() if version == "branch" else nullcontext():
        for i in range(40):
            f = folder / f"L{i}.npz"
            if f.exists():
                with np.load(f) as p:
                    d = dict(p)
            else:
                steady()
                d = characterize(net, i, root, f)
            r = summarize(d)
            r.update(layer=i, sha=sha(f))
            rows.append(r)
            print(
                "depth",
                i,
                r["pairs"],
                round(r["relative_energy"], 4),
                round(r["one_overlap"], 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            save(folder / "stats.json", rows)
            # The next layer needs the preceding shared write, never its routed bank.
            net.layers[i].mlp["switch_mlp"] = None
            mx.clear_cache()
    save(
        folder / "complete.json",
        dict(count=len(rows), stats=sha(folder / "stats.json")),
    )


if __name__ == "__main__":
    with worker():
        assert sys.argv[1] in ("branch", "family")
        run(sys.argv[1])
