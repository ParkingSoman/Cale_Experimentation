"""Recursive all-layer coarsening. A new decision sees the model left by the previous one."""

from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import gc
import sys
import time
import numpy as np
import mlx.core as mx
import tree_global as scan
import tree_parent as fold
import tree_roots as roots
from tree_run import OUT, load, save, sha, worker, END
from tree_transport import Projection, SharedEdit

BASE = OUT / "recursive"
SOURCE = scan.G
DICT = scan.ROOT
STOP = END + 90 * 60
SHAPE = (40, 256, 512)
CHUNK = fold.CHUNK


def decode(blocks, n):
    return blocks.transpose(1, 0, 2).reshape(512, -1)[:, :n].astype("f")


def encode(matrix):
    pad = (-matrix.shape[1]) % CHUNK
    return (
        np.pad(matrix, ((0, 0), (0, pad)))
        .reshape(512, -1, CHUNK)
        .transpose(1, 0, 2)
        .astype("f2")
    )


def compose(old, added, prev, new):
    """Current kept rows carry new removals and every write those removals inherited."""
    assert not (old & added).any()
    both = old | added
    assert not new[both].any() and not prev[old].any()
    result = np.zeros((len(old), both.sum()), "f")
    result[:, added[both]] = new
    result[:, old[both]] = prev + new @ prev[added]
    result[both] = 0
    return result


class Bank:
    def __init__(self, cycle, i):
        self.cycle = cycle
        self.i = i
        self.cut = cycle.cut[i]
        self.loaded = {}

    def data(self, kind):
        if kind not in self.loaded:
            self.loaded[kind] = self.cycle.data(self.i, kind)
        return self.loaded[kind]

    def previous(self, e, kind):
        count = int(self.cut[e].sum())
        if not count:
            return np.empty((512, 0), "f")
        z = self.data(kind)
        return decode(z["blocks"][z["index"][e, : ((count + 15) // 16)]], count)

    def inherit(self, ids, write):
        # Each old dropped column contributes B to the surviving physical writes.
        if not self.cut[ids].any():
            return write
        z = self.data("D")
        ix = z["index"][ids]
        n = int((self.cut[ids].sum(1).max() + 15) // 16)
        b = z["blocks"][ix[:, :n]].transpose(0, 2, 1, 3).reshape(len(ids), 512, n * 16)
        idx = mx.array(z["channels"][ids, : n * 16])
        discarded = mx.take_along_axis(write, idx[..., None], axis=1)
        return write + mx.array(b).astype(mx.float32) @ discarded

    def compose(self, mask, updates, kind):
        output = {}
        for e in np.flatnonzero((mask | self.cut).any(1)):
            old, added = self.cut[e], mask[e]
            if not old.any():
                output[e] = updates[e]
                continue
            prev = self.previous(e, kind)
            if not added.any():
                output[e] = encode(prev)
                continue
            new = decode(updates[e], int(added.sum()))
            full = compose(old, added, prev, new)
            packed = encode(full)
            assert np.isfinite(packed).all()
            # Compare a random surviving activation through two sequential maps
            # against one packed map. The reference never uses a deleted read.
            u = self.cycle.rng.standard_normal((3, 512)).astype("f")
            u[:, old | added] = 0
            v = u.copy()
            v[:, added] = u @ new
            v[:, old] = v @ prev
            test = u @ decode(packed, int((old | added).sum()))
            ref = v[:, old | added]
            error = float(np.linalg.norm(test - ref) / max(np.linalg.norm(ref), 1e-5))
            assert error < 0.005, (self.i, e, error)
            self.cycle.error = max(self.cycle.error, error)
            self.cycle.composed += 1
            self.cycle.redirected += int(np.any(prev[added] != 0, axis=1).sum())
            output[e] = packed
        return output


class Cycle:
    def __init__(self, previous=None, local=False):
        self.previous = previous
        self.local = local
        self.depth = 13 if local else 40
        self.cut = np.zeros(SHAPE, bool)
        self.delta = np.zeros((40, 768, 2048), "f")
        self.error = self.composed = self.redirected = 0
        self.rng = np.random.default_rng(20261217)
        if previous is not None:
            self.record = load(previous / "transport.json")
            assert self.record["selection"] == sha(previous / "masks.npz")
            assert self.record["delta"] == sha(previous / "delta.npy")
            with np.load(previous / "masks.npz") as z:
                self.cut = z["tree"]
            self.delta = np.load(previous / "delta.npy")

    def shared(self, i):
        return self.delta[i, :512]

    def eligible(self, i):
        return not self.local or i == 12

    def bank(self, i):
        return Bank(self, i) if self.cut[i].any() else None

    def data(self, i, kind):
        f = self.previous / f"{kind}{i}.npz"
        assert sha(f) == self.record["layers"][i]["dual" if kind == "D" else "sibling"]
        with np.load(f) as z:
            return dict(z)

    def live_model(self):
        net, ple = roots.lazy()
        for i, L in enumerate(net.layers[: self.depth]):
            sw = L.mlp.switch_mlp
            s = L.mlp.shared_expert
            data = self.data(i, "D") if self.cut[i].any() else None
            op = Projection(sw, self.cut[i], data)
            delta = mx.array(self.delta[i].astype("f2"))
            op.routing_bias = delta[512:]
            s["down_proj"] = SharedEdit(s.down_proj, delta[:512])
            L.mlp["switch_mlp"] = op
        return net, ple

    def refresh(self, tmp):
        net, ple = self.live_model()
        with (
            patch.object(roots, "lazy", return_value=(net, ple)),
            patch.object(roots, "OUT", tmp),
        ):
            roots.capture(16384, self.depth, context=True)
        del net, ple
        gc.collect()
        mx.clear_cache()
        root = tmp / "roots16384"
        assert sha(DICT / "roots.npy") == sha(root / "roots.npy")
        counts = []
        for i in range(self.depth):
            with np.load(root / f"L{i}.npz") as z, np.load(DICT / f"L{i}.npz") as base:
                counts.append(
                    int(
                        np.any(
                            np.sort(z["ix"], 1) != np.sort(base["ix"], 1), axis=1
                        ).sum()
                    )
                )
        return root, counts


def scores(src, local, key="score"):
    y = np.full(SHAPE, 1e35, "f")
    for i in [12] if local else range(40):
        with np.load(src / f"L{i}.npz") as f:
            y[i] = f[key]
    return y


def stage(name, target, previous=None, local=False):
    dest = BASE / name
    dest.mkdir(parents=True, exist_ok=True)
    files = [
        "tree_cycle.py",
        "tree_parent.py",
        "tree_global.py",
        "tree_roots.py",
        "tree_transport.py",
        "tree_metal.py",
        "tree_conditional.py",
    ]
    config = dict(
        target=target,
        local=local,
        previous=previous.name if previous else None,
        previous_sha=sha(previous / "transport.json") if previous else None,
        dictionary=sha(DICT / "roots.npy"),
        inputs=sha(SOURCE / "source.json"),
        source={f: sha(Path(f)) for f in files},
    )
    if (dest / "config.json").exists():
        assert load(dest / "config.json") == config, (
            "Changed build. Use a separate destination."
        )
        if (dest / "complete.json").exists():
            assert (
                sha(dest / "transport.json")
                == load(dest / "complete.json")["transport"]
            )
            return dest
    save(dest / "config.json", config)
    start = time.monotonic()
    cycle = Cycle(previous, local)
    with TemporaryDirectory(dir=BASE) as tmp:
        tmp = Path(tmp)
        initial = scores(SOURCE, local)
        if previous is None:
            root = DICT
            values = initial
            drift = []
        else:
            root, drift = cycle.refresh(tmp)
            print(
                "refreshed",
                name,
                sum(drift),
                round(time.monotonic() - start, 2),
                flush=True,
            )
            with patch.object(scan, "ROOT", root), patch.object(scan, "G", tmp / "new"):
                scan.scan(cycle.depth, cycle)
            values = scores(tmp / "new", local)
            assert np.all(values[cycle.cut] > 1e34)
        count = target - int(cycle.cut.sum())
        assert count > 0
        add = scan.global_mask(values, count)
        assert not (add & cycle.cut).any() and values[add].max() < 1e34
        total = cycle.cut | add
        once = scan.global_mask(initial, target)
        energy = scan.global_mask(scores(SOURCE, local, "energy"), target)
        assert total.sum() == energy.sum() == target
        if local:
            assert total[12].sum() == target
        np.savez_compressed(
            dest / "masks.npz", tree=total, increment=add, energy=energy, oneshot=once
        )
        np.save(dest / "cost.npy", values)
        selection = dict(
            sha=sha(dest / "masks.npz"),
            cost=sha(dest / "cost.npy"),
            target=target,
            increment=count,
            max_cut=float(values[add].max()),
            min_kept=float(values[~total].min()),
            per_layer=total.sum((1, 2)).tolist(),
            affected=int(total.any(2).sum()),
            empty=int(total.all(2).sum()),
            replacements=int((total & ~once).sum()),
            same_energy=int((total & energy).sum()),
            routes_changed=drift,
        )
        save(dest / "selection.json", selection)
        print("selected", name, selection, flush=True)
        with patch.object(fold, "ROOT", root), patch.object(fold, "G", dest):
            fold.fit(cycle)
    record = load(dest / "transport.json")
    assert sum(r["cumulative"] for r in record["layers"]) == target
    summary = dict(
        transport=sha(dest / "transport.json"),
        selection=sha(dest / "selection.json"),
        redirected_both_arms=cycle.redirected,
        compositions_both_arms=cycle.composed,
        max_composition_error=cycle.error,
        seconds=time.monotonic() - start,
    )
    save(dest / "complete.json", summary)
    print("complete", name, summary, flush=True)
    return dest


def check():
    rng = np.random.default_rng(73)
    for n, p, q in [(512, 65, 37), (512, 500, 12), (512, 1, 2)]:
        ix = rng.permutation(n)
        old = np.isin(np.arange(n), ix[:p])
        added = np.isin(np.arange(n), ix[p : p + q])
        b = rng.normal(size=(n, p))
        b[old] = 0
        c = rng.normal(size=(n, q))
        c[old | added] = 0
        full = compose(old, added, b, c)
        w = rng.normal(size=(n, 17))
        before = w.copy()
        before += b @ w[old]
        before += c @ before[added]
        after = w + full @ w[old | added]
        keep = ~(old | added)
        np.testing.assert_allclose(before[keep], after[keep], rtol=1e-5, atol=2e-5)
        assert not full[~keep].any()
    print("composition tests passed", flush=True)


if __name__ == "__main__":
    check()
    if len(sys.argv) > 1:
        with worker():
            for arg in sys.argv[1:]:
                if time.time() > STOP - 45:
                    break
                prefix, amount = arg.split("-")
                n = int(amount)
                assert prefix in ("rec", "local", "once")
                prev = (
                    None
                    if prefix == "once" or n == 16384
                    else BASE / f"{prefix}-{n // 2}"
                )
                stage(arg, n, prev, prefix == "local")
                gc.collect()
                mx.clear_cache()
