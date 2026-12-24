"""A finite-response branch test with actual recurrent, attention, and MoE readers."""

from pathlib import Path
import numpy as np
import mlx.core as mx
from rung_capture import block, D
from tree_roots import array
from tree_run import save, sha
from tree_transport import Projection, SharedEdit
from rung_math import endpoint


def directions(a, residual, gain):
    # Damped inverse of the four-stream injection into this reader, for
    # proposing directions only. Replays below measure their actual effects.
    inv = gain / (gain**2 + np.mean(gain**2))
    gram = a.T @ a
    gram.flat[:: 1 + len(gram)] += max(np.trace(gram) / len(gram), 1e-12)
    return np.linalg.solve(gram, a.T @ (residual * inv)).astype("f")


def summary(samples, scale, sl):
    return np.concatenate(
        [(v[sl, 3::4] / scale[k]).ravel() for k, v in samples.items()]
    )


class Branch:
    """Replace drops in two blocks together. All other writes stay fixed."""

    def __init__(self, folder, mask, deploy=True):
        self.deploy = deploy
        self.folder = folder
        self.mask = mask
        self.layers = {}
        self.old = {}

    def before(self, i, b, stream):
        if 17 <= i <= 22:
            self.layers[i] = b
        if i == 17:
            if stream.probe:
                self.h = stream.small_h
                self.ids = mx.array(stream.small_ids)
            else:
                self.h = mx.array(array(stream.hidden[:16]).copy()).astype(
                    stream.hidden.dtype
                )
                self.ids = mx.array(stream.ids[:16])
        if i in (18, 19):
            self.old[i] = b.mlp.switch_mlp
        if i == 22:
            print("measuring branch", flush=True)
            self.run()
            self.layers.clear()
            self.old.clear()
            del self.h, self.ids

    def after(self, i, b, op):
        pass

    def finish(self):
        return self.record

    def path(self, mode="sibling", delta=None, early=False):
        traces = {}
        h = self.h
        for i, b in self.layers.items():
            mlp = b.mlp
            sw = mlp.switch_mlp
            shared = mlp.shared_expert
            down = shared.down_proj
            seen = []

            def watch(x):
                seen.append(x)
                return down(x)

            if i in self.old and mode != "sibling":
                op = self.old[i]
                mlp["switch_mlp"] = (
                    op if mode == "original" else Projection(op, self.mask[i])
                )
            if i == 17:
                if delta is None:
                    shared["down_proj"] = watch
                elif early:

                    def prefix(x):
                        return down(x) + (mx.arange(x.shape[1])[None, :, None] < 64) * (
                            x @ delta.astype(x.dtype)
                        )

                    shared["down_proj"] = prefix
                else:
                    shared["down_proj"] = SharedEdit(down, delta)
            try:
                h, s = block(b, h, self.ids)
                mx.eval(h)
                if i == 17 and mode == "original":
                    a = seen[0] * mlp._shared_expert_scale(s["x"])
                    self.a = (
                        array(a.astype(mx.float32))[::2].reshape(-1, a.shape[-1]).copy()
                    )
                    self.inj = array(s["mi"].astype(mx.float32))[::2].reshape(-1, 4)
                if i == 20 and mode == "original":
                    gain = (
                        array(s["mgain"].astype(mx.float32))
                        .reshape(16, -1, 4, D)[::2]
                        .reshape(-1, 4, D)
                    )
                    self.gain = (gain * self.inj[..., None]).sum(1).mean(0)
                if i >= 19:
                    for k, v in (
                        ("heads", s["heads"]),
                        ("router", mlp.gate(s["x"])),
                        ("shared", s["shared"]),
                        ("input", s["x"]),
                    ):
                        traces[f"{i}-{k}"] = (
                            array(v.astype(mx.float32)).reshape(16, 128, -1).copy()
                        )
            finally:
                mlp["switch_mlp"] = sw
                shared["down_proj"] = down
        return traces

    def run(self):
        self.folder.mkdir(exist_ok=True, parents=True)
        train = slice(None, None, 2)
        test = slice(1, None, 2)
        ref = self.path("original")
        scale = {
            k: np.maximum(np.sqrt(np.mean(v[train] ** 2) * v.shape[-1]), 1e-12)
            for k, v in ref.items()
        }

        def errors(t):
            return {
                k: float(
                    np.mean(((t[k][test] - v[test]) / scale[k]) ** 2) * v.shape[-1]
                )
                for k, v in ref.items()
            }

        delete = errors(self.path("delete"))
        base = self.path()
        sibling = errors(base)
        target = summary(ref, scale, train) - summary(base, scale, train)
        proposal = directions(
            self.a,
            (ref["20-input"][train] - base["20-input"][train]).reshape(-1, D),
            self.gain,
        )
        groups = np.arange(len(proposal)) % 8
        design = np.empty((len(target), 8), "f")
        for j in range(8):
            probe = mx.array(proposal * (groups == j)[:, None])
            plus = summary(self.path(delta=probe), scale, train)
            minus = summary(self.path(delta=-probe), scale, train)
            design[:, j] = (plus - minus) * 0.5
        c, solve = endpoint(design, target[:, None])
        delta = (proposal * c[groups]).astype("f")
        if not np.isfinite(delta).all():
            raise ArithmeticError("Endpoint update")
        value = mx.array(delta)
        measured = self.path(delta=value)
        optimized = errors(measured)
        prefix = self.path(delta=value, early=True)
        future = {
            k: float(np.linalg.norm((v - base[k])[test, 64:]))
            for k, v in prefix.items()
        }
        perm = errors(
            self.path(delta=mx.array(np.random.default_rng(170).permutation(delta)))
        )
        model = self.layers[17].mlp.shared_expert

        path = self.folder / "shared17.npy"
        if path.exists():
            np.testing.assert_array_equal(np.load(path), delta)
        else:
            np.save(path, delta)
        err = dict(deletion=delete, sibling=sibling, endpoint=optimized, shuffled=perm)
        self.record = dict(
            deployed=self.deploy,
            code=sha(Path(__file__)),
            source=17,
            dropped=[18, 19],
            readers=[19, 20, 21, 22],
            fit_trails=list(range(0, 16, 2)),
            test_trails=list(range(1, 16, 2)),
            solver=solve,
            coefficients=c.ravel().tolist(),
            delta=sha(path),
            additional_parameters=int(delta.size) if self.deploy else 0,
            train_ratio=float(
                np.linalg.norm(
                    target
                    - summary(measured, scale, train)
                    + summary(base, scale, train)
                )
                / np.linalg.norm(target)
            ),
            future=future,
            held_mse=err,
            mean={k: float(np.mean(list(v.values()))) for k, v in err.items()},
        )
        print("branch", self.record["mean"], flush=True)
        save(self.folder / "branch.json", self.record)
        if self.deploy:
            model["down_proj"] = SharedEdit(model.down_proj, value)
