"""Exact sparse block layout for nonuniform sibling transfers into surviving reads."""

from contextlib import contextmanager
import mlx.core as mx
import numpy as np
from tree_pack import N, TILE
from tree_transport import Projection, SharedEdit
from tree_run import load, sha


class Tiled(Projection):
    def __init__(self, sw, mask, z):
        super().__init__(sw, mask)
        self.empty = not mask.any() or not (mask.any(1) & (~mask).any(1)).any()
        if self.empty:
            return
        self.tiles = mx.array(z["tiles"]).astype(sw.down_proj.scales.dtype)
        self.read = mx.array(z["read"]).astype(mx.uint32)
        self.write = mx.array(z["write"]).astype(mx.uint32)
        # Only trailing all-zero column blocks can be omitted. The reduction
        # along the input dimension has the original length and precision.
        columns = np.flatnonzero(z["index"].any(axis=(0, 1)))
        self.output_blocks = int(columns[-1]) + 1
        self.index = mx.array(z["index"][:, :, : self.output_blocks]).astype(mx.uint32)
        mx.eval(self.tiles, self.read, self.write, self.index)

    def project(self, act, idx):
        if not self.empty and idx.ndim == 1 and idx.size > 512:
            # The sorted route axis is independent. Materialize only 512
            # routes of temporary products while keeping the full prefill.
            pieces = []
            for start in range(0, idx.size, 512):
                rows = slice(start, start + 512)
                chunk = self.project(act[rows], idx[rows])
                mx.eval(chunk)
                pieces.append(chunk)
            return mx.concatenate(pieces, axis=0)
        y = act * self.keep[idx][..., None, :]
        if self.empty:
            return y
        nx = idx.size * N
        inputs = mx.take_along_axis(y, self.read[idx][..., None, :], axis=-1)
        x = inputs.reshape(nx, 1, TILE)
        left = mx.arange(nx, dtype=mx.uint32).reshape((*idx.shape, N, 1))
        right = self.index[idx]
        prod = mx.gather_mm(
            x,
            self.tiles,
            lhs_indices=mx.broadcast_to(left, right.shape),
            rhs_indices=right,
        )
        values = (
            mx.sum(prod.astype(mx.float32), axis=-4)
            .reshape((*y.shape[:-1], self.output_blocks * TILE))
            .astype(y.dtype)
        )
        if self.output_blocks < N:
            values = mx.concatenate(
                [values, mx.zeros_like(y[..., self.output_blocks * TILE :])], axis=-1
            )
        return y + mx.take_along_axis(values, self.write[idx][..., None, :], axis=-1)


def validate(op, z, mask):
    rng = np.random.default_rng(119)
    v = mx.array(rng.normal(size=(256, 512)).astype("f")).astype(
        op.sw.down_proj.scales.dtype
    )
    ix = mx.arange(256, dtype=mx.uint32).reshape(4, 8, 8)
    actual = np.asarray(
        op.project(v.reshape(4, 8, 8, 1, 512), ix).astype(mx.float32)
    ).reshape(256, 512)
    # Compare the flat sorted prefill path across two internal boundaries,
    # with a short final fragment, to the ordinary decode path above.
    rows = mx.tile(mx.arange(256, dtype=mx.uint32), 5)[:1031]
    flat = op.project(v[rows, None, :], rows)
    np.testing.assert_array_equal(
        np.asarray(flat.astype(mx.float32))[:, 0, :], actual[np.asarray(rows)]
    )
    want = np.asarray(v.astype(mx.float32)) * (~mask)
    blocks = z["tiles"].astype("f")
    assert not blocks[0].any()
    for e in np.flatnonzero(mask.any(1)):
        live = np.flatnonzero(~mask[e])
        drop = np.flatnonzero(mask[e])
        mat = blocks[z["index"][e]].transpose(0, 2, 1, 3).reshape(512, 512)
        assert not mat[len(live) :].any() and not mat[:, len(drop) :].any()
        want[e, drop] = want[e, live] @ mat[: len(live), : len(drop)]
    diff = float(np.linalg.norm(actual - want) / max(1.0e-10, np.linalg.norm(want)))
    assert diff < 0.012, diff
    return diff


@contextmanager
def install(e, folder, arm, verify=False):
    spec = load(folder / "transport.json")
    assert sha(folder / "masks.npz") == spec["selection"]
    with np.load(folder / "masks.npz") as f:
        mask = f["tree"]
    if arm == "dual":
        assert sha(folder / "delta.npz") == spec["delta"]
        with np.load(folder / "delta.npz") as f:
            layers, units, vals = f["layer"], f["unit"], f["value"]
    saved = []
    errors = []
    try:
        for i, layer in enumerate(e.model.model.layers):
            mlp = layer.mlp
            sw = mlp.switch_mlp
            shared = mlp.shared_expert
            saved.append((mlp, sw, shared, shared.down_proj))
            path = folder / f"{arm[0].upper()}{i}.npz"
            assert sha(path) == spec["layers"][i][arm]
            with np.load(path) as f:
                z = dict(f)
            op = Tiled(sw, mask[i], z)
            if verify:
                errors.append(validate(op, z, mask[i]))
            if arm == "dual":
                rows = layers == i
                delta = np.zeros((768, 2048), "f2")
                delta[units[rows]] = vals[rows]
                assert np.isfinite(delta).all()
                update = mx.array(delta)
                shared["down_proj"] = SharedEdit(shared.down_proj, update[:512])
                op.routing_bias = update[512:]
            mlp["switch_mlp"] = op
            mx.clear_cache()
        if verify:
            print("Projection check on 10240 experts", max(errors), flush=True)
        yield errors
    finally:
        for mlp, sw, shared, original in saved:
            mlp["switch_mlp"] = sw
            shared["down_proj"] = original


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace
    from tree_pack import tiles
    from tree_run import worker

    with worker(), tempfile.TemporaryDirectory() as temp:
        rand = np.random.default_rng(41)
        mask = np.zeros((256, 512), bool)
        blocks = {}
        for e, n in enumerate([0, 1, 31, 32, 33, 67, 180, 256, 411, 510, 511, 512]):
            mask[e, rand.permutation(512)[:n]] = True
            if 0 < n < 512:
                blocks[e] = rand.normal(size=(512 - n, n)) * 0.01
        file = Path(temp) / "test.npz"
        tiles(file, mask, blocks)
        with np.load(file) as data:
            for dtype in [mx.float16, mx.bfloat16]:
                bank = SimpleNamespace(
                    down_proj=SimpleNamespace(scales=mx.ones((1,), dtype))
                )
                print("tiles", dtype, validate(Tiled(bank, mask, data), data, mask))
