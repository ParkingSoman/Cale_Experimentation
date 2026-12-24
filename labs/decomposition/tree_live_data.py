"""Random access to native Qwen packed expert groups, plus the fixed dictionary."""

import struct
import json
import zipfile
import numpy as np
import mlx.core as mx
from tree_live_basis import ROOT, N, ANCHOR, signal
from tree_roots import array, KEYS
from fast import ROOT as WEIGHTS


class Reader:
    def __init__(self):
        self.weight_map = json.loads(
            (WEIGHTS / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.headers = {}
        self.tables = {}

    def field(self, key):
        path = WEIGHTS / self.weight_map[key]
        if path not in self.headers:
            with path.open("rb") as f:
                length = struct.unpack("<Q", f.read(8))[0]
                self.headers[path] = (json.loads(f.read(length)), length + 8)
        header, offset = self.headers[path]
        a = header[key]
        return np.memmap(
            path,
            dtype={"U32": "u4", "BF16": "u2"}[a["dtype"]],
            mode="r",
            shape=tuple(a["shape"]),
            offset=offset + a["data_offsets"][0],
        )

    def weight(self, id, key, j=None):
        layer, e = divmod(id, 256)
        if (layer, key) not in self.tables:
            prefix = f"language_model.model.layers.{layer}.mlp.switch_mlp.{key}."
            self.tables[layer, key] = [
                self.field(prefix + p) for p in ("weight", "scales", "biases")
            ]
        w, s, b = [v[e] for v in self.tables[layer, key]]
        if j is not None:
            if key == "down_proj":
                a = j // 64
                w, s, b = w[:, 6 * a : 6 * a + 6], s[:, a : a + 1], b[:, a : a + 1]
            else:
                w, s, b = w[j : j + 1], s[j : j + 1], b[j : j + 1]
        q = mx.dequantize(
            mx.array(np.ascontiguousarray(w)),
            mx.array(np.ascontiguousarray(s)).view(mx.bfloat16),
            mx.array(np.ascontiguousarray(b)).view(mx.bfloat16),
            group_size=64,
            bits=3,
            mode="affine",
        ).astype(mx.float32)
        if j is None:
            return q
        return array(q[:, j % 64] if key == "down_proj" else q[0]).copy()


def mapped_inputs(path):
    """Map the uncompressed x.npy member without unpacking the 40-layer corpus."""
    with zipfile.ZipFile(path) as archive:
        entry = archive.getinfo("x.npy")
        if entry.compress_type != zipfile.ZIP_STORED:
            with np.load(path) as data:
                return data["x"]
    with path.open("rb") as stream:
        stream.seek(entry.header_offset + 26)
        name, extra = struct.unpack("<HH", stream.read(4))
        stream.seek(name + extra, 1)
        assert np.lib.format.read_magic(stream) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        assert not fortran and not dtype.hasobject
        offset = stream.tell()
        assert offset + np.prod(shape) * dtype.itemsize <= path.stat().st_size
    return np.memmap(path, mode="r", offset=offset, shape=shape, dtype=dtype)


class Inputs:
    def __init__(self, depth):
        self.x = []
        self.routes = []
        self.prob = []
        self.history = np.zeros((768 * depth, N), "f2")
        self.loader = Reader()
        for i in range(depth):
            with np.load(ROOT / f"L{i}.npz") as f:
                self.x.append(mapped_inputs(ROOT / f"L{i}.npz"))
                p = f["w"]
                ix = f["ix"]
                a = ix.ravel()
                order = np.argsort(a, kind="stable")
                rows = np.split(order, np.cumsum(np.bincount(a, minlength=256))[:-1])
                self.routes.extend([r // 8 for r in rows])
                self.prob.extend([p.ravel()[r] for r in rows])
                view = self.history[i * 768 : (i + 1) * 768].T
                view[:, :512] = f["shared"]
                np.put_along_axis(view[:, 512:], ix.astype("i"), p, axis=1)
        self.history_norm = np.linalg.norm(self.history[:768].astype("f"), axis=1)
        mx.set_cache_limit(64 << 20)

    def open(self, e, with_gate=False):
        loc = self.routes[e]
        ind = np.r_[ANCHOR, loc]
        x = mx.array(self.x[e // 256][ind].astype("f")[None])
        weights = np.r_[np.full(512, 1 / 8, "f"), self.prob[e].astype("f")]
        w = mx.array(weights[None])
        g, u, d = [self.loader.weight(e, k) for k in KEYS]
        gate = x @ g.T
        y, _ = signal(gate, x @ u.T, w)
        mx.eval(y, d)
        out = array(y)[0].copy(), array(d).T.copy(), weights
        if with_gate:
            return *out, array(gate)[0, 512:].copy()
        return out
