"""Regenerate evicted activation scratch in memory, before editing each layer."""

import hashlib, io, json, shutil
import numpy as np
import mlx.core as mx
from tree_roots import array
from rung_capture import block, CACHE
from rung_math import HOME
from rung_cache import cache_path


class Stream:
    def __init__(self, net, probe=False):
        self.stop = max(
            (i + 1 for i in range(40) if cache_path(i).stem.startswith("route")),
            default=0,
        )
        self.probe = probe and self.stop <= 17
        if self.probe:
            self.small_ids = np.load(HOME / "ids.npy")[:16]
            self.small_h = mx.tile(
                net.embed_tokens(mx.array(self.small_ids)), (1, 1, 4)
            )
            mx.eval(self.small_h)
        if self.stop:
            self.ids = np.load(HOME / "ids.npy")
            self.hidden = mx.tile(net.embed_tokens(mx.array(self.ids)), (1, 1, 4))
            mx.eval(self.hidden)

    def step(self, i, b):
        if self.probe and i < 17:
            self.small_h = mx.concatenate(
                [
                    block(
                        b, self.small_h[j : j + 8], mx.array(self.small_ids[j : j + 8])
                    )[0]
                    for j in (0, 8)
                ]
            )
            mx.eval(self.small_h)
        if i >= self.stop:
            return None
        chunks = []
        follow = []
        for j in range(0, len(self.ids), 8):
            z = mx.array(self.ids[j : j + 8])
            y, state = block(b, self.hidden[j : j + 8], z)
            groups = state["x"][::2].astype(mx.float32).reshape(-1, 64)
            s = mx.maximum(mx.max(mx.abs(groups), axis=1, keepdims=True) / 127, 1e-12)
            x = mx.round(groups / s).astype(mx.int8)
            mx.eval(y, s, x, state["idx"], state["prob"])
            chunks.append(
                dict(
                    x=array(x).reshape(-1, 2048),
                    scale=array(s).reshape(-1, 32),
                    ix=array(state["idx"][::2]).reshape(-1, 8).astype("u1"),
                    w=array(state["prob"][::2]).reshape(-1, 8).astype("f2"),
                )
            )
            follow.append(y)
        self.hidden = mx.concatenate(follow)
        mx.eval(self.hidden)
        if i + 1 == self.stop:
            del self.hidden
        t = {k: np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
        if (CACHE / f"fit{i}.json").exists():
            with io.BytesIO() as f:
                np.savez(f, **t)
                digest = hashlib.sha256(f.getbuffer()).hexdigest()
                if digest != json.loads((CACHE / f"fit{i}.json").read_text())["hash"]:
                    raise ArithmeticError(
                        ("Unverified regenerated native inputs", i, digest)
                    )
                path = CACHE / f"fit{i}.npz"
                if not path.exists() and shutil.disk_usage(CACHE).free > (3 << 30):
                    tmp = path.with_suffix(".partial")
                    tmp.write_bytes(f.getbuffer())
                    tmp.replace(path)
        else:
            with np.load(CACHE / f"L{i}.npz") as f:
                for k, v in t.items():
                    np.testing.assert_array_equal(f[k], v)
        t["x"] = (t["x"].reshape(-1, 64) * t.pop("scale").reshape(-1, 1)).reshape(
            -1, 2048
        )
        return t
