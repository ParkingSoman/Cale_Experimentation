"""Recover the pre-MLP four-stream normalizer on the exact original dictionary."""

import time
from pathlib import Path
import numpy as np
import mlx.core as mx
from tree_roots import step, lazy, array, worker
from tree_live_basis import ROOT, LIVE
from tree_run import save, sha, steady


def recover():
    started = time.monotonic()
    net, _ = lazy()
    inputs = np.load(ROOT / "roots.npy")
    h = mx.tile(net.embed_tokens(mx.array(inputs)), (1, 1, 4))
    mx.eval(h)
    rows = []
    for i, b in enumerate(net.layers):
        steady()
        module = b.mlp_hyper_connection
        history = []

        def capture(raw, **kwargs):
            mixed, identity, inject = module(raw, **kwargs)
            streams = identity.astype(mx.float32).reshape(-1, 4, 2048)
            rms = mx.sqrt((streams * streams).mean(-1) + module.hc_norm.eps)
            history.append((rms, inject.reshape(-1, 4)))
            return mixed, identity, inject

        b["mlp_hyper_connection"] = capture
        switch = b.mlp.switch_mlp
        accum = mx.zeros((256, 2048), mx.float32)

        def watch_switch(x, ix):
            nonlocal accum
            v = switch(x, ix)
            idx = ix.reshape(-1)
            gather = (mx.arange(256)[:, None] == idx[None, :]).astype(mx.float32)
            accum = accum + gather @ v.reshape(-1, 2048).astype(mx.float32)
            return v

        b.mlp["switch_mlp"] = watch_switch
        changed = 0
        error = 0.0
        following = []
        with np.load(ROOT / f"L{i}.npz") as stored:
            ref = stored["ix"]
            check = stored["x"]
        for j in range(0, len(inputs), 2):
            ids = mx.array(inputs[j : j + 2])
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(ids, None)
            y, data = step(b, h[j : j + 2], ids)
            span = slice(j * 128, (j + 2) * 128)
            mx.eval(accum)
            changed += int(
                np.any(
                    np.sort(ref[span], 1) != np.sort(array(data[1]).reshape(-1, 8), 1),
                    1,
                ).sum()
            )
            delta = check[span].astype("f") - array(data[0]).reshape(-1, 2048).astype(
                "f2"
            ).astype("f")
            error += float(np.sum(delta**2, dtype=float))
            following.append(y)
        b.mlp["switch_mlp"] = switch
        b["mlp_hyper_connection"] = module
        h = mx.concatenate(following)
        rms, inject = [mx.concatenate(v) for v in zip(*history)]
        mx.eval(h, rms, inject)
        r = array(rms).copy()
        assert r.shape == (16384, 4) and np.min(r) > 0
        path = LIVE / f"rms{i}.npz"
        np.savez(path, rms=r, inject=array(inject))
        rows.append(
            dict(
                layer=i,
                route_changes=changed,
                relative_x=error / float(np.sum(check.astype("f") ** 2, dtype=float)),
                sha=sha(path),
                rms=float(np.sqrt(np.mean(r**2))),
                median=float(np.median(r)),
                inverse=float(np.mean(1 / r)),
            )
        )
        print(
            "rms",
            i,
            rows[-1]["rms"],
            changed,
            rows[-1]["relative_x"],
            round(time.monotonic() - started, 1),
            flush=True,
        )
        net.layers[i] = None
        del b, following
        mx.clear_cache()
    save(
        LIVE / "rms.json",
        dict(
            dictionary=sha(ROOT / "complete.json"),
            source=sha(Path(__file__)),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    with worker():
        recover()
