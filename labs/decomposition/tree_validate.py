"""Identity, real-tensor equivalence and width controls."""

import sys
import time
import numpy as np
import mlx.core as mx
from tree_roots import OUT, save, worker, lazy, KEYS, array
from tree_metal import routes, batch_inputs, compile_batch, fold_layer
from tree_pilot import branches, expert_weights, directions, fit_inputs, collapse
from tree_run import LongRun, engine, END
from trials import read


def validate(n=32768):
    net, _ = lazy()
    root = OUT / f"roots{n}"
    i = 12
    z = branches(root, i)
    rows = routes(z)
    prime = sorted(range(256), key=lambda e: len(rows[e]))
    p, readers = directions(net, i)
    report = []
    for e in (prime[0], prime[127], prime[191]):
        x, w, pa = batch_inputs(z, rows, [e])
        gate, up, wr = expert_weights(net, i, e)
        g, u, at = fit_inputs(*[array(v[0]) for v in (x, w, pa)], gate, up, p)
        for mode in ("family", "weak", "reader"):
            k, y, h = collapse(at, wr, 384, mode, readers)
            inp = [mx.array(v[None]) for v in (gate, up, wr)] + [
                x,
                w,
                pa,
                mx.array(p),
                mx.array(readers),
            ]
            km, ym, _ = compile_batch(*inp, 384, mode)
            fixed, yy, _ = compile_batch(*inp, 384, mode, force=[a[None] for a in h])
            assert np.array_equal(array(fixed)[0], k)
            err = float(np.linalg.norm(array(yy)[0] - y) / np.linalg.norm(y))
            overlap = len(np.intersect1d(k, array(km)[0])) / 384
            assert np.isfinite(err) and err < 0.001 and overlap > 0.97, (err, overlap)
            report.append(dict(expert=e, kind=mode, fixed_error=err, overlap=overlap))
            print(report[-1], flush=True)
    sw = net.layers[i].mlp.switch_mlp
    a = mx.array(z["x"][:64, None, :]).astype(sw.down_proj.scales.dtype)
    ix = mx.array(z["ix"][:64, None, :]).astype(mx.uint32)
    truth = sw(a, ix)
    mx.eval(truth)

    def drift():
        y = sw(a, ix)
        return float(
            (
                mx.sum((y.astype(mx.float32) - truth) ** 2)
                / mx.sum(truth.astype(mx.float32) ** 2)
            ).item()
        )

    raw = {
        k: {f: getattr(getattr(sw, k), f) for f in ("weight", "scales", "biases")}
        for k in KEYS
    }
    stats = {}
    ref = None
    for width, method in [
        (512, "identity"),
        (384, "family"),
        (384, "delete"),
        (384, "generic"),
        (384, "magnitude"),
    ]:
        for key, fields in raw.items():
            for f, v in fields.items():
                setattr(getattr(sw, key), f, v)
        t = time.monotonic()
        h = fold_layer(
            net,
            i,
            root,
            width,
            method,
            reference=ref if method in ("delete", "generic") else None,
        )
        if method == "family":
            ref = h
        if method in ("delete", "generic"):
            assert all(np.array_equal(a, b) for a, b in zip(ref, h))
        stats[method] = dict(dictionary_drift=drift(), seconds=time.monotonic() - t)
        print(method, stats[method], flush=True)
        save(OUT / "metal_checks.json", dict(rows=report, statistics=stats))
    assert all(np.isfinite(x["dictionary_drift"]) for x in stats.values())


def check_prefix():
    e = engine("rescue128")
    long = "long" in sys.argv
    x = e.tok.tokenize_segment(
        " ".join(r["anchor"]["prompt"] for r in read("discovery")[:240]),
        allow_special=False,
    )
    a = LongRun(e, END)
    a.reuse = True
    sizes = (3607, 4453, 6127) if long else (1057, 1203, 1739)
    assert len(x) > max(sizes)
    for n in sizes:
        a.generate(x[:n], max_new_tokens=16)
    a.reuse = False
    for n in sizes[1:]:
        a.generate(x[:n], max_new_tokens=16)
    for i in (1, 2):
        assert (
            a.steps[i]["reused"] == (sizes[i - 1] - 1) // 512 * 512
            and a.steps[i]["gen_ids"] == a.steps[i + 2]["gen_ids"]
        )
    save(OUT / ("prefix_long.json" if long else "prefix_check.json"), a.steps)
    print("Prefix reproduction OK")


if __name__ == "__main__":
    with worker():
        if "prefix" in sys.argv:
            check_prefix()
        else:
            validate()
