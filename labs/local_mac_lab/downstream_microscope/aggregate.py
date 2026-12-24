"""Independent unlabeled control. Re-evaluate original experts on snapshot inputs.
CPU, FP32 accumulations, no language targets. No prompt overlap claimed for old caches.
"""

import time
from geometry import HERE, tensor, weight, sig, sketch, np, json
from translation import coordinates


def raw(start, census=False):
    src = HERE.parents[1] / "purification_campaign/out"
    index = json.loads((src / "model.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{start}.mlp.experts."

    def get(k, i):
        key = prefix + k
        path = src / "weights" / f"{int(index[key].split('-')[1])}.safetensors"
        st = path.stat()
        digest = path.with_suffix(".sha256").read_text().strip()
        assert (
            HERE / "cache" / f"{path.name}.verified"
        ).read_text() == f"{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{digest}"
        return tensor(path, key, i)

    path = HERE.parent / "kit/snapshots_4k_bf16.safetensors"
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
        for k, expect in [
            ("domain_id", np.tile(np.repeat(np.arange(4), 512), 2)),
            ("is_relab", np.repeat([0, 1], 2048)),
        ]:
            f.seek(n + 8 + hdr[k]["data_offsets"][0])
            np.testing.assert_array_equal(
                np.frombuffer(f.read(4096), dtype=np.uint8), expect
            )
    x = tensor(path, "x_in", start)[:2048]
    logits = x @ weight(start, "mlp.gate").T
    ti = np.argpartition(-logits, 7, axis=1)[:, :8]
    val = np.take_along_axis(logits, ti, axis=1)
    val = np.exp(val - val.max(1, keepdims=True))
    val /= val.sum(1, keepdims=True)
    y = np.zeros_like(x)
    if census:
        firing = np.empty((len(x), 8, 512), dtype=np.float32)
    for i in range(256):
        r, k = np.where(ti == i)
        if len(r):
            g, u = np.split(x[r] @ get("gate_up_proj", i).T, 2, axis=1)
            if census:
                firing[r, k] = g * sig(g) * u * val[r, k, None]
                continue
            y[r] += (g * sig(g) * u) @ get("down_proj", i).T * val[r, k, None]
    if census:
        return ti, firing
    return y


def count_support():
    """Count actual neuron IDs, never exporting a token-dependent selection."""
    ti, act = raw(12, True)
    mag = np.abs(act.reshape(len(ti), -1))
    pos = np.argpartition(-mag, 319, axis=1)[:, :320]
    strengths = np.take_along_axis(mag, pos, axis=1)
    ids = np.take_along_axis(ti, pos // 512, axis=1) * 512 + (pos % 512)

    def mass(x, weights=None):
        return np.bincount(x.ravel(), weights=weights, minlength=256 * 512).reshape(
            256, 512
        )

    hits = mass(ids)
    r = dict(
        positions=len(ids),
        unique=int(np.count_nonzero(hits)),
        total=hits.size,
        selected_per_position=ids.shape[1],
        experts=int(np.sum(hits.sum(1) > 0)),
        distinct_by_domain=[int(len(np.unique(x))) for x in np.split(ids, 4)],
    )
    for tag, score in [("count", np.ones_like(strengths)), ("absolute", strengths)]:
        a, b = np.split(
            np.stack(
                [
                    mass(i, w.ravel())
                    for i, w in zip(np.split(ids, 2), np.split(score, 2))
                ]
            ),
            2,
        )
        a, b = a[0], b[0]

        def cover(train, test):
            keep = np.argsort(-train, axis=1, kind="stable")[:, :40]
            return float(np.take_along_axis(test, keep, axis=1).sum() / test.sum())

        r[tag] = dict(
            hindsight=cover(a + b, a + b),
            stories_code_to_chat_multi=cover(a, b),
            chat_multi_to_stories_code=cover(b, a),
        )
    return r


if __name__ == "__main__":
    import sys

    if "--census" in sys.argv:
        result = json.dumps(count_support(), indent=2)
        (HERE / "L12_census.json").write_text(result)
        print(result)
        sys.exit(0)
    t = time.monotonic()
    y = raw(12)
    print("Raw seconds", time.monotonic() - t, flush=True)
    J = sketch(12, range(13, 40), 1609)
    factors = {}
    # Entire domains separated. Each half provides a second basis for replication.
    for label, x in zip(["stories_code", "chat_multi"], np.split(y, 2)):
        x = x.astype(np.float64)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        c = x.T @ x
        c += np.eye(len(c)) * np.trace(c) / len(c) * 0.01
        e, d, _ = coordinates(c, J, 128)
        p = np.linalg.eigh(c)[1][:, ::-1][:, :128]
        factors.update(
            {
                label + "_E": e.astype("f"),
                label + "_D": d.astype("f"),
                label + "_P": p.astype("f"),
            }
        )
    np.savez(HERE / "cache/aggregate12.npz", **factors)
    print("Total seconds", time.monotonic() - t)
