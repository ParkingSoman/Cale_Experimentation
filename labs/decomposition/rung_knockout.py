"""Signed causal tests. Knock out one routed ancestor, or its prefix only."""

from pathlib import Path
import numpy as np
import mlx.core as mx
from tree_roots import lazy, array, paths
from rung_capture import native
from tree_run import steady, worker, save, sha, load, OUT
from rung_graph import GRAPH
from rung_math import HOME


def experiment(net, z, i, role):
    # Choose a hypothesis on native measurements only. Choose a diagnostic
    # occurrence by route overlap before any intervention is executed.
    folder = OUT / "diagnostic8192"
    before = np.load(GRAPH / f"L{i}.npz")["read"][:, 0]
    with np.load(folder / f"L{i}.npz") as f:
        choices = f["ix"]

    def bank(j):
        with np.load(folder / f"L{j}.npz") as f:
            return f["ix"], f["w"]

    banks = {}
    hyp = []
    for e, mid in enumerate(z[role][i - 1, :256]):
        kind, j, k = map(int, z["index"][mid])
        if k >= 256 or kind != 4 or i - j < 2:
            continue
        if j not in banks:
            banks[j] = bank(j)
        idx, w = banks[j]
        r, c = np.where(idx == k)
        r0 = np.flatnonzero((choices[r] == e).any(1) & (r % 128 >= 8))
        if len(r0):
            pos = r0[np.argmax(w[r[r0], c[r0]])]
            h = int(r[pos])
            control = int(idx[h, np.argsort(abs(w[h].astype(float) - w[h, c[pos]]))[1]])
            if control == k:
                continue
            hyp.append((len(r0), e, j, k, control, h))
    if not hyp:
        return dict(target=i, role=role, unsupported=True)
    n, e, j, k, control, h = max(hyp)
    row = h % 128
    tokens = np.load(folder / "roots.npy").reshape(-1, 128)[h // 128]
    ids = mx.array(np.tile(tokens, (5, 1)))
    hidden = mx.tile(net.embed_tokens(ids), (1, 1, 4))
    for b in range(i + 1):
        layer = net.layers[b]
        if "ple" in layer:
            layer.ple.ple_embedding.schedule_host_inputs(ids, None)
        sw = layer.mlp.switch_mlp
        if b == j:

            def remove(x, indices, sw=sw):
                y = sw(x, indices)
                chosen = mx.array([-1, k, control, k, control])[:, None, None]
                token = mx.arange(128)[None, :, None]
                prefix = (mx.arange(5) >= 3)[:, None, None]
                cut = (indices.astype(mx.int32) == chosen) & mx.where(
                    prefix, token < row, token == row
                )
                return mx.where(cut[..., None], 0, y)

            layer.mlp["switch_mlp"] = remove
        try:
            mlp = layer.mlp
            state = []

            def read(x, mlp=mlp):
                state.extend(paths(mlp, x))
                return mlp(x)

            layer["mlp"] = read
            try:
                hidden = native(layer, hidden, ids)
                mx.eval(hidden, *state)
            finally:
                layer["mlp"] = mlp
        finally:
            layer.mlp["switch_mlp"] = sw
        if b == j:
            source = array(state[1])
            assert k in source[0, row] and control in source[0, row]
            prefix_counts = [int((source[0, :row] == t).sum()) for t in (k, control)]
    x = array(state[0][:, row]).astype(float)
    read = before[e].astype(float)
    score = (x[0] - x[1:]) @ read / max(np.linalg.norm(read), 1e-30)
    return dict(
        target=i,
        expert=e,
        role=role,
        parent=[j, k],
        control=control,
        token=h,
        overlap=n,
        prefix_counts=prefix_counts,
        observed=bool(e in array(state[1])[0, row]),
        knockout=score.tolist(),
        shift=np.linalg.norm(x[0] - x[1:], axis=1).tolist(),
    )


def run():
    p = GRAPH / "graph.npz"
    assert load(GRAPH / "complete.json")["sha"] == sha(p)
    with np.load(p) as f:
        z = dict(f)
    report = []
    net, _ = lazy()
    for i in (4, 15, 20, 28):
        for role in ("opener", "veto"):
            steady()
            path = HOME / f"knock-{i}-{role}.json"

            if not path.exists():
                save(
                    path,
                    dict(
                        recipe=[sha(p), sha(Path(__file__))],
                        case=experiment(net, z, i, role),
                    ),
                )

            mx.clear_cache()
            assert load(path)["recipe"] == [sha(p), sha(Path(__file__))]
            report.append(load(path)["case"])
            print(report[-1], flush=True)
    save(HOME / "knockouts.json", report)


if __name__ == "__main__":
    with worker():
        run()
