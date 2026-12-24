"""Recalculate selected singleton decisions from raw dictionary rows, without a Schur update."""

import numpy as np
import mlx.core as mx
from scipy.linalg import solve
from tree_single import DIR, ROOT, TRI, N, ANCHORS
from tree_pilot import branches
from tree_roots import lazy, worker, matrix, array, KEYS
from tree_run import save, steady
from tree_metal import routes, batch_inputs, tr


def audit():
    net, _ = lazy()
    with np.load(DIR / "rec-1310720/masks.npz") as f:
        cut = f["tree"]
    values = []
    history = []
    for i, layer in enumerate(net.layers):
        steady()
        z = branches(ROOT, i)
        info = np.zeros((len(z["x"]), 256), "f2")
        np.put_along_axis(info, z["ix"].astype("i"), z["w"].astype("f2"), 1)
        if i in (0, 1, 4, 12, 21, 28, 39):
            ix = routes(z)
            with np.load(DIR / f"L{i}.npz") as f:
                order, cost, steps, parents, betas, sizes = [
                    f[k] for k in ("order", "cost", "steps", "parent", "beta", "scale")
                ]
            for expert in sorted(
                {int(np.argmax(cut[i].sum(1))), 112 if i == 21 else 44}
            ):
                e = expert
                bank = layer.mlp.switch_mlp
                g, u, d = [matrix(getattr(bank, k), e, e + 1) for k in KEYS]
                x, w, _ = batch_inputs(z, ix, [e])
                a = x @ tr(g)
                y = array((a * mx.sigmoid(a) * (x @ tr(u)) * w[..., None])[0]).astype(
                    float
                )
                sizes_e = sizes[e].astype(float)
                feat = y / sizes_e
                raw = array(d[0].T).astype(float) * sizes_e[:, None]
                seq = order[e].astype(int)
                path = np.zeros((512, 512), float)
                path[TRI] = steps[e]
                inherited = raw[seq].copy()
                sample = {
                    0,
                    1,
                    16,
                    128,
                    255,
                    399,
                    511,
                    max(0, int(cut[i, e].sum()) - 1),
                }
                if i == 21 and e == 112:
                    sample.add(int(np.where(seq == 71)[0][0]))
                for j, k in enumerate(seq):
                    if j in sample:
                        bank_ids = seq[j + 1 :]
                        pred = np.zeros(N)
                        for p, coeff in zip(parents[e, k], betas[e, k]):
                            if coeff:
                                pred += (
                                    history[int(p) // 768][:, int(p) % 768].astype(
                                        float
                                    )
                                    * float(coeff)
                                    / sizes_e[k]
                                )
                        # Construct the measured signal on 16,384 rows plus the
                        # 512 prior rows, with every omitted router entry zero.
                        selected = ix[e] // 8
                        target = feat[:, k] - np.r_[pred[ANCHORS], pred[selected]]
                        b = feat[:, bank_ids]
                        rhs = b.T @ target
                        val = (
                            solve(
                                b.T @ b + 0.15 * np.eye(len(bank_ids)),
                                rhs,
                                assume_a="pos",
                            )
                            if len(bank_ids)
                            else rhs
                        )
                        error = target - b @ val
                        off = pred.copy()
                        off[selected] = 0
                        ref = (error @ error + off @ off) * (
                            inherited[j] @ inherited[j]
                        )
                        price = float(cost[e, j])
                        diff = float(np.linalg.norm(val - path[j, j + 1 :]))
                        values.append(
                            dict(
                                layer=i,
                                expert=e,
                                step=j,
                                neuron=int(k),
                                direct=float(ref),
                                reported=price,
                                rel=abs(float(ref) - price) / max(1e-9, float(ref)),
                                coef_error=diff,
                                active_parent=int((betas[e, k] != 0).sum()),
                            )
                        )
                    inherited[j + 1 :] += path[j, j + 1 :, None] * inherited[j]
        history.append(np.column_stack([z["shared"].astype("f2"), info]))
        net.layers[i] = None
        mx.clear_cache()
    stat = {
        k: np.percentile([r[k] for r in values], [50, 95, 100]).tolist()
        for k in ["rel", "coef_error"]
    }
    save(DIR / "direct.json", dict(metrics=stat, examples=values))
    print("direct", len(values), stat, flush=True)
    print(
        [
            r
            for r in values
            if r["layer"] == 21 and r["expert"] == 112 and r["neuron"] == 71
        ]
    )


if __name__ == "__main__":
    with worker():
        audit()
