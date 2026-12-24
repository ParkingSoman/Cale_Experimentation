"""Combine compact banks with per-token nominations. Test matched pool reallocations."""

from contextlib import contextmanager
import numpy as np
from runtime import load, save, run
from surgery import survivors
from evidence import metrics, read_rows, compare
from trials import suite
from packed import shrink
from fast_export import account


def banks(data, size, variant):
    z = data["damage"]
    mass = z.sum(0)
    ids = np.argsort(-mass, axis=1, kind="stable")
    keep = []
    for i, order in enumerate(ids):
        if variant == "raw":
            chosen = order[:size]
        elif variant == "minimax":
            from allocation import constrained

            cut, _ = constrained(data, 256 - size)
            for j, row in enumerate(cut):
                # Use the same number of nominations among surviving experts.
                current = ids[j]
                ids[j] = np.concatenate(
                    (current[~np.isin(current, row)], current[np.isin(current, row)])
                )
            return cut, ids
        elif variant == "anchors":
            # Full banks at global-attention depths. Spend the rest on recurrent layers.
            if i % 4 == 3:
                chosen = order
            else:
                available = 40 * size - 10 * 256
                rank = i - i // 4
                chosen = order[: available // 30 + int(rank < available % 30)]
        elif variant == "boundary":
            # Keep first and last six banks. Narrow all intervening layers.
            if i < 6 or i >= 34:
                chosen = order
            else:
                available = 40 * size - 12 * 256
                chosen = order[: available // 28 + int(i - 6 < available % 28)]
        elif variant == "phase":
            risk = z[:, i] / np.maximum(z[:, i].sum(1, keepdims=True), 1e-12)
            cost = risk.max(0) + risk.sum(0)
            cost[order[:47]] = np.inf
            chosen = np.argsort(-cost, kind="stable")[:size]
        else:
            raise ValueError(variant)
        if len(chosen) < 48:
            raise ValueError("infeasible budget")
        keep.append(sorted(chosen.tolist()))
    assert sum(map(len, keep)) == 40 * size
    cut = [sorted(set(range(256)) - set(row)) for row in keep]
    return cut, ids


@contextmanager
def compact(e, cut, ids, extra):
    import mlx.core as mx
    import mlx.nn as nn

    class Gate(nn.Module):
        def __init__(self, gate, mask):
            super().__init__()
            self.source = gate
            self.core = mx.array(mask)

        def __call__(self, x):
            g = self.source(x)
            outside = mx.where(self.core, -float("inf"), g)
            top = mx.argpartition(outside, kth=-extra, axis=-1)[..., -extra:]
            allowed = (
                mx.any(mx.arange(g.shape[-1]) == top[..., None], axis=-2) | self.core
            )
            return mx.where(allowed, g, -float("inf")).astype(g.dtype)

    with shrink(e, cut, "compact"):
        saved = []
        try:
            for i, row in enumerate(survivors(cut)):
                mlp = e.model.layers[i].mlp
                mask = np.isin(row, ids[i, : 48 - extra])
                if int(mask.sum()) != 48 - extra:
                    raise ValueError("core missing")
                saved.append((mlp, mlp.gate))
                mlp.gate = Gate(mlp.gate, mask)
            yield
        finally:
            for layer, gate in saved:
                layer.gate = gate


def search(e, root, data, original):
    folder = root / "frontier" / "nominated"
    sizes = account()
    board = {}

    def test(size, mode, extra, block):
        label = f"{mode}{size}-outside{extra}"
        dst = folder / label
        path = dst / block
        cut, ids = banks(data, size, mode)
        if (path / "scores.json").exists():
            return load(path / "scores.json")
        print("compact dynamic", label, block, flush=True)
        config = dict(
            cut=cut,
            ranking=ids.tolist(),
            extra=extra,
            projected_text=sizes["text"] - sum(map(len, cut)) * 3147776,
        )
        if (dst / "config.json").exists() and config != load(dst / "config.json"):
            raise ValueError("stale compact design")
        save(dst / "config.json", config)
        cases = [c for c in suite() if f"-{block}-" in c["id"]]
        with compact(e, cut, ids, extra):
            run(e, path / "dev", cases)
        rows = read_rows(path / "dev")
        m = metrics(rows)
        pair = compare({k: original[k] for k in rows}, rows)
        result = dict(
            label=label,
            metrics=m,
            paired=pair,
            projected_text=config["projected_text"],
            block=block,
            eligible=False,
            decision="exploratory",
        )
        save(path / "scores.json", result)
        return result

    for size, mode, extra in [
        (128, "raw", 3),
        (64, "raw", 3),
        (192, "raw", 3),
        (192, "minimax", 3),
        (128, "anchors", 3),
        (128, "boundary", 3),
        (128, "phase", 3),
        (104, "anchors", 3),
        (128, "raw", 1),
    ]:
        row = test(size, mode, extra, "03")
        board[(size, mode, extra)] = row

    def priority(k):
        r = board[k]
        p = r["paired"]
        return (
            -(len(p["lost"]) + len(p["unrecovered"])),
            r["metrics"]["on"]["passed"],
            r["metrics"]["off"]["passed"],
            -r["projected_text"],
        )

    for k in sorted(board, key=priority, reverse=True)[:2]:
        test(*k, "05")
    transfer = folder / "unrestricted-minimax64" / "05"
    if not (transfer / "scores.json").exists():
        info = load(root / "minimax64/summary.json")
        with shrink(e, info["cut"], "compact"):
            rows = run(e, transfer / "dev", [c for c in suite() if "-05-" in c["id"]])
        save(
            transfer / "scores.json",
            dict(
                metrics=metrics(rows),
                paired=compare({k: original[k] for k in rows}, rows),
                projected_text=info["projected_text"],
                block="05",
                eligible=False,
                decision="exploratory",
            ),
        )
