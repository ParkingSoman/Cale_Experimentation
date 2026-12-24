"""Break the assumptions of fixed fan-out and one unique expert bank per depth."""

from contextlib import contextmanager
from runtime import run, save
from evidence import read_rows, metrics, compare
from fast_export import account
from fast_fetch import BASE
from trials import suite


@contextmanager
def intervention(e, kind, depths, k):
    import mlx.core as mx

    layers = e.model.layers
    original = []

    def zero(x, indices):
        return mx.zeros((*indices.shape, x.shape[-1]), dtype=x.dtype)

    try:
        for i in depths:
            m = layers[i].mlp
            original.append((m, m.switch_mlp, m.gate, m.top_k))
            if kind == "fan":
                m.top_k = k
            elif kind == "tie":
                source = layers[i - 1].mlp
                m.gate = source.gate
                m.switch_mlp = source.switch_mlp
            elif kind == "omit":
                m.switch_mlp = zero
            else:
                raise ValueError(kind)
        yield
    finally:
        for m, bank, gate, top in original:
            m.switch_mlp = bank
            m.gate = gate
            m.top_k = top


def experiment(e, root, data):
    original = read_rows(BASE / "reference/dev")
    folder = root / "frontier" / "radical"
    sizes = account()
    cases = [
        next(c for c in suite() if "-03-" in c["id"] and c["family"] == f)
        for f in (
            "knowledge",
            "math",
            "language",
            "programming",
            "inference",
            "composition",
            "delegation",
            "recovery",
            "planning",
            "ambiguity",
        )
    ]
    tests = [
        ("fan1", "fan", list(range(40)), 1),
        ("tie20", "tie", list(range(1, 40, 2)), 8),
        ("omit20", "omit", list(range(1, 40, 2)), 8),
        ("fan4", "fan", list(range(40)), 4),
        ("fan2", "fan", list(range(40)), 2),
        ("tie10", "tie", list(range(5, 25, 2)), 8),
        ("omit10", "omit", list(range(5, 25, 2)), 8),
        ("fan2-middle", "fan", list(range(6, 34)), 2),
        ("fan1-alternating", "fan", list(range(1, 40, 2)), 1),
    ]
    for label, kind, depths, k in tests:
        path = folder / label
        if (path / "scores.json").exists():
            continue
        print("radical", label, flush=True)
        with intervention(e, kind, depths, k):
            rows = run(e, path / "dev", cases[:4])
            if sum(r["passed"] for r in rows.values()) >= 4:
                rows.update(run(e, path / "dev", cases[4:]))
        scores = metrics(rows)
        paired = compare({key: original[key] for key in rows}, rows)
        inactive = len(depths) * (
            8 - k if kind == "fan" else 8 if kind == "omit" else 0
        )
        removed = len(depths) * 256 * 3147776 if kind != "fan" else 0
        save(
            path / "scores.json",
            dict(
                kind=kind,
                depths=depths,
                k=k,
                metrics=scores,
                paired=paired,
                projected_text=sizes["text"] - removed,
                active_text_upper=sizes["active_text_estimate"] - inactive * 3145728,
                physical=False,
            ),
        )
    from radical_follow import follow

    follow(e, folder, data, cases, original)
