"""Audit global allocation, ancestry and the matched interventions without model inference."""

import json
from collections import Counter
from pathlib import Path
import hashlib
import numpy as np

OUT = Path(__file__).resolve().parent / "out/neuron_tree"
G = OUT / "global"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def audit():
    with np.load(G / "masks.npz") as f:
        masks = dict(f)
    selected = read(G / "selection.json")
    assert sha(G / "masks.npz") == selected["sha"]
    with_files = read(G / "transport.json")
    assert with_files["selection"] == selected["sha"]
    assert with_files["delta"] == sha(G / "delta.npy")
    summary = {}
    for label, key in [("tree", "score"), ("energy", "energy")]:
        cut = masks[label]
        values = []
        for i in range(len(cut)):
            with np.load(G / f"L{i}.npz") as z:
                values.append(z[key])
        values = np.stack(values)
        by = cut.sum(-1)
        assert cut.sum() == 524288 and values[cut].max() <= values[~cut].min()
        summary[label] = dict(
            max_dropped=float(values[cut].max()),
            min_preserved=float(values[~cut].min()),
            histogram={str(k): int(v) for k, v in sorted(Counter(by.ravel()).items())},
            untouched=int((by == 0).sum()),
            empty=int((by == 512).sum()),
            layers=int((by.sum(1) > 0).sum()),
            first14=int(by[:14].sum()),
            same_ids=int((cut & masks["tree"]).sum()),
        )
    lags = Counter()
    unique = set()
    total = supported = remote = shared = 0
    magnitudes = []
    for i, receipt in enumerate(with_files["layers"]):
        cut = masks["tree"][i]
        assert int(cut.sum()) == receipt["children"]
        for arm in ("sibling", "dual"):
            f = G / f"{arm[0].upper()}{i}.npz"
            assert sha(f) == receipt[arm]
            with np.load(f) as z:
                ind = z["index"]
                cols = z["channels"]
                b = z["blocks"]
                assert not b[0].any() and np.isfinite(b).all()
                for e, mask in enumerate(cut):
                    n = int(mask.sum())
                    assert set(cols[e, :n].tolist()) == set(
                        np.flatnonzero(mask).tolist()
                    )
                    if n:
                        # Channels marked for removal cannot leak into any predictor.
                        assert not b[ind[e]][:, mask].any()
        f = G / f"edges{i}.npz"
        if not f.exists():
            assert i == 0 or not cut.any()
            continue
        with np.load(f) as z:
            src, p, beta = [z[k] for k in ("source", "parent", "beta")]
        assert len(src) == cut.sum() and cut[tuple(src.T)].all()
        assert len(np.unique(src[:, 0] * 512 + src[:, 1])) == len(src)
        assert (p < i * 768).all()
        live = beta != 0
        supported += int(live.any(1).sum())
        active = p[live]
        total += len(active)
        shared += int((active % 768 < 512).sum())
        lag = i - active // 768
        lags.update(lag.tolist())
        remote += int((lag > 1).sum())
        unique.update(active.tolist())
        magnitudes.append(abs(beta[live]))
    delta = np.load(G / "delta.npy", mmap_mode="r")
    summary["parents"] = dict(
        supported=supported,
        remote=remote,
        edges=total,
        unique=len(unique),
        shared=shared,
        macro=total - shared,
        lag={str(k): int(v) for k, v in sorted(lags.items())},
        absolute_beta=np.percentile(
            np.concatenate(magnitudes), [0, 50, 95, 100]
        ).tolist(),
        max_delta=float(np.abs(delta).max()),
        norm=float(np.linalg.norm(delta)),
        changed=int((np.linalg.norm(delta, axis=-1) > 0).sum()),
    )
    print(summary["parents"])
    (G / "audit.json").write_text(json.dumps(summary, indent=1))


def coverage():
    """How often did the original router send mass to the experts we changed?"""
    with np.load(G / "masks.npz") as f:
        counts = {k: f[k].sum(-1) for k in ("tree", "energy")}
    roots = {"dictionary": "roots16384", "language": "diagnostic8192"}
    totals = {}
    for label, root in roots.items():
        visits, mass = [], []
        for i in range(40):
            with np.load(OUT / root / f"L{i}.npz") as f:
                ix, w = f["ix"], f["w"].astype(float)
            assert np.allclose(w.sum(1), 1, atol=0.03)
            visits.append(np.bincount(ix.ravel(), minlength=256))
            mass.append(np.bincount(ix.ravel(), weights=w.ravel(), minlength=256))
        mass = np.array(mass)
        mass /= mass.sum(1, keepdims=True)
        if label == "dictionary":
            unseen = np.array(visits) == 0
        for arm, cut in counts.items():
            removed = mass * cut / 512
            totals[label + "-" + arm] = dict(
                no_dictionary_routes=int(cut[unseen].sum()),
                unseen_but_visited=int(cut[unseen & (np.array(visits) > 0)].sum()),
                route_weighted_fraction=float(removed.sum() / 40),
                from_unseen=float(removed[unseen].sum() / 40),
                to_empty_experts=float(mass[cut == 512].sum() / 40),
                layers=removed.sum(1).tolist(),
            )
    print(
        {
            k: {p: v for p, v in row.items() if p != "layers"}
            for k, row in totals.items()
        }
    )
    (G / "coverage.json").write_text(json.dumps(totals, indent=1))


def recipients():
    """Edge popularity, stored coefficient precision, and actual route frequencies."""
    links = np.zeros((40, 768), np.int64)
    for i in range(1, 40):
        path = G / f"edges{i}.npz"
        if not path.exists():
            continue
        with np.load(path) as f:
            idx = f["parent"][f["beta"] != 0]
            links += np.bincount(idx, minlength=links.size).reshape(links.shape)
    assert int(links.sum()) == read(G / "audit.json")["parents"]["edges"]
    delta = np.load(G / "delta.npy", mmap_mode="r")
    orig = np.stack([np.sum(a.astype(float) ** 2, axis=1) for a in delta])
    stored = np.stack(
        [np.sum(a.astype("f2").astype(float) ** 2, axis=1) for a in delta]
    )
    with np.load(G / "masks.npz") as f:
        cut = f["tree"].sum(2)

    def describe(index):
        i, j = divmod(int(index), 768)
        desc = dict(
            layer=i,
            source="shared" if j < 512 else "routed",
            unit=j % 512,
            edges=int(links[i, j]),
            squared_share=float(orig[i, j] / orig.sum()),
        )
        if j >= 512:
            desc["own_channels_cut"] = int(cut[i, j - 512])
            for name in ("roots16384", "diagnostic8192"):
                with np.load(OUT / name / f"L{i}.npz") as f:
                    present = f["ix"] == j - 512
                    desc[name] = dict(
                        rows=len(present),
                        routed=int(present.sum()),
                        weight=float(
                            f["w"][present].astype(float).sum() / len(present)
                        ),
                    )
        return desc

    result = dict(
        links_per_layer=links.sum(1).tolist(),
        squared_share=(orig.sum(1) / orig.sum()).tolist(),
        largest_edge_counts=[describe(i) for i in np.argsort(-links.ravel())[:10]],
        largest_updates=[describe(i) for i in np.argsort(-orig.ravel())[:10]],
        nonzero_before=int(np.count_nonzero(orig)),
        nonzero_fp16=int(np.count_nonzero(stored)),
        ratio_squared=float(stored.sum() / orig.sum()),
    )
    (G / "recipients.json").write_text(json.dumps(result, indent=1))


def metrics():
    result = {}
    for name in ("dual", "sibling", "prune", "energy"):
        path = OUT / f"global-{name}"
        if not (path / "probe.json").exists():
            continue
        rows = read(path / "probe.json")
        checks = read(path / "checks.json")
        entry = {
            k: float(np.mean([r[k] for r in rows])) for k in ("kl", "nll", "parent")
        }
        entry.update(
            agree=sum(r["hits"] for r in rows),
            max_identity=max(r["identity"] for r in checks["rows"]),
        )
        if (path / "calls.json").exists():
            entry["calls"] = read(path / "calls.json")
        result[name] = entry
        print(name, {k: v for k, v in entry.items() if k != "calls"})
    (G / "metrics.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    if not (G / "audit.json").exists():
        audit()
    coverage()
    recipients()
    metrics()
