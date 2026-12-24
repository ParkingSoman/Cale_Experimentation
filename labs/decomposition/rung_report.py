"""Selection overlap, conditional nulls, exposure, and map limitations. CPU only."""

import json, hashlib
import numpy as np
from rung_math import HOME, BUDGETS, RULES


def load(p):
    return json.loads(p.read_text())


def check(p, expected):
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(p)
    return np.load(p)


def describe():
    folder = HOME / "rank"
    manifest = load(folder / "masks.json")
    eligible = []
    depth = []
    exposures = {name: [] for name in ("fit", "native", "dictionary", "language")}
    actual = []
    for i in range(40):
        tag = f"L{i}.npz"
        with check(folder / tag, load(folder / f"L{i}.json")["hash"]) as f:
            eligible.append(f["eligible"])
            depth.append(f["depth"])
        for name, s in (
            ("fit", HOME / "trace_batch"),
            ("native", HOME / "trace_batch"),
            ("dictionary", HOME.parent / "roots16384"),
            ("language", HOME.parent / "diagnostic8192"),
        ):
            pref = "probe_" if name == "native" else ""
            with np.load(s / tag) as f:
                ids = f[pref + "ix"].ravel()
                w = f[pref + "w"].ravel().astype(float)
                exposures[name].append(
                    np.bincount(ids, weights=w, minlength=256) / w.sum()
                )
        with np.load(HOME / "trace_batch" / tag) as f:
            actual.append(f["hits"])
    eligible = np.array(eligible)
    depth = np.stack(depth)
    live = eligible[..., None]
    stats = dict(
        experts=int(eligible.sum()),
        unseen=int((np.array(actual) == 0).sum()),
        protected=np.argwhere(~eligible).tolist(),
        depth_quantiles=np.percentile(depth, [0, 5, 25, 50, 75, 95, 100]).tolist(),
        cuts={},
    )
    for cut in BUDGETS:
        info = manifest["report"][str(cut)]
        if "sha" not in info:
            stats["cuts"][str(cut)] = info
            continue
        with check(folder / f"cut-{cut}.npz", info["sha"]) as f:
            b, g = [~f[k] for k in RULES]
        assert np.all(b[~eligible]) and np.all(g[~eligible])
        # Separate forced overlap from agreement within eligible experts.
        common = int((b & g & live).sum())
        free = int((b & live).sum())
        expected = float(np.sum(b.sum(2) * g.sum(2) * eligible / 512))
        result = dict(
            common=common,
            free=free,
            shared_fraction=common / max(1, free),
            global_null=free / max(1, eligible.sum() * 512),
            within_expert_null=expected / max(1, free),
            shared_all=float((b & g).sum() / b.sum()),
            kept=int(b.sum()),
            text=info["text"],
        )
        for rule, m in zip(RULES, (b, g)):
            exposure = {
                k: float((np.array(z) * (1 - m.mean(2))).sum(1).mean())
                for k, z in exposures.items()
            }
            widths = m.sum(2)
            result[rule] = dict(
                exposure=exposure,
                depth=np.percentile(depth[m & live], [5, 50, 95]).tolist()
                if free
                else [],
                widths=np.percentile(widths, [0, 5, 25, 50, 75, 95, 100]).tolist(),
                empty=int((widths == 0).sum()),
                full=int((widths == 512).sum()),
            )
        stats["cuts"][str(cut)] = result
        print(
            cut,
            free,
            round(common / max(1, free), 3),
            round(expected / max(1, free), 3),
            flush=True,
        )
    return stats


def audit():
    observed = [r for r in load(HOME / "knockouts.json") if r.get("observed")]
    a = np.array([r["knockout"] for r in observed])
    signs = np.array([1 if r["role"] == "opener" else -1 for r in observed])
    return dict(
        testable=len(a),
        signed=int((a[:, 0] * signs > 0).sum()),
        matched=int((a[:, 1] * signs > 0).sum()),
        stronger=int((np.abs(a[:, 0]) > np.abs(a[:, 1])).sum()),
        prefix_supported=sum(r["prefix_counts"][0] > 0 for r in observed),
        transfer=load(HOME / "audit/summary.json"),
    )


if __name__ == "__main__":
    (HOME / "comparison.json").write_text(
        json.dumps(dict(**describe(), checks=audit()), indent=2, allow_nan=False)
    )
