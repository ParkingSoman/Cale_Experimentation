"""Compare two whole-tree sequences, their materialized writes and real work."""

import hashlib
import json
from pathlib import Path
import numpy as np
from tree_scores import OUT, load, collect
from tree_crosscheck import math_check

ROOT = OUT / "live"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(mode, count):
    folder = ROOT / f"{mode}-40-{count}"
    stat = load(folder / "report.json")
    assert stat["n"] == count
    for k in ("steps", "updates"):
        assert stat[k] == digest(folder / f"{k}.npz")
    with np.load(folder / "steps.npz") as d:
        x = {k: d[k] for k in ("seq", "cost", "parent", "beta")}
    assert len(np.unique(x["seq"])) == count
    assert np.isfinite(x["cost"]).all() and (x["cost"] >= 0).all()
    with np.load(folder / "updates.npz") as d:
        edits = np.zeros((40 * 768, 2048), "f")
        edits[d["ids"]] = d["delta"]
    nz = x["beta"] != 0
    gap = x["seq"][:, None] // (512 * 256) - x["parent"].astype(int) // 768
    assert np.all(gap[nz] > 0)
    paid = nz.any(1)
    checks = stat["audit"]
    metrics = dict(
        runtime=stat["runtime"],
        stats=stat["stats"],
        charged_sse=float(x["cost"].sum()),
        paid=int(paid.sum()),
        skips=int((gap[nz] > 1).sum()),
        max_distance=int(gap[nz].max(initial=0)),
        update_norm=float(np.linalg.norm(edits)),
        update_norm_fp16=float(np.linalg.norm(edits.astype("f2").astype("f"))),
        units=int(np.any(edits != 0, 1).sum()),
        units_fp16=int(np.any(edits.astype("f2") != 0, 1).sum()),
        audits=len(checks),
        max_error=max((r["max_error"] for r in checks), default=None),
        top_four=sum(r["same_four"] for r in checks),
        top_sixteen=sum(r["same_sixteen"] for r in checks),
        cpu_top_four=sum(r["cpu_four"] for r in checks),
        cpu_max=max((r["cpu_max_error"] for r in checks), default=None),
        max_gram_error=stat["max_gram_error"],
        source=stat["source"],
    )
    return x, edits, metrics


def compare(count):
    a, u, live = read("dynamic", count)
    b, v, fixed = read("frozen", count)
    assert live["source"] == fixed["source"]
    common, i, j = np.intersect1d(a["seq"], b["seq"], return_indices=True)

    def ordered(x, idx):
        ids = x["parent"][idx]
        rank = np.argsort(ids, axis=1)
        return np.sort(ids, axis=1), np.take_along_axis(x["beta"][idx], rank, axis=1)

    p, c = ordered(a, i)
    q, d = ordered(b, j)
    pay = (c != 0).any(1) | (d != 0).any(1)
    first = np.flatnonzero(a["seq"] != b["seq"])
    out = dict(
        dynamic=live,
        frozen=fixed,
        different_positions=len(first),
        first_different_1based=int(first[0] + 1) if first.size else None,
        replaced=count - len(common),
        common_paid=int(pay.sum()),
        different_ancestry_on_common_paid=int(((p != q).any(1) & pay).sum()),
        different_beta=int((c != d).any(1).sum()),
        different_costs=int((a["cost"][i] != b["cost"][j]).sum()),
        max_shift_in_order=int(np.max(np.abs(i - j))),
        update_l2_difference=float(np.linalg.norm(u - v)),
        different_fp16_scalars=int(np.sum(u.astype("f2") != v.astype("f2"))),
        different_bf16_scalars=int(np.sum(bf16(u) != bf16(v))),
        prefixes={},
    )
    for n in [16384, 32768, count]:
        if n <= count:
            out["prefixes"][n] = dict(
                replaced=n - len(np.intersect1d(a["seq"][:n], b["seq"][:n])),
                cost_delta=float(a["cost"][:n].sum() - b["cost"][:n].sum()),
            )
    return out


def bf16(x):
    # Deployment first converts to float16 and then the projection's dtype.
    u = x.astype("f2").astype("f").view("u4")
    code = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    code[code == 0x8000] = 0
    return code


def tile_difference(a, b):
    counts = [0, 0]
    for i in range(40):
        with np.load(ROOT / a / f"D{i}.npz") as x, np.load(ROOT / b / f"D{i}.npz") as y:
            for k in ("index", "read", "write"):
                np.testing.assert_array_equal(x[k], y[k])
            u, v = x["tiles"], y["tiles"]
            counts[0] += int(np.count_nonzero(u != v))
            counts[1] += int(np.count_nonzero(bf16(u) != bf16(v)))
    return dict(fp16=counts[0], bf16=counts[1])


def resample(label="crossfit25"):
    sample = [r for r in load(ROOT / f"{label}-rows.json") if not r["example"]]
    ids, ix = np.unique(
        [r["layer"] * 256 + r["expert"] for r in sample], return_inverse=True
    )
    names = list(sample[0]["trials"])
    totals = {
        name: np.bincount(ix, [r["trials"][name]["sse"] for r in sample])
        for name in names
    }
    a = np.stack([totals[k] for k in names], 1)
    # With the same sibling refit, predictions are affine in the parent
    # payment. The squared change is at least the observed off-route charge.
    # This gives a deterministic gain floor for each resampled population.
    base = totals["siblings"]
    for key in ("joint", "reranked"):
        off = np.bincount(ix, [r["trials"][key]["off"] for r in sample])
        for alpha in (0.125, 0.25, 0.5):
            ceiling = (
                (1 - alpha) * base + alpha * totals[key] - alpha * (1 - alpha) * off
            )
            if f"{key}_{alpha}" in totals:
                assert np.all(totals[f"{key}_{alpha}"] <= ceiling + 1e-12)
            names.append(f"{key}_gain_floor_{alpha}")
            a = np.column_stack((a, ceiling))
    rng = np.random.default_rng(73)
    draws = np.array([a[rng.integers(0, len(a), len(a))].sum(0) for _ in range(5000)])
    d = (1 - draws / draws[:, names.index("siblings"), None]) * 1e6
    delta = d[:, names.index("reranked")] - d[:, names.index("joint")]
    return dict(
        clusters=len(ids),
        n=5000,
        seed=73,
        units="ppm of sibling error",
        gain_floor_ppm={
            name: 1e6 * (1 - float(a[:, j].sum() / base.sum()))
            for j, name in enumerate(names)
            if "_gain_floor_" in name
        },
        range95={
            key: np.percentile(v, [2.5, 97.5]).tolist()
            for key, v in zip(names, d.T, strict=True)
        },
        rerank_gain_over_joint=np.percentile(delta, [2.5, 97.5]).tolist(),
    )


def subgroups():
    """Exploratory support and exact-RMS checks on the same sampled removals."""
    fitted = load(ROOT / "joint25-rows.json")
    held = load(ROOT / "shrink25-rows.json")
    primary = load(ROOT / "crossfit25-rows.json")
    groups = {}
    for x, y, ref in zip(fitted, held, primary, strict=True):
        assert all(
            x[k] == y[k] == ref[k] for k in ("layer", "expert", "channel", "example")
        )
        assert all(y["trials"][k] == v for k, v in ref["trials"].items())
        if x["example"]:
            continue
        missed = [
            i % 768 >= 512 and count == 0
            for i, count in zip(x["parents"], x["original_overlap"], strict=True)
        ]
        tags = [
            "any_missed" if any(missed) else "none_missed",
            "routes_le_33" if x["routes"] <= 33 else "routes_gt_33",
            "rms_verified" if x["layer"] <= 2 else "rms_drift",
        ]
        if all(missed):
            tags.append("all_missed")
        for tag in tags:
            groups.setdefault(tag, []).append((x["trials"], y["trials"]))
    result = {}
    for label, rows in groups.items():
        record = {"n": len(rows)}
        for j, field in enumerate(("routed", "sse")):
            baseline = sum(row[j]["siblings"][field] for row in rows)
            record[("in_sample_ppm", "held_ppm")[j]] = {
                k: 1e6 * (1 - sum(row[j][k][field] for row in rows) / baseline)
                for k in rows[0][j]
            }
        result[label] = record
    return result


def rerank():
    # Validate deployment on the identical sequence and count really paid links.
    arms = {}
    for mode in ("dynamic", "coact"):
        root = ROOT / f"{mode}-40-65536"
        rec = load(root / "report.json")
        assert digest(root / "steps.npz") == rec["steps"]
        with np.load(root / "steps.npz") as x:
            seq = x["seq"]
            p = x["parent"].astype(int)
            beta = x["beta"]
            if mode == "dynamic":
                reference = seq
            else:
                np.testing.assert_array_equal(reference, seq)
            nz = beta != 0
            assert np.all(((p // 768) < (seq[:, None] // 131072))[nz])
            changes = load(ROOT / f"{mode}-65536" / "transport.json")
            with np.load(root / "updates.npz") as u:
                delta = u["delta"]
                arms[mode] = dict(
                    cost=float(x["cost"].sum()),
                    edges=int(nz.sum()),
                    paid=int(nz.any(1).sum()),
                    parent_rows=len(delta),
                    retained_fp16=int(delta.astype("f2").any(1).sum()),
                    norm=float(np.linalg.norm(delta)),
                    fp16_norm=float(np.linalg.norm(delta.astype("f2").astype("f"))),
                    compiled_parent_relative=changes["direct_parent_relative"],
                )
    return arms


def work():
    result = {}
    vertical = load(ROOT / "vertical.json") if (ROOT / "vertical.json").exists() else {}
    for f in sorted(OUT.glob("cycle-*/seed73/G*/result.json")):
        r = collect(f)
        if r["task"].startswith("G1"):
            base = Path(load(f)["artifact"])
            for t, part in zip(r["turns"], ("original", "work")):
                v = vertical.get(r["model"] + "/" + part)
                if v:
                    assert digest(base / part / "index.html") == v["source"]
                    t["stable_equilibrium_down"] = v["down"]
        if r["task"].startswith("G4"):
            base = Path(load(f)["artifact"])
            for t, part in zip(r["turns"], ("original", "work")):
                try:
                    t["independent"] = math_check(base, part)
                except (OSError, ValueError, KeyError, TypeError) as err:
                    t["independent"] = dict(exact=False, error=str(err))
        result[r["model"] + "/" + r["task"][:2]] = r
    return result


if __name__ == "__main__":
    if (ROOT / "shrink25-rows.json").exists():
        (ROOT / "subgroups.json").write_text(json.dumps(subgroups(), indent=1))
        (ROOT / "shrink-bootstrap.json").write_text(
            json.dumps(resample("shrink25"), indent=1)
        )
    if (ROOT / "crossfit25-rows.json").exists():
        (ROOT / "bootstrap.json").write_text(json.dumps(resample(), indent=1))
    if (ROOT / "coact-65536/complete.json").exists():
        (ROOT / "transfers.json").write_text(json.dumps(rerank(), indent=1))
    if all(
        (ROOT / f"{mode}-40-65536/report.json").exists()
        and load(ROOT / f"{mode}-40-65536/report.json")["n"] == 65536
        for mode in ("dynamic", "frozen")
    ):
        summary = compare(65536)
        if (ROOT / "frozen-65536/complete.json").exists() and not summary["replaced"]:
            summary["sibling_differences"] = tile_difference(
                "dynamic-65536", "frozen-65536"
            )
        (ROOT / "paired.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
    result = work()
    (ROOT / "work.json").write_text(json.dumps(result, indent=1))
    print(list(result))
