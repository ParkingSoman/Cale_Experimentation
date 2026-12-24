"""Test fixed projected attention writes across every layer, on development only."""

import argparse
from contextlib import contextmanager
import json
import numpy as np
from head_capture import ROOT, SITES, locate
from head_probe import bank, forward
from head_fit import fit_heads, site_indices
from kant_capture import HERE, OUT, check_identity, digest, open_teacher, save_json
from kant_metrics import SEED, GATES
from kant_pairs import build, KANT_AXES
from qualify_kant import PILOT, causal_metrics, promising


@contextmanager
def intervene(eng, positions, data, strength, arm):
    import mlx.core as mx

    key = (
        "random"
        if arm.startswith("random_")
        else "shuffle"
        if arm.startswith("shuffle_")
        else "v"
    )
    v = mx.array(data[key])
    center = mx.array(data["center"])
    amp = mx.array(data["scale"] * strength * (-1 if arm.endswith("minus") else 1))
    positions = np.asarray(positions).reshape(len(positions), -1)
    if any(len(set(row)) != len(row) for row in positions):
        raise ValueError("Duplicate sites")
    if amp.ndim == 2:
        if amp.shape != (40, positions.shape[1]):
            raise ValueError("Mismatched intervention profile")
        amp = amp[:, :, None]
    bi = mx.arange(len(positions))[:, None]
    j = mx.array(positions.astype(np.int32))
    original = []
    seen = set()
    try:
        for idx, (block, attr, _) in enumerate(bank(eng)):
            proj = getattr(block, attr)
            original.append((block, attr, proj))

            def write(z, idx=idx, proj=proj):
                seen.add(idx)
                h = proj(z)
                old = h[bi, j].astype(mx.float32)
                if arm in ("remove", "restore"):
                    component = ((old - center[idx]) @ v[idx])[..., None] * v[idx]
                    edited = old - component
                    if arm == "restore":
                        edited = edited + component
                else:
                    edited = old + amp[idx] * v[idx]
                h[bi, j] = edited.astype(h.dtype)
                return h

            setattr(block, attr, write)
        yield
        if seen != set(range(40)):
            raise RuntimeError("Missing attention writes")
    finally:
        for block, attr, proj in original:
            setattr(block, attr, proj)


def measure(
    eng, rows, positions, data, strength, arms=("plus", "minus"), labels=("Yes", "No")
):
    result = {k: [] for k in arms}
    for start in range(0, len(rows), 4):
        batch = rows[start : start + 4]
        sizes = np.array([len(r[0]) for r in batch])
        pos = (
            np.asarray(positions[start : start + 4]).reshape(len(batch), -1)
            + sizes.max()
            - sizes[:, None]
        )[np.argsort(sizes, kind="stable")]
        for arm in arms:
            if arm == "clean":
                m = forward(eng, batch, labels=labels)
            else:
                with intervene(eng, pos, data, strength, arm):
                    m = forward(eng, batch, labels=labels)
            if not np.isfinite(m).all():
                raise ArithmeticError("Non-finite output")
            result[arm].extend(m.tolist())
    return result


def screen(eng, dev, rows, positions, data, strength, auc, *, measure_fn=None):
    measure_fn = measure if measure_fn is None else measure_fn
    ii = []
    margins = {"plus": [], "minus": []}
    stages = []
    for indices in [PILOT[:4], PILOT[4:], [i for i in range(32) if i not in PILOT]]:
        ix = [i * 2 + j for i in indices for j in (0, 1)]
        extra = measure_fn(
            eng, [rows[t] for t in ix], [positions[t] for t in ix], data, strength
        )
        ii.extend(indices)
        for k in margins:
            margins[k].extend(extra[k])
        metrics = causal_metrics([dev[i] for i in ii], margins)
        stages.append(metrics)
        print(len(ii), metrics["hits"], round(metrics["shift"], 2), flush=True)
        if not promising(metrics) or auc < GATES["auroc"]:
            break
    return dict(
        pairs=ii,
        margins=margins,
        stages=stages,
        passed=len(ii) == 32 and promising(metrics) and auc >= GATES["auroc"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--axes", nargs="+", choices=KANT_AXES, default=KANT_AXES[::-1])
    ap.add_argument(
        "--sites",
        nargs="+",
        choices=[*SITES, "span", "pair"],
        default=["word", "subject", "following", "operation", "prompt"],
    )
    ap.add_argument("--top", type=int, choices=[1, 2, 4, 8, 16, 32], default=4)
    ap.add_argument("--strengths", nargs="+", type=float, default=[0.6, 1.5])
    ap.add_argument("--groups", action="store_true")
    args = ap.parse_args()
    if not all(np.isfinite(s) and s > 0 for s in args.strengths):
        ap.error("Positive strengths only")
    eng = open_teacher()
    check_identity(eng)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if manifest["checkpoint"] != digest(OUT / "checkpoint.json") or any(
        digest(HERE / p) != v for p, v in manifest["source"].items()
    ):
        raise ValueError("Mismatched captures")
    path = ROOT / args.label
    path.mkdir(exist_ok=True)
    cfg = dict(
        capture=digest(ROOT / "manifest.json"),
        sources={
            p: digest(HERE / p)
            for p in [
                "head_search.py",
                "head_fit.py",
                "head_groups.py",
                "qualify_kant.py",
                "kant_metrics.py",
            ]
        },
        seed=SEED,
        indices=list(PILOT),
        gates=GATES,
    )
    if (path / "manifest.json").exists() and json.loads(
        (path / "manifest.json").read_text()
    ) != cfg:
        raise ValueError("Use fresh label")
    save_json(path / "manifest.json", cfg)
    for site in args.sites:
        for axis in args.axes:
            dev = [p for p in build("dev", 1) if p.axis == axis]
            rows, sites = locate(eng, dev)
            positions = np.asarray(sites)[:, site_indices(site)]
            name = f"{axis}_{site}_{args.top}"
            candidate = path / f"{name}.npz"
            stats = path / f"{name}.json"
            if stats.exists() and candidate.exists():
                data = dict(np.load(candidate))
                metrics = json.loads(stats.read_text())
            else:
                data, metrics = fit_heads(eng, axis, site, args.top)
                np.savez(candidate, **data)
                save_json(stats, metrics)
            auc = metrics["auroc"]
            print(name, round(auc, 3), flush=True)
            if (
                args.groups
                and site == "word"
                and not candidate.with_suffix(".groups.json").exists()
            ):
                from head_groups import groups, swaps

                seed = SEED + KANT_AXES.index(axis)
                arms = groups(data["mask"], manifest["heads"], seed)
                out = swaps(eng, [dev[j] for j in PILOT[:4]], arms)
                print(axis, out["metrics"], flush=True)
                save_json(
                    candidate.with_suffix(".groups.json"),
                    dict(
                        seed=seed,
                        candidate=digest(candidate),
                        indices=list(PILOT[:4]),
                        **out,
                    ),
                )
            for s in args.strengths:
                dest = path / f"{name}_pilot_{s}.json"
                if dest.exists():
                    continue
                print(s, end=" ", flush=True)
                report = screen(eng, dev, rows, positions, data, s, auc)
                save_json(
                    dest,
                    dict(
                        axis=axis,
                        site=site,
                        strength=s,
                        candidate=digest(candidate),
                        auroc=auc,
                        **report,
                    ),
                )
                if auc < GATES["auroc"]:
                    break


if __name__ == "__main__":
    main()
