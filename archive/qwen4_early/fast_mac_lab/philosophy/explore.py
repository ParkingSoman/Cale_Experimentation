"""Screen fixed pre-question attention directions. No evaluation-domain access."""

import json
from pathlib import Path
from dataclasses import asdict, replace
import numpy as np
from cases import KANT_AXES, make, FAMILIES, PILOT
from collect import ROOT, SLOTS, collect, resident
from kant_capture import inputs, HERE, save_json, digest
from kant_metrics import SEED, unit, discrimination, rank_candidate
from head_probe import bank
from head_search import screen, measure
from head_fit import project
from qualify_kant import causal_metrics
from transfer import probes


def load(axis, split):
    if split not in ("train", "dev"):
        raise ValueError("Sealed")
    z = np.concatenate(
        [
            np.load(ROOT / f"{axis}_{split}_{j}.npy")
            for j in range(0, 128 if split == "train" else 32, 32)
        ]
    )
    return z.reshape(-1, 2, len(SLOTS), 40, 4096)


def direction(delta, heads, n, shared):
    # Average each form of reasoning within domain and give every domain equal weight.
    def norm(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-9)

    x = delta.reshape(-1, 4, 4, 40, 4096)
    forms = norm(norm(x.mean(2)).mean(0))
    mask = []
    for layer, h in enumerate(heads):
        b = forms[:, layer].reshape(4, h, -1)
        score = (b.sum(0) ** 2).sum(-1) - (b * b).sum((0, 2))
        mask.append(
            np.repeat(np.isin(np.arange(h), np.argsort(-score)[:n]), b.shape[-1])
        )
    mask = np.asarray(mask)
    z = norm(forms * mask)
    mean = z.mean(0)
    if shared:
        # Shrink components along which the task families disagree. Only 4x4 per layer.
        r = (z - mean).transpose(1, 0, 2)
        gram = r @ r.transpose(0, 2, 1)
        amp = np.linalg.solve(gram + 0.1 * np.eye(4, dtype="f"), r @ mean[..., None])
        mean = mean - (r.transpose(0, 2, 1) @ amp)[..., 0]
    return unit(mean), mask


def fit(eng, axis, tr, dev, n, shared, site):
    h = [m for _, _, m in bank(eng)]
    rng = np.random.default_rng(SEED + KANT_AXES.index(axis))
    z = tr[:, :, site].astype("f")
    d = z[:, 0] - z[:, 1]
    v, mask = direction(d, h, n, shared)
    a, b = [
        direction(d.reshape(4, 16, 40, -1)[k::2], h, n, shared)[0] for k in range(2)
    ]
    signs = np.concatenate([rng.permutation([1, -1] * 2) for _ in range(16)])
    sh = direction(d * signs[:, None, None].astype("f"), h, n, shared)[0]
    rand = unit(rng.normal(size=v.shape).astype("f") * mask)
    v, a, b, rand, sh = unit(project(eng, np.stack([v, a, b, rand, sh])))
    full = project(eng, z)
    center = full.mean((0, 1))
    scores = np.einsum("nsld,ld->nsl", full - center, v)
    gap = tr[:, 0].mean(axis=0, dtype="f") - tr[:, 1].mean(axis=0, dtype="f")
    scale = np.einsum("tld,ld->lt", project(eng, gap * mask), v)
    if not (np.linalg.norm(scale, axis=-1) > 0).all():
        raise ValueError("Zero schedule")
    data = dict(
        v=v,
        shuffle=sh,
        random=rand,
        mask=mask,
        scale=scale,
        center=center,
        sd=np.maximum(scores.std((0, 1)), 1e-7),
        cosine=(a * b).sum(-1).clip(-1, 1),
    )
    x = project(eng, dev[:, :, site].astype("f"))
    stats = discrimination(data, x)
    stats["family_auc"] = {
        f: discrimination(data, x[i * 4 : i * 4 + 4])["auroc"]
        for i, f in enumerate(FAMILIES[KANT_AXES.index(axis)])
    }
    return data, stats


def locate(eng, ps):
    rows = inputs(eng, ps)
    return rows, np.array([j for _, j in rows])[:, None] + SLOTS


def development(axis):
    ps = make(axis, "dev")
    # Cross orientation and family in the existing nested 4/8 pilot.
    ps[28:30], ps[30:32] = ps[30:32], ps[28:30]
    ps[20:22], ps[22:24] = ps[22:24], ps[20:22]
    assert sum(ps[i].start for i in PILOT) == 4
    return [
        replace(
            p,
            question=p.question.replace(
                "denied from the subject", "denied of the subject"
            ),
        )
        for p in ps
    ]


def run(eng):
    root = ROOT / "search"
    root.mkdir(exist_ok=True)
    manifest = dict(
        seed=SEED,
        captures=digest(ROOT / "manifest.json"),
        sources={
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("transfer.py"),
                HERE / "head_search.py",
                HERE / "head_fit.py",
                HERE / "qualify_kant.py",
                HERE / "kant_metrics.py",
            ]
        },
    )
    dest = root / "manifest.json"
    if dest.exists() and json.loads(dest.read_text()) != manifest:
        raise ValueError("Source changed")
    save_json(dest, manifest)
    for axis in KANT_AXES[::-1]:
        tr, dev = load(axis, "train"), load(axis, "dev")
        ps = development(axis)
        save_json(root / f"{axis}_dev_order.json", [asdict(p) for p in ps])
        rows, pos = locate(eng, ps)
        candidates = []
        for name, n, shared, site in [
            ("boundary", 4, True, 3),
            ("word", 4, True, 2),
            ("dense", 32, False, 3),
        ]:
            stem = root / f"{axis}_{name}"
            cand = stem.with_suffix(".npz")
            if not cand.exists() or not stem.with_suffix(".json").exists():
                data, m = fit(eng, axis, tr, dev, n, shared, site)
                np.savez(cand, **data)
                save_json(
                    stem.with_suffix(".json"),
                    dict(
                        axis=axis, k=n, shared=shared, site=site, sha=digest(cand), **m
                    ),
                )
            info = json.loads(stem.with_suffix(".json").read_text())
            assert digest(cand) == info["sha"]
            candidates.append((info["auroc"], name, cand))
        del tr, dev
        results = []
        for auc, name, cand in sorted(candidates, reverse=True):
            data = dict(np.load(cand))
            for strength in (1.0, 2.0):
                file = root / f"{axis}_{name}_{strength}_screen.json"
                if not file.exists():
                    print(
                        axis, name, "AUROC", round(auc, 3), "dose", strength, flush=True
                    )
                    r = screen(eng, ps, rows, pos, data, strength, auc)
                    save_json(
                        file,
                        dict(
                            auroc=auc,
                            axis=axis,
                            name=name,
                            strength=strength,
                            sha=digest(cand),
                            **r,
                        ),
                    )
                r = json.loads(file.read_text())
                results.append(r)
                if auc < 0.9:
                    break
        valid = [r for r in results if r["passed"]]
        # Independent Kant examples as a diagnostic for the development winner only.
        best = max(
            valid or results,
            key=lambda r: rank_candidate(
                dict(**r["stages"][-1], auroc=r["auroc"], strength=r["strength"])
            ),
        )
        frozen = root / f"{axis}_frozen.json"
        if not frozen.exists():
            save_json(frozen, best)
        assert json.loads(frozen.read_text()) == best
        path = root / f"{axis}_transfer.json"
        if not path.exists():
            sample = probes(axis)
            rows, pos = locate(eng, sample)
            data = dict(np.load(root / f"{axis}_{best['name']}.npz"))
            m = measure(
                eng,
                rows,
                pos,
                data,
                best["strength"],
                ("clean", "plus", "minus", "remove", "restore"),
            )
            stats = causal_metrics(sample, m)
            sign = np.array([p.polarity for p in sample])[:, None] * [1, -1]
            acc = {
                k: float((np.asarray(y).reshape(-1, 2) * sign > 0).mean())
                for k, y in m.items()
            }
            print(
                "Source transfer", axis, stats, "baseline and ablation", acc, flush=True
            )
            save_json(
                path,
                dict(
                    **stats,
                    accuracy=acc,
                    restored=m["clean"] == m["restore"],
                    margins=m,
                    qualified=False,
                ),
            )


if __name__ == "__main__":
    eng = resident()
    collect(eng)
    run(eng)
