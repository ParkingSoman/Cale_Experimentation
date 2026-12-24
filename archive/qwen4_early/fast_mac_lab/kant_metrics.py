"""Blind fitting, frozen decision rules and matched-pair statistics. CPU only."""

import json
from pathlib import Path
import numpy as np
from kant_pairs import KANT_AXES, Pair, TRAIN_DOMAINS as TRAIN

GATES = dict(auroc=0.90, directed=0.80, advantage=0.15, unrelated_loss=0.03)
SEED = 20261217
STRENGTHS = (0.01, 0.03, 0.06)
ARMS = (
    "clean",
    "plus",
    "minus",
    "random_plus",
    "random_minus",
    "shuffle_plus",
    "shuffle_minus",
    "remove",
    "restore",
)


def read_axis(root, split, axis):
    path = Path(root) / split
    count = dict(train=128, dev=32, test=64)[split]
    start = KANT_AXES.index(axis) * count
    pairs = [
        Pair(**d)
        for d in json.loads((path / "inputs.json").read_text())["pairs"][
            start : start + count
        ]
    ]
    if len(pairs) != count or any(p.axis != axis for p in pairs):
        raise ValueError("Wrong ordering or split")
    states, margins = [], []
    for i in range(2 * start, 2 * (start + count), 64):
        with np.load(path / f"batch_{i:04}.npz", allow_pickle=False) as data:
            states.append(data["states"])
            margins.append(data["margins"])
    return (
        pairs,
        np.concatenate(states).reshape(count, 2, 2, 40, 2048),
        np.concatenate(margins).reshape(-1, 2),
    )


def unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 1e-12):
        raise ValueError("Zero or invalid contrast. No filler vectors allowed.")
    return x / norms


def auc(pos, neg):
    d = np.asarray(pos)[:, None] - np.asarray(neg)[None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def fit(pairs, x, seed, method="mean"):
    # x[pair, side, layer, neuron]. Opposite phrasings share entity, never split them.
    if any(p.domain not in TRAIN for p in pairs):
        raise ValueError("Training split only")
    delta = x[:, 0] - x[:, 1]
    rng = np.random.default_rng(seed)
    train = np.arange(len(pairs))

    def extract(rows, diffs):
        parts = []
        for domain in sorted({pairs[j].domain for j in rows}):
            poles = []
            for pol in (-1, 1):
                idx = [
                    j
                    for j in rows
                    if pairs[j].domain == domain and pairs[j].polarity == pol
                ]
                block = diffs[idx]
                if method == "normalized":
                    block = block / np.maximum(
                        np.linalg.norm(block, axis=-1, keepdims=True), 1e-8
                    )
                elif method != "mean":
                    raise ValueError(method)
                poles.append(unit(block.mean(0)))
            parts.append(unit(sum(poles)))
        return unit(sum(parts))

    v = extract(train, delta)
    # Split by domain, not by paraphrase or question polarity.
    a, b = [
        extract([j for j, p in enumerate(pairs) if p.domain in TRAIN[k::2]], delta)
        for k in (0, 1)
    ]
    # Random signs assigned in balanced blocks, same for both question polarities.
    signs = np.concatenate([rng.permutation([1, -1] * 8) for _ in TRAIN]).repeat(2)
    shuffled = extract(train, delta * signs[:, None, None])
    random = unit(rng.standard_normal(v.shape).astype(np.float32))
    center = x.mean((0, 1))
    scores = np.einsum("nsld,ld->nsl", x - center, v)
    return dict(
        v=v,
        center=center,
        sd=np.maximum(scores.std((0, 1)), 1e-7),
        scale=np.linalg.norm(x, axis=-1).mean((0, 1)),
        random=random,
        shuffle=shuffled,
        cosine=(a * b).sum(-1).clip(-1, 1),
    )


def discrimination(fit_data, x):
    z = (
        np.einsum("nsld,ld->nsl", x - fit_data["center"], fit_data["v"])
        / fit_data["sd"]
    )
    layer_auc = [auc(z[:, 0, i], z[:, 1, i]) for i in range(z.shape[-1])]
    pooled = z.mean(-1)
    return dict(
        auroc=auc(pooled[:, 0], pooled[:, 1]),
        layer_auroc=layer_auc,
        mean_layer_auroc=float(np.mean(layer_auc)),
        reproducibility=float(fit_data["cosine"].mean()),
        layer_cosine=fit_data["cosine"].tolist(),
    )


def effect(pairs, plus, minus):
    # Both prompts must shift toward the positive concept when the sign is reversed.
    # Invert Yes/No interpretation for reversed questions. Never use gold to steer.
    sign = np.array([p.polarity for p in pairs])[:, None]
    shift = sign * (np.asarray(plus).reshape(-1, 2) - np.asarray(minus).reshape(-1, 2))
    return float(np.all(shift > 0, axis=1).mean()), float(shift.mean())


def score(pairs, stats, arms, unrelated_margins, labels):
    margins = {k: np.asarray(arms[k]).reshape(len(pairs), 2) for k in ARMS}
    if not all(np.isfinite(m).all() for m in margins.values()):
        raise ArithmeticError("Invalid steering margin")
    sign = np.array([p.polarity for p in pairs])[:, None] * np.array([1, -1])
    acc = {k: float((sign * m > 0).mean()) for k, m in margins.items()}
    rates = {}
    for prefix in ("", "random_", "shuffle_"):
        rates[prefix + "directed"], rates[prefix + "shift"] = effect(
            pairs, margins[prefix + "plus"], margins[prefix + "minus"]
        )
    rates["advantage"] = rates["directed"] - max(
        rates["random_directed"], rates["shuffle_directed"]
    )
    unrelated = {
        k: float(np.mean(np.asarray(m) * np.where(labels, 1, -1) > 0))
        for k, m in unrelated_margins.items()
    }
    loss = unrelated["clean"] - min(unrelated[k] for k in ("plus", "minus", "remove"))
    report = dict(
        **stats,
        **rates,
        accuracy=acc,
        unrelated_accuracy=unrelated,
        unrelated_loss=loss,
        restored=bool(np.array_equal(margins["clean"], margins["restore"])),
    )
    report["failed"] = [
        k
        for k, limit in GATES.items()
        if (report[k] > limit if k == "unrelated_loss" else report[k] < limit)
    ]
    if not report["restored"]:
        report["failed"].append("restoration")
    return report


def rank_candidate(row):
    """Use transfer and causal effects only. No layer or reproducibility cutoff."""
    # Equal numbers of direct and reversed questions. Their arithmetic mean
    # can reward a fixed token preference, while the harmonic mean cannot.
    low = row["worst_polarity"]
    high = 2 * row["directed"] - low
    transfer = 2 * low * high / (low + high) if low + high else 0.0
    return (
        row["auroc"] >= GATES["auroc"],
        transfer,
        row["directed"],
        row["worst_polarity"],
        row["auroc"],
        row["shift"],
        -row["strength"],
    )


def diagnostic_by_domain(pairs, data, x, arms):
    out = {}
    for name in sorted({p.domain for p in pairs}):
        idx = [i for i, p in enumerate(pairs) if p.domain == name]
        rates = {}
        for prefix in ("", "random_", "shuffle_"):
            plus, minus = [
                arms[prefix + arm].reshape(-1, 2)[idx] for arm in ("plus", "minus")
            ]
            rates[prefix + "directed"], rates[prefix + "shift"] = effect(
                [pairs[j] for j in idx], plus, minus
            )
        out[name] = dict(
            **rates, auroc=discrimination(data, x[idx])["auroc"], pairs=len(idx)
        )
    return out
