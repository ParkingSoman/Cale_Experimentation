"""Fit signed evidence-position amplitudes along a frozen word direction using training only."""

import json
import numpy as np
from head_capture import ROOT, locate
from head_probe import bank, forward
from head_search import screen
from kant_capture import HERE, digest, check_identity, open_teacher, save_json, OUT
from kant_pairs import KANT_AXES, build, TRAIN_DOMAINS
from kant_metrics import SEED


def schedule_rows(eng, ps):
    rows, sites = locate(eng, ps)
    slots = []
    for idx, ((ids, end), (word, _, _, _, _)) in enumerate(zip(rows, sites)):
        p = ps[idx // 2]
        if p.axis == KANT_AXES[0]:
            body = (p.positive, p.negative)[idx % 2]
            # The two commands have opposite roles. Bind by the tracked object.
            prefix = body.split(" the state of ")
            assert len(prefix) == 3

            def at(text):
                tokens = eng.tok.encode(text, add_special_tokens=False)
                pos = end + 1 - len(eng.tok.encode(body, add_special_tokens=False))
                assert ids[pos : pos + len(tokens)] == list(tokens)
                return pos + len(tokens) - 1

            first, second = at(prefix[0]), at(" the state of ".join(prefix[:2]))
            assert word in (first, second)
            other = second if first == word else first
            slot = [word, word + 1, word + 2, other, other + 1, other + 2]
        elif p.axis == KANT_AXES[1]:
            slot = [word - 1, word, word + 1, word + 2, end - 1]
        elif p.axis == KANT_AXES[2]:
            slot = [word, word + 1, word + 2, word + 3, word + 4, end - 1]
        else:
            slot = [word, word + 1, word + 2, end - 2, end - 1]
        if len(set(slot)) != len(slot) or min(slot) < 0 or max(slot) >= end:
            raise ValueError((slot, word, end, p.axis))
        slots.append(slot)
    return rows, np.array(slots)


def capture_profile(eng, ps, data):
    import mlx.core as mx

    if any(p.domain not in TRAIN_DOMAINS for p in ps):
        raise ValueError("Training only")
    v = mx.array(data["v"])
    mask = mx.array(data["mask"])
    layers = list(bank(eng))
    values = []
    for start in range(0, len(ps), 2):
        rows, slots = schedule_rows(eng, ps[start : start + 2])
        size = np.array([len(row[0]) for row in rows])
        order = np.argsort(size, kind="stable")
        j = mx.array((slots + size.max() - size[:, None])[order].astype(np.int32))
        bi = mx.arange(len(rows))[:, None]
        records = []
        # Cache the original output projections before installing the capture hooks.
        projs = [getattr(block, key) for block, key, _ in layers]

        def observe(idx, z, n):
            masked = mx.where(mask[idx], z[bi, j], mx.zeros_like(z[bi, j]))
            scores = projs[idx](masked).astype(mx.float32) @ v[idx]
            records.append(scores)
            return z

        forward(eng, rows, observe)
        values.extend(np.asarray(mx.stack(records, axis=1))[np.argsort(order)])
    z = np.asarray(values).reshape(len(ps), 2, 40, -1)
    return z[:, 0] - z[:, 1]


def main():
    eng = open_teacher()
    check_identity(eng)
    root = ROOT / "scheduled"
    root.mkdir(exist_ok=True)
    cfg = dict(
        seed=SEED,
        checkpoint=digest(OUT / "checkpoint.json"),
        sources={
            f: digest(HERE / f)
            for f in [
                "head_schedule.py",
                "head_search.py",
                "head_probe.py",
                "head_capture.py",
                "kant_pairs.py",
            ]
        },
    )
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Changed schedule")
    save_json(path, cfg)
    for axis in [KANT_AXES[i] for i in [2, 3, 1, 0]]:
        name = f"{axis}_word_4"
        source = ROOT / "sparse" / f"{name}.npz"
        data = dict(np.load(source))
        stats = json.loads(source.with_suffix(".json").read_text())
        train = [p for p in build("train", 1) if p.axis == axis]
        dev = [p for p in build("dev", 1) if p.axis == axis]
        rows, pos = schedule_rows(eng, dev)
        # A fixed, balanced pilot subset to estimate the profile, independent of dev.
        indices = [
            j
            for j, p in enumerate(train)
            if (p.entity + p.start + TRAIN_DOMAINS.index(p.domain)) % 4 == 0
        ]
        assert len(indices) == 32
        dest = root / f"{name}.npz"
        if not dest.exists():
            diff = capture_profile(eng, [train[i] for i in indices], data)
            data["scale"] = diff.mean(0)
            if (np.linalg.norm(data["scale"], axis=1) == 0).any():
                raise ValueError("Inactive layer")
            np.savez(dest, **data)
            save_json(
                dest.with_suffix(".json"),
                dict(indices=indices, word=digest(source), **stats),
            )
        else:
            data = dict(np.load(dest))
        for s in [0.65, 1.25, 2.0]:
            file = root / f"{name}_pilot_{s}.json"
            if file.exists():
                continue
            print(axis, s, flush=True)
            report = screen(eng, dev, rows, pos, data, s, stats["auroc"])
            save_json(
                file,
                dict(
                    axis=axis,
                    candidate=digest(dest),
                    strength=s,
                    site="schedule",
                    auroc=stats["auroc"],
                    **report,
                ),
            )


if __name__ == "__main__":
    main()
