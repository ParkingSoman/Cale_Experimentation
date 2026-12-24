"""Run with python3 -B -u qualify_kant.py. All qualification is non-code."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from kant_capture import OUT, SITES, digest, inputs, save_json
from kant_capture import run_batches, open_teacher, capture_split, check_identity, BATCH
from kant_metrics import (
    ARMS,
    GATES,
    SEED,
    STRENGTHS,
    discrimination,
    diagnostic_by_domain,
    rank_candidate,
    effect,
    fit,
    read_axis,
    score,
)
from kant_pairs import KANT_AXES, unrelated, build


def make_hook(eng, site, data, strength, arm):
    import mlx.core as mx

    direction = (
        "random"
        if arm.startswith("random_")
        else "shuffle"
        if arm.startswith("shuffle_")
        else "v"
    )
    vectors = mx.array(data[direction])
    center = mx.array(data["center"])
    scale = mx.array(data["scale"])
    sign = -1 if arm.endswith("minus") else 1
    seen = set()
    suffix = bool(data.get("suffix", False)) and site == 0

    def hook(layer, h, bi, loc, idx):
        seen.add(layer)
        j = loc if site == 0 else mx.full((len(idx),), h.shape[1] - 1, dtype=mx.int32)
        v = vectors[layer]
        if suffix:
            # Keep total squared addition per layer constant across prefix lengths.
            # Causality prevents writes here from changing earlier evidence.
            mask = mx.arange(h.shape[1])[None, :] >= j[:, None]
            old = h.reshape(len(idx), h.shape[1], eng.HC, eng.D).astype(mx.float32)
            if arm in ("remove", "restore"):
                projection = (old.mean(axis=2) - center[layer]) @ v
                component = projection[..., None, None] * v
                edited = old - component
                if arm == "restore":
                    edited = edited + component
            else:
                amp = (
                    sign
                    * strength
                    * scale[layer]
                    * mx.rsqrt((h.shape[1] - j).astype(mx.float32))
                )
                edited = old + amp[:, None, None, None] * v
            return mx.where(mask[..., None], edited.reshape(h.shape).astype(h.dtype), h)
        old = h[bi, j].reshape(len(idx), eng.HC, eng.D).astype(mx.float32)
        if arm in ("remove", "restore"):
            component = ((old.mean(axis=1) - center[layer]) @ v)[:, None, None] * v
            edited = old - component
            if arm == "restore":
                edited = edited + component
        else:
            edited = old + sign * strength * scale[layer] * v
        h[bi, j] = edited.reshape(len(idx), -1).astype(h.dtype)
        return h

    return hook, seen


def get_probe_rows(eng):
    rows = []
    labels = []
    for text, y in unrelated():
        ids = eng.encode_prompt(text)
        prefix = list(
            eng.tok.encode(text.split(" Answer")[0], add_special_tokens=False)
        )
        at = next(i for i in range(len(ids)) if ids[i : i + len(prefix)] == prefix)
        rows.append((ids, at + len(prefix) - 1))
        labels.append(y)
    return rows, labels


def measure(eng, path, rows, site, data, strength, arms):
    # Checkpoint matched intervention groups with identical padding and batch sizes.
    res = json.loads(path.read_text()) if path.exists() else {}
    pending = [arm for arm in arms if arm not in res]
    for start in range(0, len(pending), 4):
        t0 = time.monotonic()
        block = pending[start : start + 4]
        hooks = [
            (None, None)
            if arm == "clean"
            else make_hook(eng, site, data, strength, arm)
            for arm in block
        ]
        measured = [run_batches(eng, rows, intervention=hook) for hook, _ in hooks]
        for arm, (_, seen), (m, _) in zip(block, hooks, measured):
            if seen is not None and seen != set(range(40)):
                raise RuntimeError("Missing intervention layers")
            res[arm] = m.tolist()
        save_json(path, res)
        print(path.stem, block, round(time.monotonic() - t0, 2), "s", flush=True)
    return res


# Fixed, nested sample. Each scenario is asked in both directions.
# The eight pairs jointly cross initial states, clause orders and vocabulary.
PILOT = (0, 1, 30, 31, 10, 11, 20, 21)


def causal_metrics(pairs, margins):
    pm = [np.asarray(margins[k]).reshape(len(pairs), 2) for k in ("plus", "minus")]
    rate, shift = effect(pairs, *pm)
    sign = np.array([p.polarity for p in pairs])
    hit = ((pm[0] - pm[1]) * sign[:, None] > 0).all(axis=1)
    hits = [int(hit[sign == pol].sum()) for pol in (-1, 1)]
    return dict(
        n=len(pairs),
        directed=rate,
        shift=shift,
        hits=hits,
        worst_polarity=min(hits) * 2 / len(pairs),
    )


def promising(row):
    if row["n"] == 4:
        return sum(row["hits"]) >= 3
    return row["worst_polarity"] >= 0.75 and row["directed"] >= 0.75


def screen(eng, root, axis, dev, rows, site, data, strength):
    prefix = f"{axis}_{SITES[site]}"
    full = root / f"{prefix}_dev_{strength}.json"
    cache = json.loads(full.read_text()) if full.exists() else None
    combined = {"plus": [], "minus": []}
    for offset in (0, 4):
        indices = [2 * i + j for i in PILOT[offset : offset + 4] for j in (0, 1)]
        if cache is not None:
            values = {k: [cache[k][j] for j in indices] for k in combined}
        else:
            values = measure(
                eng,
                root / f"{prefix}_pilot_{strength}_{offset}.json",
                [rows[i] for i in indices],
                site,
                data,
                strength,
                ("plus", "minus"),
            )
        for k in combined:
            combined[k].extend(values[k])
        row = causal_metrics([dev[i] for i in PILOT[: offset + 4]], combined)
        if not promising(row):
            break
    return row


def develop(eng, root, axis, method):
    fit_root = OUT if method == "mean" else root
    ps, x, _ = read_axis(fit_root, "train", axis)
    dev, dx, _ = read_axis(fit_root, "dev", axis)
    seed = SEED + KANT_AXES.index(axis)
    candidates = [fit(ps, x[:, :, s], seed, method) for s in range(2)]
    for data in candidates:
        data["suffix"] = np.array(method == "normalized")
    metrics = [discrimination(d, dx[:, :, s]) for s, d in enumerate(candidates)]
    rows = inputs(eng, dev)
    doses = []
    pilot = []
    for site, data in enumerate(candidates):
        for strength in STRENGTHS:
            meta = dict(site=site, strength=strength, auroc=metrics[site]["auroc"])
            row = screen(eng, root, axis, dev, rows, site, data, strength)
            passed = promising(row) and meta["auroc"] >= GATES["auroc"]
            pilot.append(dict(**meta, **row, passed=passed))
            if not passed:
                continue
            m = measure(
                eng,
                root / f"{axis}_{SITES[site]}_dev_{strength}.json",
                rows,
                site,
                data,
                strength,
                ("plus", "minus"),
            )
            doses.append(dict(**meta, **causal_metrics(dev, m)))
    report = dict(
        seed=seed, development=dict(zip(SITES, metrics)), pilot=pilot, doses=doses
    )
    save_json(root / f"{axis}_screen.json", report)
    if not doses:
        print(axis, "screened out on small sample", flush=True)
        return dict(**report, failed=["pilot"])
    if not any(promising(d) for d in doses):
        print(axis, "screened out on development confirmation", flush=True)
        return dict(**report, failed=["development"])
    doses = [d for d in doses if promising(d)]
    best = max(doses, key=rank_candidate)
    site = best["site"]
    data = candidates[site]
    cfg = dict(
        site=SITES[site],
        seed=seed,
        development=dict(zip(SITES, metrics)),
        doses=doses,
        strength=best["strength"],
    )
    print(
        "Freeze",
        axis,
        cfg["site"],
        best,
        "AUROC",
        metrics[site]["auroc"],
        "cos",
        metrics[site]["reproducibility"],
        flush=True,
    )
    np.savez(root / f"{axis}_candidate.npz", **data)
    return cfg


def evaluate(eng, root, axis, cfg, unrelated_rows, labels):
    site = SITES.index(cfg["site"])
    from dataclasses import asdict

    pairs = [
        p
        for p in build("test", attempt=int(root.name.split("_")[-1]))
        if p.axis == axis
    ]
    path = root / f"{axis}_heldout.npz"
    rows = inputs(eng, pairs)
    if not path.exists():
        save_json(root / f"{axis}_heldout.json", [asdict(p) for p in pairs])
        batches = [
            run_batches(eng, rows[j : j + 64], capture=True)
            for j in range(0, len(rows), 64)
        ]
        margins, x = [np.concatenate(parts) for parts in zip(*batches)]
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, margins=margins, states=x)
        tmp.replace(path)
    with np.load(path) as cache:
        x = cache["states"].reshape(len(pairs), 2, 2, 40, 2048)
        margins = cache["margins"]
    with np.load(root / f"{axis}_candidate.npz") as f:
        data = dict(f)
    stats = discrimination(data, x[:, :, site])
    # The capture used contiguous 64-prompt chunks. Replay that exact batching.
    parts = []
    for start in range(0, len(rows), 64):
        path = root / f"{axis}_test_{start}.json"
        if not path.exists():
            save_json(path, {"clean": margins.ravel()[start : start + 64].tolist()})
        parts.append(
            measure(
                eng, path, rows[start : start + 64], site, data, cfg["strength"], ARMS
            )
        )
    arms = {k: np.concatenate([p[k] for p in parts]) for k in ARMS}
    other = measure(
        eng,
        root / f"{axis}_unrelated.json",
        unrelated_rows,
        site,
        data,
        cfg["strength"],
        ("clean", "plus", "minus", "remove"),
    )
    result = score(pairs, stats, arms, other, labels)
    result["by_domain"] = diagnostic_by_domain(pairs, data, x[:, :, site], arms)
    result["by_polarity"] = {}
    for pole in (-1, 1):
        idx = [i for i, p in enumerate(pairs) if p.polarity == pole]
        result["by_polarity"][str(pole)] = effect(
            [pairs[i] for i in idx],
            arms["plus"].reshape(-1, 2)[idx],
            arms["minus"].reshape(-1, 2)[idx],
        )[0]

    return result


def publish(root, results):
    """Publish only a complete, finite, full-rank, passing bundle."""
    if set(results) != set(KANT_AXES) or any(r["failed"] for r in results.values()):
        return False
    vectors = np.stack(
        [np.load(root / f"{axis}_candidate.npz")["v"] for axis in KANT_AXES], -1
    )
    if vectors.shape != (40, 2048, 4) or not np.isfinite(vectors).all():
        raise ValueError("Invalid candidate geometry")
    if (
        np.any(np.linalg.matrix_rank(vectors) != 4)
        or np.max(np.linalg.cond(vectors)) > 100
    ):
        raise ValueError("Ill-conditioned basis")
    np.save(root / "verified.npy", vectors, allow_pickle=False)
    return True


def reuse_identical_captures(root, split):
    """Only reuse entire unchanged resident batches. Never transfer test examples."""
    from dataclasses import asdict
    from kant_pairs import build

    if split not in {"train", "dev"}:
        raise ValueError("Test capture must be fresh")
    prior = OUT / split
    manifest_path = OUT / "attempt_0" / "manifest.json"
    if not (prior / "inputs.json").exists() or not manifest_path.exists():
        return
    old = json.loads(manifest_path.read_text())
    current = json.loads((root / "manifest.json").read_text())
    if any(old[k] != current[k] for k in ("tokenizer", "batch", "checkpoint")):
        return
    original = json.loads((prior / "inputs.json").read_text())["pairs"]
    retry = [asdict(p) for p in build(split, 1)]
    dest = root / split
    dest.mkdir(exist_ok=True)
    for i in range(0, len(retry), 32):
        file = f"batch_{2 * i:04}.npz"
        if (
            retry[i : i + 32] == original[i : i + 32]
            and not (dest / file).exists()
            and (prior / file).is_file()
        ):
            (dest / file).hardlink_to(prior / file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    method = ("mean", "normalized")[args.attempt]
    root = OUT / f"attempt_{args.attempt}"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "results.json").exists():
        results = json.loads((root / "results.json").read_text())
        if set(results) == set(KANT_AXES):
            print("Saved results, no rerun", root)
            for axis, report in results.items():
                print(axis, {k: report[k] for k in (*GATES, "failed") if k in report})
            if (
                all(not r["failed"] for r in results.values())
                and not (root / "verified.npy").exists()
            ):
                publish(root, results)
            return
    eng = open_teacher()
    check_identity(eng)
    manifest = dict(
        attempt=args.attempt,
        method=method,
        operation_span="completion_to_prompt_end"
        if args.attempt
        else "completion_only",
        batch=BATCH,
        gates=GATES,
        pilot_indices=list(PILOT),
        pilot_minimum="3/4 then 3/4 per polarity on 8 and >=75% per polarity on dev",
        diagnostics=["reproducibility", "layer_cosine", "layer_auroc"],
        rank="dev AUROC feasibility, harmonic mean over question polarities, directed rate, weaker polarity, AUROC, signed shift, smaller strength",
        tokenizer=digest(
            Path(__file__).resolve().parent.parent
            / "local_mac_lab/kit/tokenizer/tokenizer-compat/tokenizer.json"
        ),
        seed=SEED,
        checkpoint=digest(OUT / "checkpoint.json"),
        source={
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("kant_metrics.py"),
                Path(__file__).with_name("kant_pairs.py"),
                Path(__file__).with_name("kant_capture.py"),
            ]
        },
    )
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError(
            "Changed qualification code or settings. Start a fresh version."
        )
    save_json(path, manifest)
    for split in ("train", "dev"):
        if args.attempt:
            reuse_identical_captures(root, split)
        capture_split(eng, root if args.attempt else OUT, split, args.attempt)
    frozen = root / "frozen.json"
    if not frozen.exists():
        save_json(frozen, {a: develop(eng, root, a, method) for a in KANT_AXES})
    config = json.loads(frozen.read_text())
    other, labels = (
        get_probe_rows(eng)
        if any("failed" not in c for c in config.values())
        else (None, None)
    )
    results = {}
    for axis in KANT_AXES:
        if "failed" in config[axis]:
            results[axis] = dict(failed=config[axis]["failed"], heldout_evaluated=False)
            save_json(root / "results.json", results)
            continue
        results[axis] = evaluate(eng, root, axis, config[axis], other, labels)
        results[axis]["heldout_evaluated"] = True
        print(axis, {k: results[axis][k] for k in (*GATES, "failed")}, flush=True)
        save_json(root / "results.json", results)
    ok = publish(root, results)
    print("VERIFIED" if ok else "FAILED — no verified vectors or 4D export", flush=True)


if __name__ == "__main__":
    main()
