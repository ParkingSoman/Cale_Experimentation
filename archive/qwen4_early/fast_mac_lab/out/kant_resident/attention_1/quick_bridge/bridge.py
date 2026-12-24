"""Development-only single-word versus span tests. Run in fast_mac_lab with PYTHONPATH=."""

import json
from pathlib import Path
import subprocess
import numpy as np
from head_capture import ROOT, locate
from head_fit import load, select
from head_probe import forward, regions
from kant_capture import open_teacher, check_identity, save_json, digest
from kant_pairs import KANT_AXES, build
from qualify_kant import PILOT, causal_metrics, promising

OUT = Path(__file__).resolve().parent
HEADS = json.loads((ROOT / "manifest.json").read_text())["heads"]


def feature(axis):
    path = ROOT / "sparse" / f"{axis}_word_4.npz"
    mask = np.load(path)["mask"]
    train = load(axis, "train", "word")
    v, active = select(train[:, 0] - train[:, 1], HEADS, 4)
    assert np.array_equal(active, mask)
    s = np.einsum("bsld,ld->bsl", train, v)
    gap = (s[:, 0] - s[:, 1]).mean(0)
    center = s.mean((0, 1))
    dev = load(axis, "dev", "word")
    delta = (dev[:, 0] - dev[:, 1]) * mask
    total = (delta**2).sum((0, 2))
    kept = (np.einsum("bld,ld->bl", delta, v) ** 2).sum(0)
    energy = kept / np.maximum(1e-12, total)
    print(axis, "energy", energy.mean(), flush=True)
    return dict(
        axis=axis,
        v=v,
        mask=mask,
        gap=gap,
        center=center,
        energy=energy.tolist(),
        sha=digest(path),
    )


def batch(eng, pairs):
    import mlx.core as mx

    rows, sites = locate(eng, pairs)
    sizes = np.array([len(r[0]) for r in rows])
    order = np.argsort(sizes, kind="stable")
    T = max(sizes)
    word = T - sizes + np.array(sites)[:, 0]
    end = T - sizes + np.array(sites)[:, 2]
    word = word[order, None]
    end = end[order, None]
    t = np.arange(T)
    # Only information available in the individual prompt. For persistence
    # include the identifier immediately before the shared noun.
    start = word - int(pairs[0].axis == KANT_AXES[1])
    masks = dict(
        word=t == word,
        start=t == start,
        last=t == end - 1,
        near=(t >= start) & (t <= word + 1),
        span=(t >= start) & (t < end),
        both=(t == word) | (t == end - 1),
    )
    return rows, order, {k: mx.array(m[..., None]) for k, m in masks.items()}


def diagnose(eng, pairs, f):
    import mlx.core as mx

    out = {
        k: [] for k in ["clean", "word_swap", "word_rank1", "span_swap", "span_rank1"]
    }
    v = mx.array(f["v"])
    selected = mx.array(f["mask"])
    for offset in [0, 2]:
        ps = pairs[offset : offset + 2]
        rows, order, gates = batch(eng, ps)
        gates["span"] = mx.array(regions(rows)["evidence"][order, :, None])
        donor = mx.array(np.argsort(order)[order ^ 1].astype(np.int32))
        clean = {}

        def capture(i, z, n):
            clean[i] = z
            return z

        out["clean"].extend(forward(eng, rows, capture).tolist())
        for key in list(out)[1:]:
            region, op = key.split("_")

            def swap(i, z, n):
                if op == "swap":
                    return mx.where(gates[region] & selected[i], clean[i][donor], z)
                diff = clean[i][donor].astype(mx.float32) - z.astype(mx.float32)
                moved = z.astype(mx.float32) + (diff @ v[i])[..., None] * v[i]
                return mx.where(gates[region], moved.astype(z.dtype), z)

            out[key].extend(forward(eng, rows, swap).tolist())
        clean.clear()
    signs = np.array([p.polarity for p in pairs])[:, None] * [1, -1]
    summary = {}
    for key in list(out)[1:]:
        diff = (np.array(out["clean"]) - out[key]).reshape(-1, 2) * signs
        summary[key] = [int((diff > 0).all(1).sum()), float(diff.mean())]
    print(f["axis"], summary, flush=True)
    return dict(
        margins=out,
        summary=summary,
        energy=f["energy"],
        candidate=f["sha"],
        pairs=list(PILOT[:4]),
    )


def fixed(eng, pairs, f, region, mode, strength, vector=None):
    import mlx.core as mx

    v = mx.array(f["v"] if vector is None else vector)
    gap = mx.array(f["gap"])
    center = mx.array(f["center"])
    m = {"plus": [], "minus": []}
    for offset in range(0, len(pairs), 2):
        rows, order, gates = batch(eng, pairs[offset : offset + 2])
        gate = gates[region]
        for arm, sign in [("plus", 1), ("minus", -1)]:

            def steer(i, z, n):
                native = z.astype(mx.float32)
                amount = sign * strength * gap[i]
                if mode == "clamp":
                    amount = amount + center[i] - native @ v[i]
                    amount = amount[..., None]
                elif mode != "add":
                    raise ValueError(mode)
                return mx.where(gate, (native + amount * v[i]).astype(z.dtype), z)

            m[arm].extend(forward(eng, rows, steer).tolist())
    return m


def pilot(eng, dev, f, region, mode, strength):
    dest = OUT / f"{f['axis']}_{region}_{mode}_{strength}.json"
    if dest.exists():
        return
    m = {"plus": [], "minus": []}
    stages = []
    for offset in (0, 4):
        subset = [dev[j] for j in PILOT[offset : offset + 4]]
        new = fixed(eng, subset, f, region, mode, strength)
        for k in m:
            m[k].extend(new[k])
        row = causal_metrics([dev[j] for j in PILOT[: offset + 4]], m)
        stages.append(row)
        print(dest.stem, row["n"], row["hits"], round(row["shift"], 2), flush=True)
        if not promising(row):
            break
    save_json(
        dest,
        dict(
            stages=stages, margins=m, candidate=f["sha"], pairs=list(PILOT[: row["n"]])
        ),
    )


def busy():
    # This script runs from a private output folder. Look only for other lab runs.
    import os

    r = subprocess.run(
        ["pgrep", "-if", r"python.*(head|[Kk]ant|qwen4|[Ss]teer).*\.py"],
        capture_output=True,
        text=True,
    )
    if r.returncode not in (0, 1):
        raise RuntimeError("Cannot verify exclusive use")
    return any(int(pid) != os.getpid() for pid in r.stdout.split())


def resident():
    import re
    import time
    import threading
    import os

    for _ in range(200):
        stat = subprocess.check_output(["vm_stat"], text=True)
        if (
            int(re.search(r"Pages wired down:\s+(\d+)", stat)[1]) < 400000
            and not busy()
        ):
            break
        time.sleep(1.5)
    else:
        raise SystemExit("Model in use")

    def yield_to_primary():
        while True:
            time.sleep(0.5)
            if busy():
                print("Released this model for a new run", flush=True)
                os._exit(75)

    threading.Thread(target=yield_to_primary, daemon=True).start()
    eng = open_teacher()
    check_identity(eng)
    return eng


if __name__ == "__main__":
    eng = resident()
    axes = KANT_AXES[1:]
    dev = {a: [p for p in build("dev", 1) if p.axis == a] for a in axes}
    features = {a: feature(a) for a in axes}
    for a in axes:
        dest = OUT / f"{a}_diagnostic.json"
        if not dest.exists():
            save_json(dest, diagnose(eng, [dev[a][i] for i in PILOT[:4]], features[a]))
    for a, region, mode, strength in [
        (axes[0], "start", "add", 1.5),
        (axes[1], "word", "clamp", 1.25),
        (axes[2], "last", "add", 1.5),
    ]:
        pilot(eng, dev[a], features[a], region, mode, strength)
    for region, mode, strength in [
        ("word", "clamp", 0.75),
        ("span", "add", 0.8),
        ("near", "add", 1.5),
        ("both", "add", 1.5),
    ]:
        for a in axes:
            pilot(eng, dev[a], features[a], region, mode, strength)
