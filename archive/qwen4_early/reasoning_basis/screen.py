"""One paired run through the full parent, steering conditions and width controls."""

import argparse
from pathlib import Path
from lab import OUT, HERE, load, sha, digest, save, source
from steer import ARMS, challenges, Pulse, response
from evaluate_basis import grade
from pack import bases
import numpy as np
import time


def screen(root, atlas, width, cap, epsilon):
    from engine import Engine, Lane, mx

    meta = load(root / "fit.json")
    book = load(atlas / "report.json")
    if (
        sha(root / "fit.npz") != meta["file"]
        or book["baseline"] != meta["baseline"]
        or book["fit"] != meta["key"]
    ):
        raise ValueError("unmatched fits")
    e = Engine(meta["precision"])
    if e.identity != meta["identity"]:
        raise ValueError("wrong weights")
    vectors = np.load(root / "fit.npz")["vectors"]
    config = dict(
        fit=meta["key"],
        precision=e.precision,
        atlas=book["key"],
        epsilon=epsilon,
        cap=cap,
        width=width,
        code=source(
            *(
                HERE / name
                for name in (
                    "screen.py",
                    "engine.py",
                    "steer.py",
                    "pack.py",
                    "evaluate_basis.py",
                )
            )
        ),
    )
    path = OUT / "screens" / (digest(config)[:16] + ".json")
    if path.exists() and load(path)["complete"]:
        return path
    methods = [
        name
        for name in ("steering", "verified", "reachable", "pca", "random")
        if name + ".npy" in book["files"]
    ]
    qs = {name: bases(atlas, name, width) for name in methods}
    tests = list(challenges("transfer", 1))
    lanes = []
    cache = []
    for j, c in enumerate(tests):
        skill = c["skill"]
        ids = e.tokens(c["prompt"])
        site = meta["sites"][skill]
        vec = vectors[j, *site]
        rand = np.random.default_rng(173 + j).normal(size=vec.shape).astype("f")
        rand /= np.linalg.norm(rand)
        holder = {}
        cache.append(holder)
        for arm in ARMS:
            edit = Pulse(
                arm,
                site,
                mx.array(rand if arm.startswith("random") else vec),
                epsilon,
                holder,
            )
            lanes.append(Lane(ids, meta["parent"], edit=edit))
        for name in methods:
            lanes.append(Lane(ids, meta["parent"], qs[name]))
    names = list(ARMS) + methods
    t0 = time.monotonic()
    restart = path.with_suffix(".safetensors")
    diagnostic = (
        {r["case"]["skill"]: r["diagnostic"] for r in load(path)["rows"]}
        if restart.exists()
        else {}
    )

    def record(step):
        output = []
        for j, c in enumerate(tests):
            skill = c["skill"]
            group = lanes[j * len(names) : (j + 1) * len(names)]
            if not step:

                def trace(lane):
                    return {
                        k: np.asarray(
                            mx.stack([r[k] for r in lane.trace]).astype(mx.float32)
                        )
                        for k in ("residual", "ids", "attention", "routed")
                    }

                delta, info = response(
                    trace(group[1]),
                    trace(group[2]),
                    float(cache[j]["scale"]),
                    meta["sites"][skill][0],
                )
                rand_delta, info["random"] = response(
                    trace(group[5]),
                    trace(group[6]),
                    float(cache[j]["scale"]),
                    meta["sites"][skill][0],
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                trace_file = path.with_suffix(f".{skill}.npz")
                np.savez(trace_file, signed=delta, random=rand_delta)
                info["finite_response_file"] = trace_file.name
                info["finite_response_sha"] = sha(trace_file)
                diagnostic[skill] = info
                for lane in group:
                    lane.trace.clear()
            rows = {}
            for name, lane in zip(names, group, strict=True):
                r = e.reply(lane)
                rows[name] = dict(
                    **r,
                    status=grade(r, [c["gold"]])
                    if r["eos"] or step + 1 == cap
                    else "running",
                )
            output.append(dict(case=c, results=rows, diagnostic=diagnostic[skill]))
        complete = all(t.done for t in lanes) or step + 1 == cap
        totals = {
            name: sum(r["results"][name]["status"] == "pass" for r in output)
            for name in names
        }
        save(
            path,
            dict(
                config=config,
                rows=output,
                complete=complete,
                passed=totals,
                seconds=time.monotonic() - t0,
                peak_mlx=mx.get_peak_memory(),
            ),
        )
        print(
            "screen step", step + 1, "eos", sum(t.done for t in lanes), path, flush=True
        )

    e.generate(lanes, cap, callback=record, record=True, restart=restart)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("atlas", type=Path)
    p.add_argument("--width", type=int, default=1984)
    p.add_argument("--cap", type=int, default=12)
    p.add_argument("--epsilon", type=float, default=0.02)
    print(screen(**vars(p.parse_args())))
