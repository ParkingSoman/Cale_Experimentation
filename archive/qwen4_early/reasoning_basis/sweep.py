"""Width-matched generation across ten open faculties, with one independent state per lane."""

import time
from collections import Counter
from pathlib import Path
import numpy as np
from lab import HERE, OUT, load, save, digest, source
from evaluate_basis import paired_cases, grade_case, check, score
from pack import bases


def deviation(clean, test):
    """Prompt-end divergence localizes candidate changes, not semantic failures."""
    from engine import mx

    def array(trace, key):
        return np.asarray(mx.stack([v[key] for v in trace]).astype(mx.float32))

    def ids(t):
        return np.sort(array(t, "ids")[:, :8], axis=-1)

    switches = np.flatnonzero((ids(clean) != ids(test)).any(-1))
    h = array(clean, "residual")
    norm = np.linalg.norm(h, axis=(1, 2)).clip(1e-9)
    delta = np.linalg.norm(h - array(test, "residual"), axis=(1, 2)) / norm
    return dict(
        relative_residual=delta.tolist(),
        router_changes=switches.tolist(),
        first_membership_change=int(switches[0]) if len(switches) else None,
    )


def sweep(root, width=1984, cap=12, methods=None, batch=10, count=10):
    from engine import Engine, Lane, mx

    root = Path(root)
    meta = load(root / "report.json")
    options = (
        ("steering", "verified", "reachable", "pca", "random")
        if "fit" in meta
        else ("shared", "union", "pca", "random")
    )
    methods = methods or [k for k in options if k + ".npy" in meta["files"]]
    if len(set(methods)) != len(methods) or len(methods) == 0 or "parent" in methods:
        raise ValueError("give one or more distinct methods")
    cases = list(paired_cases("pilot"))[:count]
    if len(cases) != count:
        raise ValueError("pilot has at most 160 development prompts")
    cfg = dict(
        width=width,
        methods=methods,
        cap=cap,
        batch=batch,
        basis=meta["key"],
        precision=meta["precision"],
        cases=digest(cases),
        code=source(
            *(
                HERE / f
                for f in ("sweep.py", "engine.py", "evaluate_basis.py", "pack.py")
            )
        ),
    )
    path = OUT / "sweeps" / (digest(cfg)[:16] + ".json")
    path.parent.mkdir(exist_ok=True, parents=True)
    done = load(path)["rows"] if path.exists() else []
    if len(done) == count:
        return path
    e = Engine(meta["precision"])
    check(e, meta)
    qs = [None] + [bases(root, name, width) for name in methods]
    names = ["parent"] + methods
    while len(done) < len(cases):
        block = cases[len(done) : len(done) + batch]
        lanes = [
            Lane(e.tokens(c["prompt"]), meta["parent"], q) for c in block for q in qs
        ]
        snap = path.with_suffix(f".{len(done)}.safetensors")
        p = path.with_suffix(f".{len(done)}.traces.json")
        diag = load(p) if snap.exists() else []
        start = time.monotonic()

        def record(step):
            if not step:
                for j in range(0, len(lanes), len(qs)):
                    diag.append(
                        {
                            k: deviation(lanes[j].trace, lanes[j + b].trace)
                            for b, k in enumerate(names)
                            if b
                        }
                    )
                save(p, diag)
                for t in lanes:
                    t.trace.clear()
            print(
                "sweep",
                len(done),
                step + 1,
                "eos",
                sum(t.done for t in lanes),
                flush=True,
            )

        replies = e.generate(lanes, cap, callback=record, record=True, restart=snap)
        elapsed = time.monotonic() - start
        for j, c in enumerate(block):
            answers = {}
            for b, name in enumerate(names):
                reply = replies[j * len(names) + b]
                answers[name] = dict(**reply, status=grade_case(c, reply))
            done.append(
                dict(
                    **c,
                    answers_by_model=answers,
                    diagnostics=diag[j],
                    batch_seconds=elapsed,
                )
            )
        summary = {}
        for m in methods:
            matched = [
                dict(
                    faculty=r["faculty"],
                    base=r["answers_by_model"]["parent"],
                    candidate=r["answers_by_model"][m],
                )
                for r in done
            ]
            by_faculty = score(matched)
            summary[m] = dict(
                by_faculty=by_faculty,
                totals=dict(sum(by_faculty.values(), start=Counter())),
            )
        save(
            path,
            dict(
                config=cfg,
                rows=done,
                summary=summary,
                peak_mlx=mx.get_peak_memory(),
                complete=len(done) == count,
            ),
        )
    return path
