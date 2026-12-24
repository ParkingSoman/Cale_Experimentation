"""Restrict signed training schedules to the two role-bearing words and weight depth by swaps."""

import json
import numpy as np
from causal_heads import profile
from head_capture import ROOT
from head_schedule import schedule_rows
from head_search import screen
from kant_capture import HERE, OUT, check_identity, digest, open_teacher, save_json
from kant_metrics import rank_candidate, GATES
from kant_pairs import build, KANT_AXES
from validate_heads import validate, roles


def main():
    eng = open_teacher()
    check_identity(eng)
    root = ROOT / "roles"
    root.mkdir(exist_ok=True)
    config = dict(
        checkpoint=digest(OUT / "checkpoint.json"),
        gates=GATES,
        sources={
            p: digest(HERE / p)
            for p in (
                "head_roles.py",
                "validate_heads.py",
                "head_schedule.py",
                "head_search.py",
                "causal_heads.py",
            )
        },
    )
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Changed setup")
    save_json(path, config)
    winners = []
    for axis in KANT_AXES[::-1]:
        name = f"{axis}_word_4"
        src = ROOT / "scheduled" / f"{name}.npz"
        bands = ROOT / "causal" / f"{name}_bands.json"
        gain = profile(json.loads(bands.read_text())["metrics"])
        stats = json.loads(src.with_suffix(".json").read_text())
        dev = [p for p in build("dev", 1) if p.axis == axis]
        rows, slots = schedule_rows(eng, dev)
        eligible = []
        for mode in ("focused", "flat"):
            cand = root / f"{axis}_{mode}.npz"
            data = dict(np.load(src))
            data["scale"] = data["scale"][:, roles(axis)]
            if mode == "focused":
                data["scale"] *= gain[:, None]
            if not (np.linalg.norm(data["scale"], axis=1) > 0).all():
                raise ValueError("Inactive layer")
            if not cand.exists():
                np.savez(cand, **data)
            for s in [1.5, 2.5] if mode == "focused" else [1.25]:
                f = cand.with_name(f"{cand.stem}_pilot_{s}.json")
                if not f.exists():
                    print(axis, mode, s, flush=True)
                    r = screen(
                        eng, dev, rows, slots[:, roles(axis)], data, s, stats["auroc"]
                    )
                    save_json(
                        f,
                        dict(
                            candidate=digest(cand),
                            source=digest(src),
                            bands=digest(bands),
                            axis=axis,
                            strength=s,
                            site="roles",
                            auroc=stats["auroc"],
                            **r,
                        ),
                    )
                report = json.loads(f.read_text())
                if report["passed"]:
                    eligible.append(
                        (
                            rank_candidate(
                                dict(
                                    **report["stages"][-1],
                                    strength=s,
                                    auroc=stats["auroc"],
                                )
                            ),
                            f,
                        )
                    )
        if eligible:
            winners.append(max(eligible)[1])
    for file in winners:
        result = validate(eng, file, 3)
        print(
            file.name,
            {k: result[k] for k in [*GATES, "failed"] if k in result},
            flush=True,
        )


if __name__ == "__main__":
    main()
