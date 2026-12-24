"""Immutable selection boundary. Build fresh loaded tensors and compare every edited bank."""

import sys
import time
from pathlib import Path
from tree_run import OUT, save, sha, load, engine, evaluate, worker, END
from tree_trial import build
from tree_lineage import trial

CHOICE = OUT / "freeze.json"


def evidence(label):
    root = OUT / label
    f = root / "seed73/G1_Creative_Animation/result.json"
    r = load(f)
    assert r["passed"]
    for turn in r["turns"]:
        assert (
            turn.get("reply")
            and "Reached the configured step limit" not in turn["reply"]
        )
        assert all(s["stop_reason"] == "eos" and not s["errors"] for s in turn["steps"])
    files = [
        root / k
        for k in ("recipe.json", "built.json", "packed.json", "seed73/settings.json")
    ]
    files.append(f)
    for part in ("original", "work"):
        check = Path(r["artifact"]) / ("review-" + part) / "result.json"
        assert load(check)["screen"], check
        physics = Path(r["artifact"]) / ("physics-" + part + ".json")
        assert load(physics)["exact"] == 8
        assert load(physics)["sha"] == sha(Path(r["artifact"]) / part / "index.html")
        files.append(physics)
        files.extend((check, Path(r["artifact"]) / part / "index.html"))
    if (root / "lineage.json").exists():
        files.append(root / "lineage.json")
    return {str(q.relative_to(OUT)): sha(q) for q in files}


def freeze(label):
    if CHOICE.exists():
        raise ValueError("Already frozen")
    for path in OUT.glob("*/seed*/G*/result.json"):
        assert path.parent.parent.name == "seed73" and path.parent.name.startswith(
            "G1_"
        )
    item = dict(
        selected=label,
        time=time.time(),
        evidence=evidence(label),
        runner={
            f: sha(Path(f))
            for f in (
                "tree_run.py",
                "gauntlet.py",
                "tree_confirm.py",
                "tree_browser.py",
            )
        },
    )
    save(CHOICE, item)
    print(item["selected"], item["time"])


def fresh(label):
    item = load(CHOICE)
    assert label in ("parent", item["selected"])
    for f, d in item["runner"].items():
        assert sha(Path(f)) == d
    if label == "parent":
        return engine(label)
    root = OUT / label
    for f, d in item["evidence"].items():
        assert sha(OUT / f) == d
    spec = load(root / "recipe.json")
    kwargs = dict(
        name=label,
        width=spec["width"],
        kind=spec["method"],
        bits=spec["down_bits"],
        which=spec["layers"],
        one=spec["one"],
        match=spec["match"],
    )
    # Preserve the first build, including original stats and timing, across fresh invocations.
    initial = (root / "built.json").read_bytes()
    try:
        if (root / "lineage.json").exists():
            assert load(root / "lineage.json")["source"] == sha(Path("tree_lineage.py"))
            kwargs["label"] = kwargs.pop("name")
            e = trial(**kwargs, macro=load(root / "lineage.json")["macro"])
        else:
            e = build(**kwargs)
        assert e.identity == load(root / "seed73/settings.json")["model"]
        save(root / f"cold-{time.time_ns()}.json", load(root / "built.json"))
    finally:
        (root / "built.json").write_bytes(initial)
    return e


if __name__ == "__main__":
    name, *items = sys.argv[1:]
    if name == "freeze":
        freeze(items[0])
    else:
        with worker():
            label = "parent" if name == "parent" else load(CHOICE)["selected"]
            e = fresh(label)
            for entry in items:
                if time.time() > END - 30:
                    break
                seed, tasks = entry.split("/")
                evaluate(
                    e, label, seed=int(seed), tasks=tuple(map(int, tasks)), until=END
                )
