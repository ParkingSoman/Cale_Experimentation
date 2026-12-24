"""Materialize the leading exploratory checkpoint. This path cannot promote it."""

from fast_export import export, reload_compact
from fast_fetch import BASE
from runtime import load, save, run, sha
from trials import suite
from evidence import metrics, compare, read_rows, trace
from adjudicate import review
from transfer import fixture_swap

ROOT = BASE / "search/original"
FOLDER = ROOT / "rescue128"
OUT = FOLDER / "specimen"
WEIGHTS = OUT / "checkpoint"


def investigate():
    info = load(FOLDER / "summary.json")
    if info["mode"] != "compact" or info["projected_text"] != 19424638116:
        raise ValueError("Unexpected experiment")
    if not (WEIGHTS / "export.json").exists():
        print("experimental export", WEIGHTS, flush=True)
        receipt = export(WEIGHTS, info["cut"])
        print("exported", receipt["footprint"], flush=True)
        return
    print("cold reload", WEIGHTS, flush=True)
    receipt = load(WEIGHTS / "export.json")
    if receipt["cut"] != info["cut"]:
        raise ValueError("Stale export")
    e = reload_compact(WEIGHTS)
    save(
        OUT / "startup.json",
        dict(
            stats=e.stats(), identity=e.identity, receipt=sha(WEIGHTS / "export.json")
        ),
    )
    ref = read_rows(BASE / "reference/dev")
    archived = read_rows(FOLDER / "dev")
    archived.update(read_rows(ROOT / "frontier/timed/restored/dev"))
    cases = sorted(suite(), key=lambda c: c["id"] + "-on" not in archived)
    rows = {}
    for c in cases:
        rows.update(run(e, OUT / "dev", [c]))
        changes = [
            k for k in rows if k in archived and trace(rows[k]) != trace(archived[k])
        ]
        save(
            OUT / "progress.json",
            dict(
                checked=len(archived.keys() & rows.keys()),
                changes=changes,
                metrics=metrics(rows),
            ),
        )
    paired = compare(ref, rows)
    swap = fixture_swap(e, OUT / "counterfactual")
    issues = review(rows, OUT / "equations.json")
    save(
        OUT / "result.json",
        dict(
            state="experimental",
            footprint=receipt["footprint"],
            cold_changes=changes,
            pairs=paired,
            swap=swap,
            metrics=metrics(rows),
            contradictions=issues,
            stats=e.stats(),
        ),
    )


def stream():
    from demand import cold, counters

    engine = cold(8, WEIGHTS)
    existing = read_rows(OUT / "dev")
    rows = {}
    for c in suite():
        if "-05-" in c["id"]:
            rows.update(run(engine, OUT / "stream", [c]))
    changes = [k for k in rows if trace(rows[k]) != trace(existing[k])]
    save(
        OUT / "stream.json",
        dict(
            changes=changes,
            n=len(rows),
            metrics=metrics(rows),
            stats=engine.stats(),
            counters=counters(engine),
        ),
    )
