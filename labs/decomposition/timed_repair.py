"""Hold width at 128. Reintroduce the damaged rows only while their phase is active."""

from runtime import load, save, run
from evidence import metrics, compare, read_rows
from surgery import survivors, ranks
from stage_bank import evaluate
from packed import shrink
from trials import suite


def test(e, root, data, original):
    f = root / "frontier" / "timed"
    if (f / "decision.json").exists():
        return
    cut = load(root / "best128/summary.json")["cut"]
    rescue = load(root / "rescue128/summary.json")["cut"]
    baseline = survivors(cut)
    penalty = ranks(data, "balanced")
    changed = []
    for i, keep in enumerate(baseline):
        add = set(cut[i]) - set(rescue[i])
        give = sorted(keep, key=lambda j: penalty[i, j])[: len(add)]
        changed.append(sorted(set(keep) - set(give) | add))
        assert len(changed[-1]) == 128

    def design(mask):
        return dict(
            core=sum(len(set(a) & set(b)) for a, b in zip(changed, baseline)),
            union=sum(len(set(a) | set(b)) for a, b in zip(changed, baseline)),
            layers=[changed if str(i) in mask else baseline for i in range(6)],
        )

    for label, config in [("restored", rescue), ("ordinary", cut)]:
        folder = f / label
        if not (folder / "scores.json").exists():
            with shrink(e, config, "compact"):
                print("transfer", label, flush=True)
                rows = run(
                    e,
                    folder / "dev",
                    [c for c in suite() if "-05-" in c["id"] or "-04-" in c["id"]],
                )
            save(
                folder / "scores.json",
                dict(
                    metrics=metrics(rows),
                    paired=compare({k: original[k] for k in rows}, rows),
                ),
            )
    selected = [
        c
        for c in suite()
        if "-03-" in c["id"]
        and c["family"] in ("programming", "knowledge", "inference", "composition")
    ]
    results = {}
    for mask in ("012345", "01", "2345", "1", "2"):
        scores = evaluate(e, original, f / mask, design(mask), selected)
        results[mask] = scores
    winner = max(
        ("01", "2345", "1", "2"),
        key=lambda m: (
            sum(v["passed"] for v in results[m]["metrics"].values()),
            -results[m]["bytes"],
        ),
    )
    for mask in (winner, "012345"):
        evaluate(
            e,
            original,
            f / "fresh" / mask,
            design(mask),
            [c for c in suite() if "-05-" in c["id"]],
        )
    save(f / "decision.json", dict(best=winner, targeted=results))


def summary(root):
    for p in sorted((root / "frontier/timed").rglob("scores.json")):
        r = load(p)
        rows = read_rows(p.parent / "dev")
        print(
            p.relative_to(root),
            [v["passed"] for v in r["metrics"].values()],
            [k[8:] for k, v in rows.items() if not v["passed"]],
        )
