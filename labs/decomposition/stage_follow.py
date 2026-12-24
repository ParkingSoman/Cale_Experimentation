"""Test fewer stage changes and timing controls before broadening dynamic trials."""

from stage_bank import evaluate, design
from runtime import load, save
from evidence import read_rows


def investigate(e, base, folder, data, cases):
    def trial(n, extra, policy="stage", ranking="equal", subset=cases):
        label = f"{policy}-{n}-{extra}" + ("-raw" if ranking == "raw" else "")
        return evaluate(
            e, base, folder / label, design(data, n, extra, policy, ranking), subset
        )

    for n, extra in [(48, 0), (32, 16), (64, 0), (48, 16)]:
        trial(n, extra)
    # Equal weighting protects selection, but there are only 10 calibration decisions.
    # Reweight by actual observed reroute error as a strong static comparator.
    for n, extra in [(48, 0), (32, 16)]:
        trial(n, extra, ranking="raw")
    # Permute phase labels with identical architecture and pool.
    trial(32, 16, "rotated")
    root = folder / "rescue"
    # Freeze original fixed failures before attempting any intervention on them.
    path = root / "eligible.json"
    if not path.exists():
        fixed = read_rows(folder / "stage-48-0/dev")
        varied = read_rows(folder / "stage-32-16/dev")
        keys = [k for k, r in fixed.items() if base[k]["passed"] and not r["passed"]]
        save(
            path,
            dict(failures=keys, dynamic_gains=[k for k in keys if varied[k]["passed"]]),
        )
    observed = load(path)
    targets = observed["dynamic_gains"] + observed["failures"]
    ids = list(dict.fromkeys(k.rsplit("-", 1)[0] for k in targets))[:4]
    subset = sorted(
        [c for c in cases if c["id"] in ids], key=lambda c: ids.index(c["id"])
    )
    if subset:
        for spec in ("pulse0", "pulse1", "pulse01", "pulse2345"):
            trial(32, 16, spec, subset=subset)
    from stage_adapt import adapt

    adapt(e, base, folder, data, cases)
