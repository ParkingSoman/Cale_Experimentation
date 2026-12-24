"""Held-back development comparisons, independent of the first stage screen."""

from stage_bank import evaluate
from runtime import load
from trials import suite


def transfer(e, base, folder, data, static, winner):
    for label in (static, winner):
        plan = load(folder / label / "design.json")
        cases = [c for c in suite() if "-04-" in c["id"]]
        evaluate(e, base, folder / "transfer" / label, plan, cases)
    from atlas import experiment

    experiment(e, folder.parents[1])


def wider(e, base, folder, data):
    from stage_bank import design

    for n, extra, ranking in ((64, 0, "equal"), (48, 16, "equal"), (64, 0, "raw")):
        label = f"stage-{n}-{extra}" + ("-raw" if ranking == "raw" else "")
        cases = [c for c in suite() if "-04-" in c["id"]]
        evaluate(
            e,
            base,
            folder / "transfer" / label,
            design(data, n, extra, ranking=ranking),
            cases,
        )
