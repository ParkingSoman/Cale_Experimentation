"""Complete qualification for the remaining frozen role candidates, lowest dose first."""

import json
from head_capture import ROOT
from kant_capture import open_teacher, check_identity
from kant_metrics import GATES
from validate_heads import validate


def main():
    ps = sorted((ROOT / "roles").glob("consistent_contradict_*_pilot_*.json"))
    trials = [(json.loads(p.read_text()), p) for p in ps]
    prior = ROOT / "validation_3" / "consistent_contradict"
    if json.loads((prior / "results.json").read_text())["failed"] != ["unrelated_loss"]:
        raise RuntimeError("Expected previously failed unrelated gate")
    winner = json.loads((prior / "frozen.json").read_text())["source"]
    pending = sorted(
        (m["strength"], p) for m, p in trials if m["passed"] and p.name != winner
    )
    if [s for s, _ in pending] != [1.25, 1.5]:
        raise ValueError("Unexpected trial set")
    eng = open_teacher()
    check_identity(eng)
    for attempt, (s, source) in enumerate(pending, 4):
        print("Frozen", source.name, flush=True)
        r = validate(eng, source, attempt)
        print({k: r[k] for k in [*GATES, "failed"] if k in r}, flush=True)
        if not r["failed"]:
            break


if __name__ == "__main__":
    main()
