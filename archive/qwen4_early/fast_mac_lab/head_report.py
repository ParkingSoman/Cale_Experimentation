"""Summarize only our saved head trials. Do not mix donor and fixed-vector results."""

import json
from head_capture import ROOT
from kant_capture import OUT, digest, save_json
from kant_pairs import KANT_AXES, build, unrelated
from kant_metrics import GATES
import numpy as np
from qualify_kant import PILOT, causal_metrics, promising


def read(path):
    return json.loads(path.read_text())


def summarize():
    report = dict(donor={}, search={}, qualification={})
    for axis in KANT_AXES:
        data = read(ROOT / "aligned_mediation" / f"{axis}.json")
        source = ROOT / "sparse" / f"{axis}_word_4.npz"
        groups = read(source.with_suffix(".groups.json"))
        assert digest(source) == data["candidate"] == groups["candidate"]
        report["donor"][axis] = dict(
            indices=data["indices"],
            eight_pair_projection=data["stats"],
            four_pair_groups=groups["metrics"],
            training_band_swaps=read(ROOT / "causal" / f"{axis}_word_4_bands.json")[
                "metrics"
            ],
        )
        routing = ROOT / "routing" / f"{axis}.json"
        if routing.exists():
            patch = read(routing)
            assert patch["margins"]["clean"] == groups["margins"]["clean"]
            report["donor"][axis]["pre_attention"] = patch["stats"]
    for group in ["sparse", "pooled", "causal", "scheduled", "input_paths", "roles"]:
        out = dict(
            count=0, stopped_at_four=0, stopped_at_eight=0, development=[], passed=[]
        )
        for path in sorted((ROOT / group).glob("*_pilot_*.json")):
            item = read(path)
            assert item["candidate"] == digest(
                path.with_name(path.name.split("_pilot_")[0] + ".npz")
            )
            n = len(item["pairs"])
            assert item["pairs"][:8] == list(PILOT[:n])
            if n == 32:
                assert sorted(item["pairs"]) == list(range(32))

            dev = [p for p in build("dev", 1) if p.axis == item["axis"]]
            metrics = causal_metrics([dev[i] for i in item["pairs"]], item["margins"])
            assert metrics == item["stages"][-1]
            assert item["passed"] == (
                n == 32 and promising(metrics) and item["auroc"] >= GATES["auroc"]
            )
            out["count"] += 1
            if n == 4:
                out["stopped_at_four"] += 1
            elif n == 8:
                out["stopped_at_eight"] += 1
            elif n == 32:
                out["development"].append(dict(file=path.name, **metrics))
                if item["passed"]:
                    out["passed"].append(path.name)
            else:
                raise AssertionError(n)
        report["search"][group] = out
    for path in sorted(ROOT.glob("validation_*/*/results.json")):
        result = read(path)
        frozen = read(path.with_name("frozen.json"))
        group = {1: "sparse", 2: "scheduled", 3: "roles", 4: "roles", 5: "roles"}[
            frozen["attempt"]
        ]
        pilot = ROOT / group / frozen["source"]
        assert digest(pilot) == frozen["pilot"]
        assert read(pilot)["candidate"] == frozen["candidate"]
        assert read(pilot)["passed"]
        other = read(path.with_name("unrelated.json"))
        labels = np.array([1 if yes else -1 for _, yes in unrelated()])
        acc = {k: float((labels * np.array(v) > 0).mean()) for k, v in other.items()}
        assert acc == result["unrelated_accuracy"]
        assert (
            acc["clean"] - min(acc[k] for k in ["plus", "minus", "remove"])
            == result["unrelated_loss"]
        )
        report["qualification"][str(path.relative_to(ROOT))] = dict(
            candidate=str(pilot.relative_to(ROOT)),
            development=read(pilot)["stages"][-1],
            **result,
        )
    report["total_head_settings"] = sum(v["count"] for v in report["search"].values())
    # Removal uses no steering amplitude. Infer a failed gate only for byte-identical
    # vectors, identical sites and the very same unrelated probes.
    accounted = {r["candidate"] for r in report["qualification"].values()}
    shared = {}
    for group, summary in report["search"].items():
        for proposal in summary["passed"]:
            candidate = ROOT / group / proposal
            key = str(candidate.relative_to(ROOT))
            if key in accounted:
                continue
            for check in report["qualification"].values():
                earlier = read(ROOT / check["candidate"])
                trial = read(candidate)
                if (
                    earlier["candidate"] != trial["candidate"]
                    or earlier["site"] != trial["site"]
                ):
                    continue
                acc = check["unrelated_accuracy"]
                loss = acc["clean"] - acc["remove"]
                if loss > GATES["unrelated_loss"]:
                    shared[key] = dict(
                        removal_source=check["candidate"],
                        loss=loss,
                        failed=["unrelated_loss"],
                    )
                    break
    report["shared_removal_failures"] = shared
    baseline = [read(p) for p in (OUT / "profile_1").glob("*_*.json")]
    report["residual"] = dict(
        settings=len(baseline), passed=sum(r["passed"] for r in baseline)
    )
    return report


if __name__ == "__main__":
    report = summarize()
    save_json(ROOT / "summary.json", report)
    print(report["residual"])
    for name, result in report["search"].items():
        print(
            name,
            result["count"],
            result["stopped_at_four"],
            result["stopped_at_eight"],
            result["passed"],
        )
