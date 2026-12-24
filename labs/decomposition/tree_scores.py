"""Index scored two-turn outputs and browser evidence without changing any grade."""

import json
from pathlib import Path
import collections
import hashlib

OUT = Path(__file__).resolve().parent / "out/neuron_tree"


def load(p):
    return json.loads(p.read_text())


def verify_frozen():
    if not (OUT / "freeze.json").exists():
        return
    receipt = load(OUT / "freeze.json")
    for root, key in [(OUT, "evidence"), (Path(__file__).resolve().parent, "runner")]:
        for name, expected in receipt[key].items():
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, (
                name
            )
    selected = OUT / receipt["selected"]
    if (selected / "reloaded.json").exists():
        desc = load(selected / "banks.json")
        assert desc["model"] == load(selected / "seed73/settings.json")["model"]
        assert desc["model"] == load(selected / "reloaded.json")["model"]
        assert desc["bank_hashes"] == load(selected / "packed.json")
        with (selected / "banks.safetensors").open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == desc["sha256"]
    print("Freeze verified", receipt["selected"])


def verify_answers():
    root = OUT / "gold"
    if not (root / "summary.json").exists():
        return
    settings = load(root / "settings.json")
    for key, name in [("program", "tree_ground.py"), ("scorer", "tree_choice.py")]:
        assert (
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            == settings[key]
        )
    assert (
        hashlib.sha256((OUT / "global/masks.npz").read_bytes()).hexdigest()
        == settings["global_masks"]
    )
    orders = {}
    for arm, score in load(root / "summary.json")["arms"].items():
        values = collections.defaultdict(dict)
        for row, q in zip(
            load(root / f"answers-{arm}.json"), settings["cases"], strict=True
        ):
            assert all(row[k] == v for k, v in q.items())
            dest = values[row["kind"], row["pair"]]
            option = "B" if row["swap"] else "A"
            assert option not in dest
            dest[option] = row["margin"]
        orders[arm] = {}
        for kind, result in score.items():
            rows = {item: v for (task, item), v in values.items() if task == kind}
            assert len(rows) == result["n"] == 40
            assert sum(v["A"] + v["B"] > 0 for v in rows.values()) == result["correct"]
            assert (
                sum(min(v.values()) > 0 for v in rows.values())
                == result["both_orders_correct"]
            )
            orders[arm][kind] = {
                k: sum(v[k] > 0 for v in rows.values()) for k in ("A", "B")
            }
            orders[arm][kind]["margins"] = rows
    (root / "orders.json").write_text(json.dumps(orders, indent=1))


def collect(f):
    r = load(f)
    label = f.parents[2].name
    ws = Path(r["artifact"])
    totals = []
    for j, t in enumerate(r["turns"]):
        v = t["verdict"]
        browser = ws / ("review-original" if not j else "review-work") / "result.json"
        report = load(browser) if browser.exists() else {}
        science = ws / ("physics-original.json" if not j else "physics-work.json")
        if science.with_suffix(".extended.json").exists():
            science = science.with_suffix(".extended.json")
        physics = {}
        if science.exists():
            test = load(science)
            assert (
                hashlib.sha256((OUT / test["file"]).read_bytes()).hexdigest()
                == test["sha"]
            )
            physics = dict(acceleration=test["exact"], n=len(test["cases"]))
            if "extended" in test:
                for key in ("energy", "trajectory"):
                    physics[key] = test["extended"][key]
        steps = t["steps"]
        totals.append(
            dict(
                passed=v["passed"],
                checks=v.get("subchecks_passed"),
                total=v.get("subchecks_total"),
                error=t.get("error"),
                step_limit="Reached the configured step limit"
                in (t.get("reply") or ""),
                failure=v.get("failure_kind"),
                supplement=v.get("supplement"),
                n_calls=len(t["calls"]),
                successes=sum(bool(x["ok"]) for x in t["calls"]),
                stop=dict(collections.Counter(s["stop_reason"] for s in steps)),
                generated=sum(len(s["gen_ids"]) for s in steps),
                prefill=sum(s["prefill_s"] for s in steps),
                decode=sum(s["decode_s"] for s in steps),
                browser=report.get("screen"),
                physics=physics,
                issues=[k for k, b in report.get("checks", {}).items() if not b],
            )
        )
    return dict(
        model=label,
        seed=r["seed"],
        task=f.parent.name,
        passed=r["passed"],
        turns=totals,
        path=str(f.relative_to(OUT)),
    )


def main():
    verify_frozen()
    verify_answers()
    rows = [collect(f) for f in sorted(OUT.glob("*/seed*/G*/result.json"))]
    (OUT / "scores.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(
            r["model"],
            r["seed"],
            r["task"][:2],
            ("pass" if r["passed"] else "fail"),
            " ".join(
                f"{t['checks']}/{t['total']} {t['generated']}tok {t['successes']}/{t['n_calls']}tools "
                + str(t["error"] or t["issues"] or t["browser"] or "")
                + (str(t["physics"]) if t["physics"] else "")
                for t in r["turns"]
            ),
        )


if __name__ == "__main__":
    main()
