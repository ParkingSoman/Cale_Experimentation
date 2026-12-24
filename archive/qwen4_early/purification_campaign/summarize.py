"""Per-layer ledger and comparisons. Only completed data are scored."""

import csv
import json
import math
from statistics import median, mean
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def write(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ledger():
    lens = list(csv.DictReader((OUT / "lens.csv").open()))
    read = list(csv.DictReader((OUT / "readers.csv").open()))
    config = json.loads((HERE.parent / "local_mac_lab/kit/config.json").read_text())[
        "text_config"
    ]
    rows = []
    for i in range(40):
        row = dict(layer=i, attention=config["layer_types"][i])
        for mode in ("high", "low", "random", "wrong"):
            matches = [
                r for r in lens if int(r["layer"]) == i and r["mode"].startswith(mode)
            ]
            for key in ("energy", "lens_change", "relative_gain"):
                row[f"{mode}_{key}"] = round(median(float(r[key]) for r in matches), 7)
        for mode in ("same", "other", "mixed"):
            matches = [r for r in read if int(r["layer"]) == i and r["mode"] == mode]
            row[f"{mode}_transfer"] = round(
                median(float(r["reader_retained"]) for r in matches), 7
            )
        rows.append(row)
    write("layers.csv", rows)
    for band in [rows[:10], rows[10:15], rows[15:20], rows[20:26], rows[26:]]:
        print(
            band[0]["layer"],
            band[-1]["layer"],
            [
                sum(r["high_relative_gain"] > r[f"{k}_relative_gain"] for r in band)
                for k in ("low", "random", "wrong")
            ],
        )


def report(path):
    x = json.loads(path.read_text())
    raw = x["rows"]
    if path.name.startswith("stream_"):
        if x["options"]["end"] != 40 or len(x["shards"]) != 21:
            raise ValueError("Incomplete model")
        for name, items in raw.items():
            for key, case in items.items():
                if case["prompt"] != raw["base"][key]["prompt"]:
                    raise ValueError("Prompt mismatch")
                expected = x["arms"][name].get("layers", [])
                changed = case["changed_l2"]
                if x["options"]["experiment"] in ("bands", "coupled", "trace"):
                    # L10 is the first change. Replaying its clean signal must
                    # equal recomputing L10 normally on the untouched prefix.
                    if name == "replay_10":
                        assert (
                            changed[0] == 0
                            and case["kl"] == raw["restore_10"][key]["kl"]
                        )
                        expected, changed = expected[1:], changed[1:]
                    if len(changed) != len(expected) or not all(v > 0 for v in changed):
                        raise ValueError("Missing intervention")
                    first = min(expected, default=40)
                    if any(case["relative_pre_layer"][: first + 1]):
                        raise ValueError("Upstream drift before intervention")
    if x.get("options", {}).get("experiment") == "cross":
        arms = x["arms"]
        values = []
        for name, items in raw.items():
            w = arms[name].get("width", 512)
            values.append(
                dict(
                    corpus=str(arms[name].get("corpus")),
                    channels=w,
                    routed_band_params=w * 3 * 256 * 2048 * 10,
                    mean_kl_to_own_parent=mean(
                        c["kl_to_own_parent"] for c in items.values()
                    ),
                    mean_kl_to_reference=mean(c["kl"] for c in items.values()),
                    top1_matches=sum(
                        c["same_argmax_as_own_parent"] for c in items.values()
                    ),
                    n=len(items),
                )
            )
        write("cross_budget.csv", values)
    rows = []
    for k, items in raw.items():
        if "answers" in items:
            items = {
                key: v for key, v in items.items() if key not in ("answers", "seconds")
            }
        ids = list(items)
        effects = [items[i]["kl"] for i in ids]
        assert all(math.isfinite(a) for a in effects)
        out = dict(
            arm=k, prompts=len(ids), mean_kl=mean(effects), median_kl=median(effects)
        )
        for layer in (10, 15, 20, 25, 30, 35, 39):
            out[f"pre_{layer}"] = mean(
                items[i]["relative_pre_layer"][layer] for i in ids
            )
        if "joint" in raw:
            out["closer_than_joint"] = sum(
                items[i]["kl"] < raw["joint"][i]["kl"] for i in ids
            )
        if "answers" in raw[k]:
            out["completed"] = sum(r["eos"] for r in raw[k]["answers"])
        else:
            out["completed"] = sum(r.get("status") == "eos" for r in items.values())
        rows.append(out)
    write(path.stem + ".csv", rows)
    print(
        path.stem,
        sorted(
            [
                (r["arm"], round(r["mean_kl"], 5))
                for r in rows
                if r["arm"].startswith(("restore", "replay"))
            ],
            key=lambda z: z[1],
        )[:5],
    )


if __name__ == "__main__":
    ledger()
    for name in [
        "m5",
        "stream_original_trace",
        "stream_bands",
        "stream_rules",
        "stream_shrink",
        "stream_coupled",
        "stream_cross",
    ]:
        path = OUT / f"{name}.json"
        if path.exists():
            report(path)
