"""Frozen dialogue transfer probes and strict end-to-end replacement evidence."""

from copy import deepcopy
import re
import random
from unittest.mock import patch
import runtime
from runtime import run, save
from trials import suite


def confirmation(seed):
    cases = suite("confirm", seed)
    rng = random.Random(seed * 193)
    held = {c["turns"][0][0] for split in ("dev", "pilot") for c in suite(split)}
    for c in cases:
        j = int(c["id"].split("-")[2])
        if c["family"] == "ambiguity":
            seats = 31 + j
            taken = rng.randint(7, 29)
            c["turns"] = [
                (
                    f"Bus {seed}-{j} seats {seats} passengers. How many seats are vacant now? Reply only with a number or UNKNOWN if the evidence is insufficient.",
                    "UNKNOWN",
                ),
                (
                    f"Manifest verified. {taken} seated passengers, no standing riders. Return the vacant count only.",
                    str(seats - taken),
                ),
            ]
        if c["family"] == "recovery" and c["policy"] == "free":
            n = rng.randint(230, 970)
            extra = rng.randint(11, 109)
            c["turns"] = [
                (
                    f"Ledger {seed}-{j} opens at {n} credits. Apply a debit of {extra} twice. Return only the new balance.",
                    str(n - 2 * extra),
                ),
                (
                    f"Correction. The second debit was a duplicate. Reverse it, then charge a fee of {j + 2}. Reply with digits only.",
                    str(n - extra - j - 2),
                ),
            ]
        if c["family"] == "delegation" and c["policy"] == "free":
            n, m, h = rng.randint(217, 950), rng.randint(108, 901), rng.randint(11, 78)
            c["turns"] = [
                (
                    f"A sensor samples at {n} Hz for {m} seconds. Discard the first and last {h} samples. Return only the retained count.",
                    str(n * m - 2 * h),
                )
            ]
        if c["turns"][0][0] in held:
            raise ValueError("overlap " + c["id"])
        held.add(c["turns"][0][0])
    return cases


def fixture_swap(eng, folder):
    # Hold the request identical, changing only the private tool result.
    c = next(c for c in suite() if c["policy"] == "lookup")
    altered = deepcopy(c)
    altered["value"] = str(int(c["value"]) + 317)
    altered["turns"] = [(c["turns"][0][0], altered["value"])]
    altered["id"] += "-swapped"
    rows = run(eng, folder, [c, altered], (True,))
    return all(x["passed"] for x in rows.values())


def responsiveness(eng, folder, rows, leads):
    results = {}
    for key in leads:
        c = rows[key]["case"]
        label = c["id"] + "-on"
        actual = rows[label]
        calls = [
            e
            for t in actual["turns"]
            for e in t["calls"]
            if e["ok"] and e["tool"] == "calc"
        ]
        if len(calls) != 1 or len(c["turns"]) != 1:
            continue
        value = calls[0]["output"]
        if (
            not re.fullmatch(r"-?\d+", value)
            or value != actual["turns"][0]["reply"].strip()
        ):
            continue
        missing = deepcopy(c)
        missing["id"] += "-outage"
        with patch.object(
            runtime,
            "bounded",
            lambda expr: dict(ok=False, error="Calculator unavailable"),
        ):
            off = next(iter(run(eng, folder, [missing], (True,)).values()))
        results[key] = dict(
            correct_execution=True,
            failed_when_unavailable=not off["passed"],
            expression=calls[0]["arguments"],
        )
    save(folder / "effects.json", results)
    return results
