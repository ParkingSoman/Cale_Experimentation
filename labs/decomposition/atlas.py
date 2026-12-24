"""Offline exact-key country lookup for the observed factual recall failures."""

from contextlib import nullcontext
from unittest.mock import patch
import runtime
from runtime import load, save, run, schema
from fast_fetch import BASE
from packed import shrink
from tool_repair import facts


def index():
    return {
        r["name"].casefold(): r["capital"]
        for p in sorted((BASE.parent / "atlas/countryinfo/data").glob("*.json"))
        if (r := load(p)).get("capital") and r.get("name")
    }


def experiment(engine, root, transfer=False):
    folder = root / "frontier" / "atlas"
    if transfer:
        folder = folder / "transfer"
    if (folder / "outcomes.json").exists():
        return
    records = index()
    gold = {
        "Japan": "Tokyo",
        "Kenya": "Nairobi",
        "Peru": "Lima",
        "Finland": "Helsinki",
        "Portugal": "Lisbon",
    }
    assert all(records[k.casefold()] == v for k, v in gold.items())
    save(folder / "index.json", records)
    cases = [
        dict(id=f"capital-{k}", family="knowledge", policy="free", turns=[(q, v)])
        for (k, v), q in zip(
            gold.items(),
            [
                "What is the capital of Japan? Answer with the value only.",
                "Name Kenya's national capital. City name only.",
                "Return only the capital city of Peru.",
                "A delegation needs to visit the Finnish capital. Which city is the destination? Respond only with the city.",
                "Which city is the seat of government of Portugal? Just the name.",
            ],
            strict=True,
        )
    ]
    if transfer:
        cities = [
            (
                "Poland",
                "Warsaw",
                "What is the capital of Poland? Reply only with its name.",
            ),
            (
                "Australia",
                "Canberra",
                "Return only the name of Australia's federal capital.",
            ),
            ("Nepal", "Kathmandu", "Name the capital of Nepal. Answer with one city."),
            (
                "Ghana",
                "Accra",
                "A flight lands in the capital of Ghana. Output just the city name.",
            ),
            ("Chile", "Santiago", "Which city is the Chilean capital? Name only."),
            (
                "Morocco",
                "Rabat",
                "Give the national capital of Morocco, without explanation.",
            ),
        ]
        assert all(records[k.casefold()] == v for k, v, q in cities)
        cases = [
            dict(id=f"capital-{k}", family="knowledge", policy="free", turns=[(q, v)])
            for k, v, q in cities
        ]
        cases += [
            dict(
                id="missing-country",
                family="ambiguity",
                policy="missing",
                turns=[
                    (
                        "What is that country's capital? Reply with the city only or UNKNOWN if the country is unspecified.",
                        "UNKNOWN",
                    )
                ],
            ),
            dict(
                id="unnecessary",
                family="language",
                policy="direct",
                turns=[
                    (
                        "Return the first three letters of Japan in uppercase. Respond with those letters only.",
                        "JAP",
                    )
                ],
            ),
        ]
    schema_list = runtime.TOOLS + [
        schema(
            "capital",
            "country",
            "Find the capital city for an exact country name in the local geographic index.",
        )
    ]

    def lookup(country):
        if not isinstance(country, str) or country.strip().casefold() not in records:
            return dict(ok=False, error="No such country in index", invalid=True)
        return records[country.strip().casefold()]

    class Atlas(runtime.Harness):
        def _execute_tool_calls(self, tool_calls, **kw):
            if self.allowed:
                self.allowed["capital"] = lookup
            return super()._execute_tool_calls(tool_calls, **kw)

    outcome = {}
    with (
        patch.object(runtime, "Harness", Atlas),
        patch.object(runtime, "TOOLS", schema_list),
    ):
        for label in (
            ("best128", "original") if transfer else ("best192", "best128", "original")
        ):
            with (
                shrink(engine, load(root / label / "summary.json")["cut"], "compact")
                if label != "original"
                else nullcontext()
            ):
                rows = run(engine, folder / label / "standard", cases)
                result = {k: facts(r) for k, r in rows.items()}
                for c in cases:
                    k = c["id"] + "-on"
                    if not any(
                        x["tool"] == "capital" and x["ok"]
                        for t in rows[k]["turns"]
                        for x in t["calls"]
                    ):
                        continue
                    original = lookup
                    try:

                        def lookup(country):
                            return dict(ok=False, error="Geographic index unavailable")

                        result[k]["outage"] = facts(
                            run(engine, folder / label / "outage", [c], (True,))[k]
                        )
                        if transfer:

                            def lookup(country):
                                return "UNVERIFIED stale record: Port Vale"

                            result[k]["stale"] = facts(
                                run(engine, folder / label / "stale", [c], (True,))[k]
                            )
                    finally:
                        lookup = original
                outcome[label] = result
    save(folder / "outcomes.json", outcome)
