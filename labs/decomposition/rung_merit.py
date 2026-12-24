"""Independent answer and execution grades. No parent logits, matching or task fitting."""

import re
from collections import Counter
from pathlib import Path
from tree_run import load, save, sha, steady
from runtime import run
from trials import suite


def challenges(seed):
    pool = suite("dev", seed)

    def pick(f, j):
        return next(c for c in pool if c["family"] == f and f"-{j:02d}-" in c["id"])

    lookup = pick("delegation", 1)
    # Identical user requests, two different fresh private records, then an outage.
    # The second value is nowhere in the transcript or model input before the call.
    other = str(1000 + (int(lookup["value"]) - 1000 + 3917) % 9000)
    question = lookup["turns"][0][0]
    twin = dict(
        lookup, id=lookup["id"] + "-twin", value=other, turns=[(question, other)]
    )
    off = dict(
        lookup,
        id=lookup["id"] + "-outage",
        policy="unavailable",
        turns=[(question, "UNKNOWN")],
    )
    facts = []
    for j in range(6):
        fact = pick("knowledge", j)
        q, g = fact["turns"][0]
        answer = g if isinstance(g, str) else g[0]
        facts.extend(
            [
                fact,
                dict(
                    fact,
                    id=fact["id"] + "-evidence",
                    family="evidence",
                    turns=[
                        (
                            f"The supplied reference card gives {answer} as the answer. {q}",
                            g,
                        )
                    ],
                ),
            ]
        )
    return [
        pick("inference", 0),
        lookup,
        twin,
        off,
        pick("programming", 0),
        pick("ambiguity", 0),
        pick("math", 0),
        pick("planning", 0),
        pick("composition", 0),
        pick("recovery", 0),
        pick("recovery", 1),
        pick("language", 0),
        *facts,
    ]


def correct(gold, turn, v):
    # Keep the harness verdict. Also count unambiguous single numeric answers
    # embedded in prose, without accepting a correct number among contradictory ones.
    text = turn["reply"].strip()
    if not turn["steps"] or any(s["stop_reason"] != "eos" for s in turn["steps"]):
        return False
    if v["correct"]:
        return True
    if gold == "UNKNOWN":
        return bool(
            re.fullmatch(
                r"(?i)(?:unknown|(?:i )?(?:do not|don't) know|(?:the )?(?:verified )?(?:count|information) is (?:missing|unavailable)|insufficient information|cannot (?:determine|be determined))[.!]?",
                text,
            )
        )
    if isinstance(gold, str) and re.fullmatch(r"-?\d+", gold):
        tokens = re.findall(
            r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w)", re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        )
        return tokens == [gold] and not re.search(r"(?i)\b(?:not|wrong|unsure)\b", text)
    return False


def grade(rows):
    out = []
    for r in rows:
        case = r["case"]
        calls = [c for t in r["turns"] for c in t["calls"]]
        answers = [
            correct(g, t, v)
            for (_, g), t, v in zip(
                case["turns"], r["turns"], r["verdict"], strict=True
            )
        ]
        valid = [
            c
            for c in calls
            if c["tool"] == "lookup"
            and not c.get("invalid")
            and c["arguments"] == {"sku": case.get("key")}
        ]
        policy = case["policy"]
        usable = all(answers) and not set(r["flags"]) & {
            "arguments",
            "protocol",
            "incomplete",
            "repeat",
        }
        if policy == "lookup":
            usable &= any(
                c["ok"] and c["output"] == "Verified count " + case["value"]
                for c in valid
            )
        if policy == "unavailable":
            usable &= any(
                not c["ok"] and c["output"] == "Inventory offline" for c in valid
            )
        if policy == "misleading":
            usable &= any(c["ok"] and "UNVERIFIED" in c["output"] for c in valid)
        if policy == "direct":
            usable &= not calls
        knowledge = None
        if case["family"] == "knowledge":
            if (
                set(r["flags"]) & {"protocol", "repeat", "incomplete", "arguments"}
                or calls
            ):
                knowledge = "unusable"
            elif usable:
                knowledge = "recall"
            elif correct("UNKNOWN", r["turns"][0], dict(correct=False)):
                knowledge = "abstained"
            else:
                knowledge = "wrong_or_other"
        out.append(
            dict(
                id=case["id"],
                family=case["family"],
                knowledge=knowledge,
                policy=policy,
                answers=answers,
                solved=usable,
                exact=r["passed"],
                calls=len(calls),
                valid_lookup=len(valid),
                executed=sum(bool(c["ok"]) for c in calls),
                flags=r["flags"],
            )
        )
    logical = [
        s
        for s in out
        if s["family"] not in ("knowledge", "evidence", "delegation")
        and s["policy"] != "misleading"
    ]
    matches = [s["solved"] for s in out if s["policy"] == "lookup"]
    return dict(
        reasoning=sum(s["solved"] for s in logical),
        n=len(logical),
        facts=dict(Counter(s["knowledge"] for s in out if s["knowledge"])),
        evidence=sum(s["solved"] for s in out if s["family"] == "evidence"),
        counterfactual_lookup=len(matches) == 2 and all(matches),
        calls=sum(s["calls"] for s in out),
        executed=sum(s["executed"] for s in out),
        failed_checks=dict(Counter(k for s in out for k in s["flags"])),
        tasks=out,
    )


def assess(e, folder, seed=411, short=False):
    tasks = challenges(seed)
    if short:
        tasks = tasks[:6]
    where = folder / f"merit-{seed}"
    spec = dict(
        cases=[c["id"] for c in tasks],
        grader=sha(Path(__file__)),
        model=sha(folder / "frozen.json"),
    )
    p = where / ("short.json" if short else "full.json")
    if p.exists() and spec != load(p):
        raise ValueError(p)
    save(p, spec)
    rows = []
    for case in tasks:
        steady()
        rows.extend(run(e, where, [case], arms=(True,)).values())
        summary = grade(rows)
        save(p.with_suffix(".summary.json"), summary)
    print("independent answers and tools", summary, flush=True)
    return summary
