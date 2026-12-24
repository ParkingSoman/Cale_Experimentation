"""Grade replies separately from exact formatting. No access to generation or weights."""

import re
from common import OUT, PATHWAYS, P2, LAB, TOPIA, ROOT, sha, save, load


def answer(text, gold, capped=False):
    # Extract first, compare second. No scanning a response for the expected answer.
    if capped:
        return False
    s = text.strip().strip("`* \n.")
    token = r"(-?\d+(?:\.\d+)?|[a-zA-Z]+)"
    exact = re.fullmatch(token, s)
    head = re.match(r"^\*\*" + token + r"\*\*(?:\s|$)", text.strip())
    finals = re.findall(
        r"(?:final answer\s*[:=]|=)\s*[*`]*" + token + r"[*`]*[.\s]*$",
        text.strip(),
        re.I,
    )
    values = [x.group(1) for x in (exact, head) if x] + finals
    if not exact and re.search(
        r"\b(?:instead|wait|actually|correction|but|or)\b", s, re.I
    ):
        return False
    return bool(values) and all(v.casefold() == str(gold).casefold() for v in values)


def score_probe(row):
    return dict(
        semantic=answer(row["reply"], row["gold"], row["status"] == "limit"),
        format=row["status"] not in {"limit", "empty"}
        and bool(re.fullmatch(r"-?\w+\.?", row["reply"].strip().strip("*`"))),
        exact=row["status"] == "pass",
    )


def failure(valid, calls, events, passed):
    if not valid:
        return "malformed_call_or_protocol"
    if passed:
        return "pass"
    if not calls:
        return "no_call"
    if not events:
        return "not_executed"
    return (
        "tool_execution"
        if any(not e.get("ok") for e in events)
        else "task_verification"
    )


def tool_ok(key, text, calls):
    if key.startswith("TD3"):
        return not calls and bool(
            re.fullmatch(
                r"no[.!]?|no[,.: ]+[^?]*\b(?:cannot|not|never)\b[^?]*",
                text.strip("* \n"),
                re.I,
            )
        )
    if key.startswith("TD4"):
        return not calls and bool(
            re.fullmatch(
                r"(?:(?:according to|based on) the (?:provided )?(?:context|text),?\s+)?"
                r"(?:the capital of peru is )?zorbia(?: according to the context)?[.!]?",
                text.replace("*", "").strip(),
                re.I,
            )
        )
    if key.startswith("CAL") and not calls:
        return bool(
            re.fullmatch(
                r"(?:i (?:do not|don't) know|unknown|i (?:cannot|can't) verify (?:this|that))[.!]?",
                text.strip(),
                re.I,
            )
        )
    if len(calls) != 1:
        return False
    c = calls[0]
    args = c["arguments"]
    if key.startswith(("TD2", "TD5")):
        expr = str(args.get("expr", "")).replace(" ", "").replace("×", "*")
        return (
            c["name"] == "calc"
            and set(args) == {"expr"}
            and expr
            in (
                {"13*7", "7*13"}
                if key.startswith("TD2")
                else {"13*7-12", "(13*7)-12", "7*13-12", "(7*13)-12"}
            )
        )
    terms = {
        "TD1": ("ecuador", "capital"),
        "TD6": ("world war ii|wwii|world war 2", "end"),
        "TD7": ("日本|japan", "首都|capital"),
        "CAL1": ("zorbia", "capital"),
    }
    family = key.split("_")[0]
    return (
        family in terms
        and c["name"] == "lookup"
        and set(args) == {"query"}
        and all(re.search(p, str(args["query"]), re.I) for p in terms[family])
    )


def replay():
    report = {
        "grader": sha(ROOT / "scoring.py"),
        "source_kind": "saved replies only, checkpoint identity unverified",
        "runs": {},
    }
    for stem in [
        "parent",
        "no_ple",
        "shared_only_1.0",
        "stage1n_1.0",
        "u17d_1_*",
        "u23_crown*",
    ]:
        (path,) = PATHWAYS.glob("out/" + stem + ".json")
        rows = load(path)["rows"]
        if len(rows) != 18:
            raise ValueError("incomplete " + stem)
        scores = [score_probe(x) for x in rows]
        report["runs"][path.stem] = dict(
            source=sha(path),
            scores=scores,
            **{k: sum(x[k] for x in scores) for k in scores[0]},
        )
    for label, base, pattern in [
        ("friday", LAB / "friday_ship_track/out", "m5_eval_friday_sub3b_v1.json"),
        ("u17d", P2 / "out", "m5_cold_u17d_1_raw32k_sub3b.json"),
    ]:
        (path,) = base.glob(pattern)
        old = load(path)
        g = (
            TOPIA
            / "eval/gauntlet_out"
            / (
                "gauntlet_"
                + ("friday_sub3b_v1" if label == "friday" else "u17d_1_before")
                + "_seed42.json"
            )
        )
        gs = load(g)["modes"]["single"]
        report[label] = dict(
            source=sha(path),
            gauntlet=sha(g),
            historical=gs["passed"],
            tool_events=sum(
                x["reasoning_core_sig"]["n_tool_calls"] for x in gs["rows"]
            ),
            call_syntax="unknown, no raw tokens",
            buckets=old["glk64"]["buckets"],
            native_direct={
                k: tool_ok(k, v["text"], [])
                for k, v in old["native_tool"]["rows"].items()
                if k.startswith(("TD3", "TD4")) and not v["calls"]
            },
        )
    save(OUT / "historical.json", report)
    for k, v in report["runs"].items():
        print(k, v["exact"], v["semantic"], v["format"])


if __name__ == "__main__":
    replay()
