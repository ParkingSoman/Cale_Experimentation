"""Record the separate reading of saved development replies without changing any grade."""

from common import PATHWAYS, OUT, ROOT, load, sha, save
from scoring import score_probe
from probes import DEV, CHECKS, SUFFIX, grade


def main():
    path = OUT / "historical.json"
    old = load(path)
    existing = load(OUT / "historical_review.json")
    if existing["historical"] != sha(path):
        raise ValueError("Historical review source changed")
    reviewed = existing["runs"]
    for key in ("parent_vocab_only", "shared_only_0.5"):
        f = PATHWAYS / "out" / (key + ".json")
        rows = load(f)["rows"]
        scores = [score_probe(x) for x in rows]
        manual = []
        if key == "shared_only_0.5":
            row = rows[15]
            if (
                not row["reply"].startswith(
                    "UNKNOWN\n\nThe text states only that Dane has a kite"
                )
                or row["status"] != "incorrect"
            ):
                raise ValueError("Changed source")
            manual.append(
                dict(
                    index=15,
                    domain=row["domain"],
                    reply=row["reply"],
                    reason="Correct explicit UNKNOWN followed by an unrequested explanation.",
                )
            )
        semantic = sum(x["semantic"] for x in scores)
        reviewed[key] = dict(
            source=sha(f),
            exact=sum(x["exact"] for x in scores),
            automatic_semantic=semantic,
            reviewed_final_answer=semantic + len(manual),
            limit=sum(x["status"] == "limit" for x in rows),
            additional=manual,
            solved=[i for i, x in enumerate(scores) if x["semantic"]]
            + [x["index"] for x in manual],
        )
    for key, run in reviewed.items():
        f = PATHWAYS / "out" / (key + ".json")
        if sha(f) != run["source"] or (
            key in old["runs"] and old["runs"][key]["source"] != run["source"]
        ):
            raise ValueError("Mismatched historical evidence")
        rows = load(f)["rows"]
        for row, (domain, q, gold) in zip(rows, DEV + CHECKS, strict=True):
            if (row["domain"], row["messages"][-1]["content"], row["gold"]) != (
                domain,
                q + SUFFIX,
                gold,
            ):
                raise ValueError("mismatched prompt")
            if grade(row["reply"], gold, row["status"] == "limit") != row["status"]:
                raise ValueError("mismatched original grade")
        if any(rows[x["index"]]["reply"] != x["reply"] for x in run["additional"]):
            raise ValueError("mismatched adjudication")
        parent = set(reviewed["parent"]["solved"])
        s = set(run["solved"])
        names = [f"{d}_{i}" for i, (d, _, _) in enumerate(DEV + CHECKS)]
        run["gained_vs_parent"] = [names[i] for i in sorted(s - parent)]
        run["lost_vs_parent"] = [names[i] for i in sorted(parent - s)]
        print(
            key, run["exact"], run["automatic_semantic"], run["reviewed_final_answer"]
        )
    existing["reviewer"] = sha(ROOT / "historical_review.py")
    save(OUT / "historical_review.json", existing)


if __name__ == "__main__":
    main()
