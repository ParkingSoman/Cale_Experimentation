"""Materialize fixed development inputs locally. Only anonymous token sequences go to the runner."""

from common import KIT, OUT, load, sha, save
from measure import (
    cases,
    score,
    summary,
    provenance,
    load_topia_tokenizer,
    qpg,
    messages,
)
import sys


def pack():
    tok = load_topia_tokenizer(KIT)
    inputs = []
    for c in cases():
        previous = c.get("previous")
        ids = tok.encode_chat(
            [{"role": "user", "content": c["q"]}],
            tools=qpg.NATIVE_TOOLS_SCHEMA if c.get("tools") else None,
        )
        inputs.append(
            dict(
                id=c["id"],
                previous=previous,
                first=next(x["q"] for x in cases() if x["id"] == previous)
                if previous
                else None,
                ids=ids,
                cap=c["cap"],
                kind=c["kind"],
                followup=c["q"] if previous else None,
            )
        )
    save(OUT / "inputs.json", dict(spec=provenance(), inputs=inputs))


def analyze(path):
    tok = load_topia_tokenizer(KIT)
    result = load(path)
    if (
        result["spec"]["inputs"] != sha(OUT / "inputs.json")
        or load(OUT / "inputs.json")["spec"] != provenance()
    ):
        raise ValueError("stale grading or inputs")
    result["spec"].update(provenance(), raw_report=sha(path))
    raw = result.pop("rows")
    rows = {}
    for c in cases():
        key = c["id"]
        if key not in raw:
            continue
        x = raw[key]
        msgs = messages(c, rows)
        expected = tok.encode_chat(
            msgs, tools=qpg.NATIVE_TOOLS_SCHEMA if c.get("tools") else None
        )
        if expected != x["prompt_ids"]:
            raise ValueError(f"input mismatch {key}")
        rows[key] = dict(
            messages=msgs,
            kind=c["kind"],
            prompt_ids=expected,
            remapped=x["remapped"],
            **score(c, x["tokens"], x["stopped"], tok),
        )
    if len(rows) != len(raw):
        raise ValueError("unexpected cases")
    save(OUT / "graded" / path.name, dict(**result, rows=rows, summary=summary(rows)))
    return summary(rows)


if __name__ == "__main__":
    if "pack" in sys.argv:
        pack()
    else:
        for p in sorted((OUT / "remote").glob("*.json")):
            print(p.stem, analyze(p))
