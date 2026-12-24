"""Replay the original three complete cold runs. No model access or generation."""

from common import KIT, OUT, ROOT, load, save, sha
from measure import (
    cases,
    messages,
    score,
    summary,
    provenance,
    qpg,
    load_topia_tokenizer,
)


def main():
    initial = OUT / "initial"
    old = load(initial / "inputs.json")["spec"]
    new = provenance()
    if any(old[k] != new[k] for k in ("configuration", "tokenizer")):
        raise ValueError("unmatched configuration")
    log = dict(
        initial=old,
        corrected=new,
        rerun=sha(ROOT / "regrade.py"),
        sources={},
        changes=[],
    )
    tok = load_topia_tokenizer(KIT)
    for name in ("u17d", "friday", "aimer_256x16_m5"):
        path = initial / (name + ".json")
        record = load(path)
        if any(record["spec"][k] != v for k, v in old.items()) or set(
            record["rows"]
        ) != {c["id"] for c in cases()}:
            raise ValueError("incomplete or mixed data")
        log["sources"][name] = sha(path)
        replay = {}
        for c in cases():
            key = c["id"]
            r = record["rows"][key]
            msgs = messages(c, replay)
            if r["messages"] != msgs or r["prompt_ids"] != tok.encode_chat(
                msgs,
                tools=qpg.NATIVE_TOOLS_SCHEMA if c.get("tools") else None,
                reasoning_effort="off",
            ):
                raise ValueError("input mismatch")
            corrected = score(c, r["tokens"], r["stopped"], tok)
            diff = {k: [r[k], v] for k, v in corrected.items() if r[k] != v}
            if diff:
                log["changes"].append(dict(run=name, case=key, changes=diff))
            replay[key] = {**r, **corrected}
        record.update(rows=replay, summary=summary(replay), original=sha(path))
        record["spec"].update(new)
        dest = OUT / path.name
        if (
            dest.exists()
            and sha(dest) != sha(path)
            and load(dest).get("original") != sha(path)
        ):
            raise ValueError("Unrelated output exists")
        save(dest, record)
    save(OUT / "corrections.json", log)
    print(log["changes"])


if __name__ == "__main__":
    main()
