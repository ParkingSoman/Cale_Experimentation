"""Paired development scores across the original band and corrected rules runs."""

import hashlib
import json
from pathlib import Path
import campaign  # noqa: F401
from bands import comparisons
from grade_stream import score, load_native_qwen4_tokenizer
from cases import EXCLUDED
from probes import record

OUT = Path(__file__).resolve().parent / "out"


def summary():
    tok = load_native_qwen4_tokenizer()
    records = {}
    totals = {}
    ids = set()
    hashes = {}
    for tag in ("bands", "rules"):
        path = OUT / f"stream_{tag}.json"
        raw = json.loads(path.read_text())
        tagged = score(raw, tok)
        hashes[tag] = hashlib.sha256(path.read_bytes()).hexdigest()
        if not records:
            records = {k: {} for k in raw["rows"]}
            identity = [raw[k] for k in ("backbone", "shards", "arms")]
        if identity != [raw[k] for k in ("backbone", "shards", "arms")]:
            raise ValueError("unmatched models")
        keys = set(raw["rows"]["base"])
        if keys & ids:
            raise ValueError("overlap")
        ids.update(keys)
        for arm in records:
            for k in keys:
                r = raw["rows"][arm][k]
                records[arm][k] = dict(
                    tagged["scores"][arm][k], text=r["raw"], tokens=len(r["ids"])
                )
    receipt = json.loads((OUT / "stream_bands_calls.json").read_text())
    assert receipt["source"] == hashes["bands"]
    for name in ["strict", "reviewed", "runtime"]:
        values = {}
        for arm, rows in records.items():
            values[arm] = {}
            for key, row in sorted(rows.items()):
                passed = row["ok"] if name == "strict" else row["reviewed"]
                if name == "runtime" and key == "loomcalc":
                    passed = receipt["rows"][arm]["ok"]
                values[arm][key] = dict(row, ok=passed)
        totals[name] = {k: comparisons(values["base"], v) for k, v in values.items()}
    record(
        OUT / "scoreboard.json",
        dict(sources=hashes, excluded=EXCLUDED, records=records, scores=totals),
    )
    for name, arms in totals.items():
        print(name, {a: v["overall"]["candidate"] for a, v in arms.items()})


if __name__ == "__main__":
    summary()
