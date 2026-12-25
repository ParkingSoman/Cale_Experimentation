"""Measure overlap before using any battery as evidence."""

from pathlib import Path
import json
import re
from .. import HYPERLAB_OUT
from .. import merge_6b_vector_audit as audit
from .donors import select

out = HYPERLAB_OUT / "trace_study_v1"
root = Path(__file__).parent


def grams(text, n, content=False):
    ws = (audit._content_words if content else audit._tok_words)(text)
    return set(zip(*(ws[i:] for i in range(n))))


def check():
    cases = json.loads((root / "frozen.json").read_text())
    cases += json.loads((root / "stretch.json").read_text())
    docs = []
    decoder = audit._load_decoder()
    for file, key in [
        ("pillar8_uoi/diverse_8pillar_v1.json", "bright_trails"),
        ("trails/clean_dye_p1to8_v1.json", "trails"),
        ("trails/philo_eos14_n14.json", "trails"),
        ("trails/philo_v5_n112_T512.json", "prompts"),
    ]:
        for i, row in enumerate(json.loads((audit.NT_FAST / file).read_text())[key]):
            ids = (
                row.get("ids")
                if isinstance(row, dict)
                else row
                if isinstance(row, list)
                else None
            )
            body = (
                audit._strip_system(audit._decode_ids(ids, decoder))
                if ids
                else str(row)
            )
            docs.append((file + str(i), body, audit._extract_user_turns(body) or body))
    replica = (out / "donor_replica.json").exists()
    for p in sorted(out.glob("donor_*.json")):
        for r in select(json.loads(p.read_text())):
            docs.append((r["id"], r["prompt"] + "\n" + r["text"], r["prompt"]))
    assert len(docs) == 369 + 16 * replica
    regression = audit.run_zero_overlap_audit(
        save=False, extra_traces=tuple(docs[305:])
    )
    (out / "regression_overlap.json").write_text(json.dumps(regression, indent=2))
    print(
        "Regression flags",
        {key: v for key, v in regression.items() if key.startswith("hits") and v},
    )
    hits = {}
    for n in [6, 5, 3]:
        idx = {}
        for name, body, user in docs:
            for g in grams(body if n == 6 else user, n, n == 3):
                idx.setdefault(g, []).append(name)
        for c in cases:
            for g in sorted(grams(c["prompt"], n, n == 3) & idx.keys()):
                hits.setdefault(c["id"], []).append([" ".join(g), idx[g]])
    for c in cases:
        for entity in re.findall(r"(?:def |Define )([A-Za-z_]\w+)", c["prompt"]):
            sources = [
                name
                for name, body, _ in docs
                if re.search(r"\b" + re.escape(entity) + r"\b", body)
            ]
            if sources:
                hits.setdefault(c["id"], []).append([entity, sources])
    print(len(docs), "documents", len(hits), "flagged", str(hits)[:1200])
    if replica and not (out / "overlap.json").exists():
        primary = {
            k: [
                [g, [v for v in values if not v.startswith("replica-")]]
                for g, values in pairs
                if any(not v.startswith("replica-") for v in values)
            ]
            for k, pairs in hits.items()
        }
        (out / "overlap.json").write_text(
            json.dumps({k: v for k, v in primary.items() if v}, indent=2)
        )
    dest = out / ("overlap_replica.json" if replica else "overlap.json")
    dest.write_text(json.dumps(hits, indent=2))
    if replica:
        assert set(hits) == set(json.loads((out / "overlap.json").read_text())), (
            "Additional exclusions needed for replica"
        )


if __name__ == "__main__":
    check()
