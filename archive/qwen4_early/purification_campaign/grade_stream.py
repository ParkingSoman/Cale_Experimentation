"""Grade only completed M5 trials. Never use the one-token traces as answers."""

import json
import re
from pathlib import Path
from cases import FRESH
import campaign  # noqa: F401
from measure_live import grade
from qwen4_protocol_and_graders import load_native_qwen4_tokenizer, compute_text_rep4
from bands import comparisons
from scoring import answer

OUT = Path(__file__).resolve().parent / "out"


def score(raw, tok):
    if raw["options"]["cap"] <= 1 or raw["options"]["end"] != 40:
        raise ValueError("probe only")
    specs = {r["id"]: r for r in FRESH}
    scored = {}
    for arm, items in raw["rows"].items():
        data = {}
        for name, r in items.items():
            assert r["prompt"] == raw["rows"]["base"][name]["prompt"]
            spec = specs[name]
            ids = r["ids"]
            sr = r["status"]
            if sr not in ("eos", "cap_hit"):
                raise ValueError("run pending")
            if sr == "cap_hit":
                assert len(ids) == raw["options"]["cap"]
            text = tok.decode(ids, skip_special_tokens=False)
            if text != r["raw"]:
                raise ValueError("tokenizer mismatch")
            ok, bucket = grade(spec, text, ids, sr, tok)
            rep = compute_text_rep4(text, gen_ids=ids, tok=tok)
            reviewed = ok
            if spec["kind"] in ("logic", "arith", "programming", "supplied"):
                reviewed = reviewed or answer(text, spec["answer"], sr != "eos")
            if (
                spec["kind"] == "logic"
                and sr == "eos"
                and "<" not in text
                and ">" not in text
            ):
                # Explicit opening answer followed by an explanation. Reject
                # contradictory standalone answers in the same response.
                statements = [
                    s.strip().strip("* .!").casefold() for s in text.splitlines()
                ]
                choices = {s for s in statements if s in ("yes", "no", "sí")}
                reviewed = (
                    reviewed
                    or (statements[0] == spec["answer"] and choices == {spec["answer"]})
                    if statements
                    else False
                )
            if spec["kind"] == "arith" and sr == "eos":
                # Retrospective complete-answer review permits a numeric last
                # line if the final displayed equality agrees with it.
                final = text.strip().splitlines()[-1].strip().strip("* ")
                equations = re.findall(r"=\s*(-?\d+)\b", text)
                if equations and equations[-1] == final == spec["answer"]:
                    reviewed = True
            data[name] = dict(
                reviewed=reviewed,
                ok=ok,
                bucket=bucket,
                stop=sr,
                domain=spec["kind"],
                rep4=rep,
            )
        scored[arm] = data
    reviewed = {
        arm: {k: dict(v, ok=v["reviewed"]) for k, v in rows.items()}
        for arm, rows in scored.items()
    }
    return dict(
        scores=scored,
        original_including_ambiguous={
            k: comparisons(scored["base"], v, True) for k, v in scored.items()
        },
        reviewed_paired={
            k: comparisons(reviewed["base"], v) for k, v in reviewed.items()
        },
        paired={k: comparisons(scored["base"], v) for k, v in scored.items()},
    )


if __name__ == "__main__":
    import sys

    tok = load_native_qwen4_tokenizer()
    for tag in sys.argv[1:]:
        result = score(json.loads((OUT / f"stream_{tag}.json").read_text()), tok)
        (OUT / f"stream_{tag}_grades.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False)
        )
        print(
            tag,
            {
                k: {q: v["ok"] for q, v in vals.items()}
                for k, vals in result["scores"].items()
            },
        )
