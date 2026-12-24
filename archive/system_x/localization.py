"""Mechanistic positive control. Can an answer-specific knockout spare the same output?"""

import dataclasses

import numpy as np

import probes as p
from measure import evaluate, save
from neuron import instrument, margin
from race import mxmask, topmask


def localize(model, tok, out):
    cases = p.rows("train")
    observations = []
    for fact in [
        r
        for r in cases
        if r.group == "recall" and r.id.startswith("twin:") and r.answer.isdigit()
    ]:
        a = int(fact.answer)
        given = next(r for r in cases if r.id == fact.id + "/same")
        swap = next(r for r in cases if r.id == fact.id + "/swap")
        restated = next(r for r in cases if r.id == fact.id + "/alt")
        calc = p.Case(
            fact.id + "/derive",
            "reason",
            f"What is {a - 1} + 1?" + p.SHORT,
            str(a),
            str(a + 1),
            "calculation",
        )
        panel = [fact, restated, given, swap, calc]
        raw = evaluate(model, tok, panel)
        record = dict(id=fact.id, raw=raw, arms=[])
        observations.append(record)
        if not raw[0]["ok"]:
            continue
        # Protect three contexts, then check an alternate wording excluded from ranking.
        g = margin(model, tok, fact)[1].sum(-1)
        b = sum(abs(margin(model, tok, r)[1].sum(-1)) for r in panel[2:])
        s = np.maximum(g, 0) / (b + np.median(b[b > 0]))
        for k in (8, 32, 128, 512):
            mask = topmask(s, k)
            with instrument(model, mask=mxmask(mask)):
                result = evaluate(model, tok, panel)
            record["arms"].append(
                dict(count=k, rows=result, ids=np.flatnonzero(mask).tolist())
            )
        print(
            "Local",
            fact.id,
            [r["text"][:30] for r in raw],
            [[r["bucket"] for r in d["rows"]] for d in record["arms"]],
        )
        save(out / "diagnosis/local.json", observations)


def foil_test(model, tok, out):
    """Vary ONLY the recall foil. No label, gate or prompt changes at inference."""
    cases = p.rows("train")
    records = []
    for fact in [c for c in cases if c.id in ("twin:sci:Neon", "twin:hl:WW2End")]:
        n = int(fact.answer)
        calc = p.Case(
            fact.id + "/derive",
            "reason",
            f"What is {n - 1} + 1?" + p.SHORT,
            str(n),
            str(n + 1),
            "calculation",
        )

        def lookup(suffix):
            return next(c for c in cases if c.id == fact.id + suffix)

        panel = [fact, lookup("/alt"), lookup("/same"), lookup("/swap"), calc]
        if n == 1945:
            panel.extend(p.DEMO)
        raw = evaluate(model, tok, panel)
        control = sum(abs(margin(model, tok, r)[1].sum(-1)) for r in panel[2:])
        denom = control + np.median(control[control > 0])
        runs = []
        for foil in (fact.foil, str(n + 2), str(n + 5), None):
            c = dataclasses.replace(fact, foil=foil)
            g = margin(model, tok, c, contrast=foil is not None)[1].sum(-1)
            for k in (8, 512):
                mask = topmask(np.maximum(g, 0) / denom, k)
                with instrument(model, mask=mxmask(mask)):
                    answers = evaluate(model, tok, panel)
                runs.append(
                    dict(
                        foil=foil,
                        count=k,
                        ids=np.flatnonzero(mask).tolist(),
                        rows=answers,
                    )
                )
                print("Foil test", fact.id, foil, k, [r["text"][:35] for r in answers])
        records.append(dict(id=fact.id, raw=raw, arms=runs))
        save(out / "diagnosis/foils.json", records)


if __name__ == "__main__":
    import sys

    from fetch import ROOT
    from measure import load

    size = sys.argv[1]
    foil_test(*load(size), ROOT / "out" / size)
