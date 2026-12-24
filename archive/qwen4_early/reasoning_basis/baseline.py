"""Open, paired parent comparison. Never selects on blind questions."""

import time
from lab import OUT, HERE, digest, source, save, load
from probes import DEV, SUFFIX, grade


def baseline(cap=16, limit=12, wait=False, precision="nf4"):
    from engine import Engine, Lane

    engine = Engine(precision, wait=wait)
    cases = DEV[:limit]
    sig = digest(
        [
            source(HERE / "engine.py", HERE / "baseline.py", HERE / "lab.py"),
            engine.identity,
            cases,
            SUFFIX,
            cap,
        ]
    )
    path = OUT / f"parents-{sig[:16]}.json"
    if path.exists() and load(path).get("complete"):
        return path
    lanes = []
    for domain, q, gold in cases:
        ids = engine.tokens(q + SUFFIX)
        lanes.extend([Lane(ids, p) for p in ("raw", "stable")])
    start = time.monotonic()

    def store(step):
        rows = []
        for n, t in enumerate(lanes):
            domain, q, gold = cases[n // 2]
            reply = engine.reply(t)
            rows.append(
                dict(
                    index=n // 2,
                    parent=t.parent,
                    domain=domain,
                    q=q,
                    gold=gold,
                    **reply,
                    status=grade(reply["text"], gold, not t.done)
                    if t.done or step + 1 == cap
                    else "running",
                )
            )
        scores = {
            p: sum(r["status"] == "pass" and r["parent"] == p for r in rows)
            for p in ("raw", "stable")
        }
        complete = all(r["status"] != "running" for r in rows)
        ref = (
            ("stable" if scores["stable"] >= scores["raw"] else "raw")
            if complete
            else None
        )
        save(
            path,
            dict(
                identity=engine.identity,
                signature=sig,
                precision=precision,
                cap=cap,
                complete=complete,
                scores=scores,
                reference=ref,
                rows=rows,
                seconds=time.monotonic() - start,
            ),
        )
        print(
            step + 1,
            scores,
            "stopped",
            sum(t.done for t in lanes),
            path.name,
            flush=True,
        )

    engine.generate(lanes, cap, store, restart=path.with_suffix(".safetensors"))
    return path


if __name__ == "__main__":
    print(baseline(wait=True))
