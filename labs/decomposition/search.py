"""Paired probe positions, group restoration and use-matched control."""

import numpy as np
from surgery import ranks


def probes(rows):
    seq = []
    for k, row in sorted(rows.items()):
        if not k.endswith("-on"):
            continue
        steps = [s for t in row["turns"] for s in t["steps"]]
        # Include the tool result boundary, internal answer transitions, and first decisions.
        s = steps[-1] if len(seq) % 3 == 1 else steps[0]
        take = len(s["gen_ids"]) // 2 if len(seq) % 3 == 2 else 0
        seq.append((k, s["prompt_ids"] + s["gen_ids"][:take]))
    assert len(seq) == 60
    return sorted(seq, key=lambda r: len(r[1]))


def split(cut, base, data):
    """Restore half the newly removed experts in descending reroute-risk order."""
    risk = ranks(data, "balanced")
    new = sorted(
        (risk[i, j], i, j) for i, row in enumerate(cut) for j in set(row) - set(base[i])
    )
    keep = [list(x) for x in base]
    for _, i, j in new[: len(new) // 2]:
        keep[i].append(j)
    return [sorted(x) for x in keep]


def matched(data, cut, base):
    rng = np.random.default_rng(871)
    f = data["counts"].sum(0)
    out = []
    for i, row in enumerate(cut):
        pool = set(range(256)) - set(base[i])
        chosen = list(base[i])
        for j in sorted(set(row) - set(base[i])):
            options = np.array(sorted(pool))
            distance = np.abs(f[i, options] - f[i, j])
            k = int(rng.choice(options[np.argsort(distance)[: min(12, len(pool))]]))
            pool.remove(k)
            chosen.append(k)
        out.append(sorted(chosen))
    return out
