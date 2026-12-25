"""Secondary screen created after observing ceiling effects in the three baselines."""

import itertools
import random
import json
import re
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent


def cases():
    letters = "DFGJKT"
    orders = np.array(list(itertools.permutations(range(6))))
    assignments = np.argsort(orders, axis=1)
    rng = random.Random(783213)
    for i in range(12):
        valid = np.ones(len(orders), bool)
        clauses = []
        while valid.sum() > 1:
            a, b = rng.sample(range(6), 2)
            x, y = assignments[:, a], assignments[:, b]
            A, B = letters[a], letters[b]
            gap = rng.choice([1, 2, 3])
            pred, txt = rng.choice(
                [
                    (x < y, f"{A} precedes {B}"),
                    (x > y, f"{A} follows {B}"),
                    (abs(x - y) == gap, f"{A} and {B} are {gap} positions apart"),
                    (x == y + 1, f"{A} immediately follows {B}"),
                    (abs(x - y) > 1, f"{A} and {B} are nonadjacent"),
                ]
            )
            if 0 < (valid & pred).sum() < valid.sum():
                valid &= pred
                clauses.append(txt)
        rng.shuffle(clauses)
        target = "".join(letters[j] for j in orders[valid][0])
        q = (
            "A printer emits each of D,F,G,J,K,T once. "
            + ". ".join(clauses)
            + ". Return the unique six letters in printing order, without separators."
        )
        yield dict(id=f"order-{i}", prompt=q, answers=[target], skill="deduction")
    digits = np.array(list(itertools.permutations(range(1, 8), 4)))
    a, b, c, d = digits.T
    for i in range(12):
        target = rng.randrange(2, 6)
        score = (a + target * b) - (c + 2 * d)
        u, v = rng.choice([(1, 2), (2, 3), (3, 1)])
        extra = u * a + v * c
        if i % 2:
            truth = a + d > b + c
            claim = "a+d > b+c"
        else:
            truth = a + c < b + d
            claim = "a+c < b+d"
        candidates = []
        for x in range(-5, 11):
            for y in range(5, 23):
                subset = (score == x) & (extra == y)
                fail = subset & ~truth
                if 1 <= fail.sum() <= 3 and (subset & truth).sum() >= 1:
                    candidates.append((x, y, fail))
        x, y, fail = rng.choice(candidates)
        ans = ["".join(map(str, row)) for row in digits[fail]]
        q = (
            f"An engineer claims that the assertion below always holds for four distinct integers a,b,c,d chosen from 1 through 7 inclusive.\n"
            f"if a + {target}*b - c - 2*d == {x} and {u}*a + {v}*c == {y}:\n    assert {claim}\n"
            "Supply a failing input. Report a,b,c,d as four consecutive digits without separators."
        )
        yield dict(id=f"witness-{i}", prompt=q, answers=ans, skill="falsification")


def grade(row, case):
    t = row["text"].split("</think>")[-1].replace("*", "").strip().upper()
    pat = (
        r"\b[DFGJKT](?:[ ,\-]*[DFGJKT]){5}\b"
        if case["skill"] == "deduction"
        else r"(?<!\d)[1-7](?:[ ,]*[1-7]){3}(?!\d)"
    )
    # A correction explicitly marked as the final answer supersedes a trial.
    last = re.split(r"(?:^|\n)\s*#*\s*(?:FINAL )?ANSWER(?:\s*:|\s*\n)", t)[-1]
    final_line = t.splitlines()[-1].strip() if t else ""
    match = re.fullmatch(pat, final_line) or re.search(pat, last) or re.search(pat, t)
    v = re.sub("[ ,\\-]", "", match[0]) if match else ""
    return row["stop_reason"] == "eos" and "</think>" in row["text"] and v in case[
        "answers"
    ], v


if __name__ == "__main__":
    data = list(cases())
    assert len({x["prompt"] for x in data}) == 24
    for c in data:
        assert grade(dict(text="</think>" + c["answers"][0], stop_reason="eos"), c)[0]
    raw = json.dumps(data, indent=2).encode()
    path = ROOT / "stretch.json"
    if path.exists():
        assert raw == path.read_bytes()
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest())
