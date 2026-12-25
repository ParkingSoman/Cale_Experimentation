"""Generate two fixed batteries. Only prompts go to the model."""

import json
import hashlib
import random
from pathlib import Path
import z3
from evalplus.data import get_human_eval_plus

ROOT = Path(__file__).parent
HE = [
    [0, 8, 16, 25, 57, 73, 11, 24, 29, 48, 62, 120],
    [1, 21, 39, 71, 86, 112, 14, 42, 52, 56, 96, 155],
]
# Alternate surface, same function contract
stories = [
    "A pair of lamp strips is recorded as two equal-length strings of 0s and 1s. For each position emit 1 for disagreement and 0 otherwise. Return the resulting string.",
    "A warehouse has n items (n > 1). What is the largest possible equal carton size smaller than n that wastes no space? Return that integer.",
    "A dashboard receives a list of label strings and a prefix. Return all the labels beginning with that prefix, preserving order and duplicates.",
    "A tag is valid if it reads identically in both directions, including case and punctuation. Return a boolean, treating an empty tag as valid.",
    "A motion curve has integer coefficients supplied in ascending powers of time. Return the velocity coefficients in the same convention, dropping the constant term before multiplying.",
    "An event monitor keeps only the k greatest readings, including duplicates. Given the list and k, return the retained values from low to high. For zero slots return an empty list.",
    "A display reveals the input string one additional character at a time. Return a list of each successive nonempty screen, including the entire message.",
    "Each number in a sequence of counters must advance one tick. Return a list of the new values in original order.",
    "A warehouse accepts a list of shipments exactly when each weight is strictly below a supplied limit. Return a boolean for the list and limit.",
    "A recorder logs arrivals as < and departures as >. Starting empty, determine whether every departure is backed by a prior unmatched arrival and no arrivals remain unmatched at the end.",
    "The prime-numbered seats below a given integer n win prizes. Provide their numbers in increasing order, excluding n.",
    "A signed integer is printed on a ticket. Return a tuple counting its even decimal digits first and its odd digits second, ignoring the sign.",
]


def deduction(pack, i):
    rng = random.Random(3901 + 157 * pack + i)
    names = list("JKNQRY" if not pack else "BHLSUZ")
    rng.shuffle(names)
    vs = z3.Bools(" ".join(names))
    rules = []
    for j in range(1, 6):
        a, b = names[j - 1 : j + 1]
        x, y = vs[j - 1 : j + 1]
        neg = rng.randrange(2)
        if j > 1 and j % 2 == pack:
            k = rng.randrange(j - 1)
            rules.append(
                (
                    y == z3.Xor(x, vs[k]),
                    f"{b} = ({a} != {names[k]})",
                    f"{b} is active exactly when {a} and {names[k]} differ",
                )
            )
        else:
            rules.append(
                (
                    y == (z3.Not(x) if neg else x),
                    f"{b} = {'not ' if neg else ''}{a}",
                    f"{b} is the {'opposite' if neg else 'same'} state as {a}",
                )
            )
    initial = bool(rng.randrange(2))
    solver = z3.Solver()
    solver.add(vs[0] == initial, *[r[0] for r in rules])
    assert solver.check() == z3.sat
    targets = [vs[5], vs[3], vs[4]]
    bits = "".join("1" if z3.is_true(solver.model()[v]) else "0" for v in targets)
    solver.add(z3.Or(*[v != (b == "1") for v, b in zip(targets, bits)]))
    assert solver.check() == z3.unsat
    if i < 6:
        rng.shuffle(rules)
        stem = (
            f"A beacon board has binary lights. {names[0]} starts {'active' if initial else 'inactive'}. "
            + ". ".join(r[2] for r in rules)
            + "."
        )
    else:
        stem = (
            "Trace this program without executing it.\n"
            + f"{names[0]} = {initial}\n"
            + "\n".join(r[1] for r in rules)
        )
    return (
        stem
        + f"\nGive the final states of {', '.join(map(str, targets))} in that order. Respond with three bits only, 1 for active or true and 0 otherwise.",
        bits,
    )


def falsify(pack, i):
    a, b = z3.Ints("a b")
    # Find a witness to the failure of a deterministic proposed invariant.
    m, n = (5 + i % 4, 3 + (i + pack) % 4)
    r = (i * 3 + pack + 1) % m
    p = (i + 2 * pack) % n
    mult = 2 + ((i // 2 + pack) % 3)
    op = a + mult * b if pack == 0 else a * b + mult
    lhs = f"a + {mult}*b" if not pack else f"a*b + {mult}"
    domain = z3.And(a >= 2, a < b, b <= 22)
    cond = z3.And(op % m == r, (a + b) % n != p)
    s = z3.Solver()
    s.add(domain, cond)
    assert s.check() == z3.sat
    pairs = [
        [x, y]
        for x in range(2, 22)
        for y in range(x + 1, 23)
        if ((x + mult * y if not pack else x * y + mult) % m == r and (x + y) % n != p)
    ]
    assert pairs
    if i < 6:
        stem = f"A clerk says that whenever {lhs} has remainder {r} on division by {m}, the sum a+b must have remainder {p} on division by {n}."
    else:
        stem = f"A programmer says this assertion never fails.\nif ({lhs}) % {m} == {r}:\n    assert (a+b) % {n} == {p}"
    return (
        stem
        + "\nDisprove the claim with integers satisfying 2 <= a < b <= 22. Reply only with the pair a,b.",
        pairs,
    )


def main():
    cases = []
    data = get_human_eval_plus()
    for pack in range(2):
        for i, idx in enumerate(HE[pack]):
            tid = f"HumanEval/{idx}"
            prob = data[tid]
            stem = (
                prob["prompt"]
                if i < 6
                else f"Define {prob['entry_point']} with positional arguments in the order described. "
                + stories[6 * pack + i - 6]
            )
            code = (
                "Supply one complete Python function with any necessary imports. Return code only.\n"
                + stem
            )
            for skill, (prompt, answer) in [
                ("python", (code, tid)),
                ("deduction", deduction(pack, i)),
                ("falsification", falsify(pack, i)),
            ]:
                cases.append(
                    dict(
                        id=f"{pack}-{skill}-{i}",
                        pack=pack,
                        skill=skill,
                        cross=i >= 6,
                        prompt=prompt,
                        answer=answer,
                    )
                )
    assert len(set(x["prompt"] for x in cases)) == 72
    raw = json.dumps(cases, indent=2).encode()
    path = ROOT / "frozen.json"
    if path.exists():
        assert raw == path.read_bytes(), "Refuse to replace frozen tasks"
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
