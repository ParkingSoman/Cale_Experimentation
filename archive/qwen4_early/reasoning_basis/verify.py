"""Independent small finite solvers. Inputs contain the premise worlds, never the expected string."""

from itertools import permutations
from fractions import Fraction


def solve(f, a, b, c, n, i):
    p, q, r = n

    def y(v):
        return "yes" if v else "no"

    delta = a + 2 * i - 1
    if f == "implication":
        possible = [
            w
            for w in range(8)
            if (not w & 1 or w & 2)
            and bool(w & 2) == bool(w & 4)
            and (w & 1 if i else not w & 2)
        ]
        return unique(y(w & 4) for w in possible)
    if f == "interval":
        return y(delta in range(a, a + b + 1))
    if f == "order":
        return unique(
            y(w.index(p) < w.index(r))
            for w in permutations(n)
            if w.index(p) < w.index(q)
            and (w.index(q) < w.index(r) if i else w.index(r) < w.index(p))
        )
    if f == "affine":
        return str(sum([a] + [b] * (c + i)))
    if f == "cycles":
        return (n * (a + 1))[3 * a + i]
    if f == "mirror":
        return "".join(reversed(("JK"[i] + str(a) + "KJ"[i])))
    if f == "fault":
        return unique(k for k in (p, q) if (k == q) == bool(i))
    if f == "trace":
        return unique(
            k for k, x in [("ADD", a + b), ("SUB", a - b)] if x == a + (2 * i - 1) * b
        )
    if f == "source":
        return unique(k for k, loss in [(p, b), (q, 0)] if a + b - loss == a + i * b)
    if f == "rotation":
        compass = (
            "north northeast east southeast south southwest west northwest".split()
        )
        initial = (a // 7 + i * (c % 7 + 1)) % 8
        return (compass * 2)[initial + 1 + a % 7]
    if f == "kinship":
        return dict(child=q, parent=p)[("child", "parent")[i]]
    if f == "scale":
        return str(Fraction(a * b, b) * (c + i))
    if f == "clamp":
        return y(not (1 - i))
    if f == "confounder":
        return y(i == 1)
    if f == "relay":
        return y(any([False, bool(i)]))
    if f == "override":
        return [entry for entry, signed in [(p, True), (q, i)] if signed][-1]
    if f == "exception":
        return "west" if i else "east"
    if f == "retract":
        return y(not (1 - i))
    if f == "visibility":
        return str([a, a + b][: i + 1][-1])
    if f == "message":
        return y(q in [p, (r, q)[i]])
    if f == "distinguish":
        return y(len({z % 2 if i else z > 0 for z in [a, a + 1]}) == 2)
    if f == "deadline":
        return y(max(a, b) + c <= delta + c)
    if f == "resource":
        return y(delta + b - b - a >= 0)
    if f == "route":
        return min({p: delta + b, q: a + b}.items(), key=lambda x: x[1])[0]
    if f in ("expectation", "worst_case", "regret"):
        payouts = {
            "expectation": [(0, 2 * a), (delta, delta)],
            "worst_case": [(a, a + b), (2 * a, delta)],
            "regret": [(a, 0), (0, delta)],
        }[f]
        best = list(map(max, zip(*payouts)))

        def value(row):
            if f == "expectation":
                return sum(row) / len(row)
            if f == "worst_case":
                return min(row)
            return -max(m - x for m, x in zip(best, row))

        return (p, q)[max(range(2), key=lambda j: value(payouts[j]))]
    if f == "tile":
        left = (p, r)[i]
        return unique(
            " ".join(w) for w in permutations([left, left, q]) if w == w[::-1]
        )
    if f == "palette":
        return unique(
            " ".join(w)
            for w in permutations(n)
            if w[1] == q and (w.index(p) > w.index(r)) == bool(i)
        )
    if f == "program":

        def exe(w):
            x = a
            for instr in w:
                x = x + 1 if instr == "INC" else 2 * x
            return x

        return unique(
            " ".join(w)
            for w in permutations(["INC", "DOUBLE"])
            if exe(w) == 2 * a + 1 + i
        )
    raise KeyError(f)


def unique(values):
    (result,) = set(values)
    return result
