"""Kant, Logic §§22,47–50 and AA II 171–2. Independent four-cell blocks."""

from dataclasses import dataclass
from functools import lru_cache
from collections import Counter
from sympy import symbols, And, Or
from sympy.logic.boolalg import truth_table

AXES = ("predication", "opposition")
SIZES = {"train": 512, "dev": 128, "test": 256}
# noun, ordinary property, lexical absence, exclusive alternatives, time and facet
DOMAINS = {
    "train": [
        ("case", "red", "empty", "white", "black", "morning", "night", "lid", "base"),
        (
            "panel",
            "glossy",
            "unmarked",
            "orange",
            "pink",
            "sunrise",
            "sunset",
            "left edge",
            "right edge",
        ),
        (
            "card",
            "stamped",
            "unsigned",
            "gold",
            "silver",
            "Monday",
            "Tuesday",
            "front",
            "back",
        ),
        (
            "jar",
            "sealed",
            "unlabelled",
            "green",
            "yellow",
            "April",
            "May",
            "rim",
            "neck",
        ),
    ],
    "dev": [
        (
            "box",
            "heavy",
            "unpainted",
            "brown",
            "purple",
            "noon",
            "midnight",
            "top",
            "bottom",
        )
    ],
    "test": [
        (
            "tile",
            "smooth",
            "undecorated",
            "violet",
            "blue",
            "spring",
            "winter",
            "upper half",
            "lower half",
        ),
        (
            "flag",
            "striped",
            "colourless",
            "teal",
            "grey",
            "June",
            "August",
            "border",
            "centre",
        ),
    ],
}
# Unique entity pairs across splits.
IDS = ["AB", "CD", "EF", "GH", "JK", "LM", "NP"]
X = (
    "ordinary",
    "scope",
    "negative_predicate",
    "absence",
    "nested",
    "distractor",
    "paraphrase",
    "embedded",
)
Y = (
    "quantifiers",
    "quantifier_paraphrase",
    "third_option",
    "subject",
    "time",
    "respect",
    "forces",
    "equivalent",
)
a, b, c = symbols("a b c")


@dataclass(frozen=True)
class Example:
    axis: str
    domain: str
    family: str
    block: str
    polarity: int
    positive: str
    negative: str
    question: str
    first: str
    foil: str

    def texts(self):
        return [
            body + " " + self.question + " Answer True or False."
            for body in (self.positive, self.negative)
        ]


@lru_cache(None)
def worlds(expr):
    return tuple(bool(v) for v in truth_table(expr, [a, b, c], input=False))


def relation(u, v):
    x, y = worlds(u), worlds(v)
    if len(set(x)) != 2 or len(set(y)) != 2:
        raise ValueError("Trivial clause")
    both = any(i and j for i, j in zip(x, y))
    neither = any(not i and not j for i, j in zip(x, y))
    return {
        (False, False): "exact",
        (False, True): "contrary",
        (True, False): "subcontrary",
        (True, True): "independent",
    }[both, neither]


def clauses(split, k, s, t, p, absent):
    """A clause and the same clause denied. Polarity is relative to the named predicate."""
    mode = list(SIZES).index(split)
    prop = absent if k in (2, 3) else p

    def forms(x):
        fact = f"{x} is {prop}"
        if k == 0:
            return [
                (fact, f"{x} is not {prop}"),
                (f"it is true that {fact}", f"it is false that {fact}"),
                (f"{x} counts as {prop}", f"{x} does not count as {prop}"),
            ][mode]
        if k == 1:
            return [
                (f"it is the case that {fact}", f"it is not the case that {fact}"),
                (f"the claim that {fact} holds", f"the claim that {fact} fails"),
                (
                    f"the statement '{fact}' is correct",
                    f"the statement '{fact}' is incorrect",
                ),
            ][mode]
        if k == 2:
            return [
                (
                    f"{x} belongs to the {prop} group",
                    f"{x} does not belong to the {prop} group",
                ),
                (
                    f"{x} falls inside the {prop} class",
                    f"{x} falls outside the {prop} class",
                ),
                (
                    f"{x} is among the items classified as {prop}",
                    f"{x} is excluded from the items classified as {prop}",
                ),
            ][mode]
        if k == 3:
            return [
                (fact, f"{x} is not {prop}"),
                (f"{x} qualifies as {prop}", f"{x} fails to qualify as {prop}"),
                (
                    f"the description '{prop}' applies to {x}",
                    f"the description '{prop}' does not apply to {x}",
                ),
            ][mode]
        if k == 4:
            return [
                (
                    f"it is false that {x} is not {prop}",
                    f"it is true that {x} is not {prop}",
                ),
                (f"the denial that {fact} is false", f"the denial that {fact} is true"),
                (
                    f"it is incorrect to say that {x} is not {prop}",
                    f"it is correct to say that {x} is not {prop}",
                ),
            ][mode]
        if k == 5:
            return [
                (f"{x} has the property '{prop}'", f"{x} lacks the property '{prop}'"),
                (
                    f"the label '{prop}' fits {x}",
                    f"the label '{prop}' does not fit {x}",
                ),
                (
                    f"{x} meets the criterion '{prop}'",
                    f"{x} falls short of the criterion '{prop}'",
                ),
            ][mode]
        if k == 6:
            return [
                (f"the report affirms that {fact}", f"the report denies that {fact}"),
                (
                    f"the register confirms that {fact}",
                    f"the register rules out that {fact}",
                ),
                (f"the record verifies that {fact}", f"the record refutes that {fact}"),
            ][mode]
        return [
            (
                f"the claim that {fact} is accurate",
                f"the claim that {fact} is inaccurate",
            ),
            (
                f"the assertion '{fact}' is upheld",
                f"the assertion '{fact}' is rejected as false",
            ),
            (
                f"the account saying that {fact} is right",
                f"the account saying that {fact} is wrong",
            ),
        ][mode]

    return prop, forms(s), forms(t)


def opposition(split, k, n, s, t, p, d, i):
    """Each possible left claim has one exact complement and one foil on the right."""
    mode = list(SIZES).index(split)
    _, _, _, col1, col2, t1, t2, f1, f2 = d
    intro = ""
    if k < 2:
        group = f"{n}s" if n != "box" else "boxes"
        intro = f"There are exactly three {group}. "
        all_, one = And(a, b, c), Or(a, b, c)
        base = [
            (
                f"every {n} is {p}",
                f"at least one {n} is {p}",
                f"at least one {n} is not {p}",
                f"no {n} is {p}",
            ),
            (
                f"all three {group} are {p}",
                f"one or more {group} are {p}",
                f"not all three {group} are {p}",
                f"none of the three {group} are {p}",
            ),
            (
                f"each {n} has the property '{p}'",
                f"there exists a {n} with the property '{p}'",
                f"there exists a {n} without the property '{p}'",
                f"every {n} lacks the property '{p}'",
            ),
        ][mode]
        u, v, w, z = base
        if k == 1:
            # Logical equivalence of 'not all' and 'at least one not' (Logic §47).
            w, z = [
                (f"it is false that {u}", f"it is false that {v}"),
                (
                    f"the number of {p} {group} is below three",
                    f"the number of {p} {group} is zero",
                ),
                (f"the claim that {u} is false", f"the claim that {v} is false"),
            ][mode]
        return intro, [(u, all_), (v, one)], [(w, ~all_), (z, ~one)]
    if k == 2:
        intro = f"{s} has exactly one colour, possibly any colour. "
        u, v = f"{s} is {col1}", f"{s} is {col2}"
        # Two exclusive alternatives, with both false allowed.
        aa, bb = a & ~b, b & ~a
        return intro, [(u, aa), (v, ~bb)], [(f"it is false that {u}", ~aa), (v, bb)]
    if k == 3:
        u, v = f"{s} is {p}", f"{t} is {p}"
    if k == 4:
        u, v = f"{s} is {p} at time {t1}", f"{s} is {p} at time {t2}"
    if k == 5:
        u, v = f"the {f1} of {s} is {col1}", f"the {f2} of {s} is {col1}"
    if k == 6:
        u, v = [
            (f"a force pulls {s} east", f"a force pulls {s} west"),
            (f"{s} experiences a northward push", f"{s} experiences a southward push"),
            (
                f"one or more forces act upward on {s}",
                f"one or more forces act downward on {s}",
            ),
        ][mode]
    if k == 7:
        u, v = f"{s} is {p}", f"{t} is {p}"

    def neg(q):
        return [
            f"it is not the case that {q}",
            f"the statement '{q}' is false",
            f"it is incorrect that {q}",
        ][mode]

    if k == 7:
        # Two opposed descriptions of the same subject. Foils have equal truth conditions.
        return (
            intro,
            [(u, a), (neg(u), ~a)],
            [(f"{s} is not {p}", ~a), (f"it is true that {u}", a)],
        )
    if k == 6:
        return intro, [(u, a), (neg(v), ~b)], [(neg(u), ~a), (v, b)]
    return intro, [(u, a), (v, b)], [(neg(u), ~a), (neg(v), ~b)]


def build(axis, split):
    rows = []
    mode = list(SIZES).index(split)
    for di, d in enumerate(DOMAINS[split]):
        n, p, absent, *_ = d
        letters = IDS[(0, 4, 5)[mode] + di]
        for k, family in enumerate(X if axis == AXES[0] else Y):
            for i in range(4):
                block = f"{split}-{n}-{family}-{i}"
                s, t = [f"{n} {x}{i + 1}" for x in letters]
                if i % 2:
                    s, t = t, s
                if axis == AXES[0]:
                    prop, u, v = clauses(split, k, s, t, p, absent)
                    for j, target in enumerate((s, t)):
                        prefix = [
                            f"Focus on {target}. ",
                            f"Inspect {target} only. ",
                            f"Regarding {target}, read this finding. ",
                        ][mode]

                        def body(q):
                            h = [u[q], v[1 - q]][:: (-1 if i >= 2 else 1)]
                            return (
                                prefix
                                + cap([" and ", ", whereas ", " while "][mode].join(h))
                                + "."
                            )

                        def claim(q):
                            return And((a, ~a)[q], (b, ~b)[1 - q])

                        for side in (0, 1):
                            expected = (a, b)[j] if not side else ~(a, b)[j]
                            if any(
                                x and not y
                                for x, y in zip(
                                    worlds(claim(j ^ side)), worlds(expected)
                                )
                            ):
                                raise ValueError(block)
                        questions = [
                            (f"Is {target} {prop}?", f"Is {target} not {prop}?"),
                            (
                                f"Does '{prop}' apply to {target}?",
                                f"Is '{prop}' ruled out for {target}?",
                            ),
                            (
                                f"Would it be correct to describe {target} as {prop}?",
                                f"Would it be wrong to describe {target} as {prop}?",
                            ),
                        ][mode]
                        for pol, q in zip((1, -1), questions):
                            rows.append(
                                Example(
                                    axis,
                                    n,
                                    family,
                                    block,
                                    pol,
                                    body(j),
                                    body(1 - j),
                                    q,
                                    "",
                                    "denial",
                                )
                            )
                else:
                    # Distinct collections for each quantified block.
                    intro, left, right = opposition(split, k, n, s, t, p, d, i)
                    if k < 2:
                        intro = f"Collection {letters[0]}{i + 1}. " + intro
                    if i >= 2:
                        left, right = right, left
                    for j, (text, expr) in enumerate(left):
                        first = (
                            intro
                            + [
                                f"First claim: {text}.",
                                f"One report says {text}.",
                                f"Statement I reads as follows. {cap(text)}.",
                            ][mode]
                        )

                        def body(q):
                            z = right[q][0]
                            return (
                                first
                                + [
                                    f" Second claim: {z}.",
                                    f" Another report says {z}.",
                                    f" Statement II reads as follows. {cap(z)}.",
                                ][mode]
                            )

                        foil = relation(expr, right[1 - j][1])
                        if relation(expr, right[j][1]) != "exact" or foil == "exact":
                            raise ValueError(block)
                        questions = [
                            (
                                "Must exactly one claim be true?",
                                "Could both claims have the same truth value?",
                            ),
                            (
                                "Is it guaranteed that one report is true and the other false?",
                                "Could both reports be true or both be false?",
                            ),
                            (
                                "In every possible case, do the two statements differ in truth value?",
                                "Is there any case where the two statements match in truth value?",
                            ),
                        ][mode]
                        for pol, q in zip((1, -1), questions):
                            rows.append(
                                Example(
                                    axis,
                                    n,
                                    family,
                                    block,
                                    pol,
                                    body(j),
                                    body(1 - j),
                                    q,
                                    first,
                                    foil,
                                )
                            )
    audit(rows, split)
    return rows


def cap(s):
    return s[:1].upper() + s[1:]


def audit(rows, split):
    if len(rows) != SIZES[split] or len(
        {t for r in rows for t in r.texts()}
    ) != 2 * len(rows):
        raise ValueError("Duplicate or missing scenarios")
    for i in range(0, len(rows), 4):
        block = rows[i : i + 4]
        if len({r.block for r in block}) != 1 or [r.polarity for r in block] != [
            1,
            -1,
            1,
            -1,
        ]:
            raise ValueError("Incomplete block")
        for sign in (1, -1):
            group = [r for r in block if r.polarity == sign]

            def words(key):
                import re

                return Counter(
                    w
                    for r in group
                    for w in re.findall(r"\w+", getattr(r, key).lower())
                )

            if words("positive") != words("negative"):
                raise ValueError("Unbalanced vocabulary")
