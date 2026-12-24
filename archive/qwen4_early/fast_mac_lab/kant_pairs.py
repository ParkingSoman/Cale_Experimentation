"""Operation contrasts. The question is identical within a pair, the answer reverses."""

from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kant_emergence_lab"))
from noncode_philosophy_corpus import (
    DOMAIN_SPECS,
    KANT_AXES,
    TRAIN_DOMAINS,
    HELDOUT_DOMAIN,
)

# New, binary domains reserved exclusively for evaluation. Each retry has new entities.
TEST_DOMAINS = (
    (("lamps", "lamp", "lit", "unlit"), ("locks", "lock", "locked", "unlocked")),
    (("tickets", "ticket", "valid", "void"), ("doors", "door", "open", "closed")),
    (("motors", "motor", "running", "stopped"), ("flags", "flag", "raised", "lowered")),
)
NAMES = (
    "Ada",
    "Bo",
    "Cal",
    "Di",
    "Eve",
    "Flo",
    "Gus",
    "Hal",
    "Ivy",
    "Jo",
    "Kit",
    "Lou",
    "Max",
    "Nell",
    "Omar",
    "Pia",
)


@dataclass(frozen=True)
class Pair:
    axis: str
    domain: str
    entity: int
    start: int
    polarity: int  # sign of the Yes-No margin expected for the positive operation
    positive: str
    negative: str
    question: str

    def texts(self):
        return [
            body + " " + self.question + " Answer Yes or No."
            for body in (self.positive, self.negative)
        ]


def domains(split, attempt):
    if split == "test":
        for name, noun, high, low in TEST_DOMAINS[attempt]:
            yield (
                name,
                high,
                low,
                [
                    (f"{a}'s {noun}", f"{b}'s {noun}")
                    for a, b in zip(NAMES[::2], NAMES[1::2])
                ],
            )
    elif split in ("train", "dev"):
        for name in TRAIN_DOMAINS if split == "train" else [HELDOUT_DOMAIN]:
            spec = DOMAIN_SPECS[name]
            yield (
                name,
                spec.pos_adj,
                spec.neg_adj,
                [(a, b) for a, b, _ in spec.entities],
            )
    else:
        raise ValueError(split)


def build(split, attempt=0):
    """Four cells per entity. Each operation occurs in both positions equally often."""
    pairs = []
    for domain, high, low, entities in domains(split, attempt):
        for i, (x, y) in enumerate(entities):
            if i % 2:
                x, y = y, x
            for start in (0, 1):
                a, b = (high, low) if start else (low, high)
                for polarity in (1, -1):

                    def add(axis, prefix, plus, minus, query):
                        pairs.append(
                            Pair(
                                KANT_AXES[axis],
                                domain,
                                i,
                                start,
                                polarity,
                                prefix + plus + ".",
                                prefix + minus + ".",
                                query,
                            )
                        )

                    def ordered(left, right):
                        return ", ".join(
                            (right, left) if (i // 2) % 2 else (left, right)
                        )

                    question = f"Is {x} now {a if polarity == 1 else b}?"
                    first, second = (x, y) if i % 2 else (y, x)
                    initial = (
                        f"Track {x}. Initially "
                        + ordered(f"{x} is {a}", f"{y} is {b}")
                        + ". "
                    )
                    keep, invert = (
                        ("preserve", "reverse")
                        if split == "test"
                        else ("keep", "flip")
                        if i % 4 < 2
                        else ("retain", "invert")
                    )
                    if attempt:
                        # Entity bit 2 selects vocabulary, independently of bit 1
                        # (clause order), bit 0 (roles), start state and answer.
                        words = {
                            "train": (("keep", "flip"), ("retain", "invert")),
                            "dev": (("keep", "invert"), ("retain", "flip")),
                            "test": (("preserve", "reverse"), ("maintain", "toggle")),
                        }
                        keep, invert = words[split][i // 4]
                    add(
                        0,
                        initial,
                        ordered(
                            f"{keep} the state of {x}", f"{invert} the state of {y}"
                        ),
                        ordered(
                            f"{invert} the state of {x}", f"{keep} the state of {y}"
                        ),
                        question,
                    )

                    # Both initially have a. The identity of the overwritten object changes.
                    change = (
                        "reset"
                        if split == "test"
                        else ("set" if i % 4 < 2 else "changed")
                    )
                    add(
                        1,
                        f"Track {x}. Both {first} and {second} are {a}. ",
                        f"Only {y} is {change} to {b}",
                        f"Only {x} is {change} to {b}",
                        question,
                    )

                    # Same rule and vocabulary. Only the match between trigger and premise varies.
                    u, v = ("red", "blue") if i % 4 < 2 else ("green", "gold")
                    # Cross the training colour cue on half the held-out entities.
                    # Each colour appears equally often as a match and a mismatch.
                    if (split == "test" or attempt) and i % 2:
                        u, v = v, u
                    if attempt and split == "test":
                        # Fresh triggers too, so a fixed colour association cannot pass.
                        u, v = (
                            {
                                "red": "pink",
                                "blue": "black",
                                "green": "white",
                                "gold": "gray",
                            }[c]
                            for c in (u, v)
                        )
                    rule = f"When the signal is {u}, {x} becomes {a}. Otherwise it becomes {b}. "
                    add(
                        2,
                        rule,
                        f"The signal is {u}, the spare is {v}",
                        f"The signal is {v}, the spare is {u}",
                        question,
                    )

                    add(
                        3,
                        f"Check {x} at noon. Record A lists {x} as {a} and {y} as {b}. Record B lists ",
                        ordered(f"{x} as {b}", f"{y} as {a}"),
                        ordered(f"{x} as {a}", f"{y} as {b}"),
                        "Do the records conflict?"
                        if polarity == 1
                        else "Do the records agree?",
                    )
    return sorted(pairs, key=lambda p: KANT_AXES.index(p.axis))


def unrelated():
    """Unrelated copy, arithmetic, ordering and spelling probes, 16 of each."""
    items = []
    for i in range(16):
        yes = i % 2 == 0
        items.extend(
            [
                (
                    f"The label reads K{i + 10}. Does it read K{i + 10 + int(not yes)}?",
                    yes,
                ),
                (f"Does {i + 2} plus 3 equal {i + 5 + int(not yes)}?", yes),
                (f"Is {i + 5} larger than {i + 5 + (-2 if yes else 2)}?", yes),
                (
                    f"Does the name {NAMES[i]} start with {NAMES[i if yes else i - 1][0]}?",
                    yes,
                ),
            ]
        )
    return [(q + " Answer Yes or No.", y) for q, y in items]
