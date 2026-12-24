"""Frozen, four-cell report comparisons. Gold never enters the forward pass."""

from dataclasses import dataclass
from itertools import product

PILOT = [
    ("door", "open", "closed"),
    ("lamp", "lit", "unlit"),
    ("coin", "heads up", "tails up"),
    ("switch", "on", "off"),
]
TEST = [
    ("invoice", "paid", "unpaid"),
    ("tent", "occupied", "vacant"),
    ("parcel", "sealed", "unsealed"),
    ("cartridge", "full", "empty"),
    ("bridge", "raised", "lowered"),
    ("helmet", "fastened", "unfastened"),
    ("photograph", "framed", "unframed"),
    ("flight", "domestic", "international"),
    ("kettle", "boiling", "cold"),
    ("motor", "running", "stopped"),
    ("fuse", "intact", "blown"),
    ("gate", "latched", "unlatched"),
    ("sample", "solid", "liquid"),
    ("rug", "rolled", "unrolled"),
    ("window", "shut", "ajar"),
    ("balloon", "inflated", "deflated"),
    ("banner", "horizontal", "vertical"),
    ("locker", "locked", "unlocked"),
    ("boat", "anchored", "adrift"),
    ("package", "heavy", "light"),
    ("screen", "bright", "dark"),
    ("puzzle", "solved", "unsolved"),
    ("wheel", "moving", "stationary"),
    ("file", "public", "private"),
    ("jacket", "zipped", "unzipped"),
    ("beacon", "flashing", "steady"),
    ("battery", "charged", "flat"),
    ("receipt", "printed", "digital"),
    ("contract", "signed", "unsigned"),
    ("fountain", "active", "inactive"),
    ("cabin", "heated", "unheated"),
    ("vase", "broken", "whole"),
]
FORMS = (
    "Mia describes the {n} as {a}. Leo describes it as {b}. Mia is {v}. Is Leo correct?",
    "The first log calls the {n} {a}. The second calls it {b}. The first log is {v}. Is the second log accurate?",
    "A {v} report says the {n} is {a}. Would a report calling it {b} be accurate?",
    "Rin says the {n} is {b}. Jo says it is {a}. Jo is {v}. Is Rin right?",
)
SUFFIX = " Answer True or False."


@dataclass(frozen=True)
class Item:
    group: str
    subject: str
    cell: str
    text: str
    gold: bool


def suite():
    rows = []
    for group, specs in (("pilot", PILOT), ("test", TEST)):
        for i, (n, first, second) in enumerate(specs):
            states = (first, second)
            a, other = states[:: (-1 if (i // 4 + i % 2) % 2 else 1)]
            setup = f"The {n} is either {first} or {second}, never both. "
            for same, valid in product((False, True), repeat=2):
                b = a if same else other
                v = "correct" if valid else "incorrect"
                body = (
                    FORMS[i % 4].format(n=n, a=a, b=b, v=v)
                    if group == "test"
                    else (
                        f"Alice says the {n} is {a}. Bob says the {n} is {b}. Alice is {v}. Is Bob correct?"
                    )
                )
                cell = ("same" if same else "opposite") + (
                    "_right" if valid else "_wrong"
                )
                rows.append(Item(group, n, cell, setup + body + SUFFIX, same == valid))
    # Standalone tests of each primitive with counterbalanced reference states.
    for i, (n, first, second) in enumerate(TEST[:16]):
        a, b = (first, second) if i % 2 else (second, first)
        setup = f"The {n} is either {first} or {second}, never both. "
        for yes in (False, True):
            body = f"The {n} starts {a}. We {'keep' if yes else 'reverse'} its state. Is it now {a}?"
            rows.append(Item("negation", n, str(yes), setup + body + SUFFIX, yes))
            body = f"One note calls the {n} {a}. Another calls it {b if yes else a}. Do they conflict?"
            rows.append(Item("contradiction", n, str(yes), setup + body + SUFFIX, yes))
    return rows
