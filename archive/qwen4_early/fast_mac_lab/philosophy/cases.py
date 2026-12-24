"""Original contrastive problems inspired by Kant's examples, not quotations."""

from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kant_pairs import KANT_AXES, Pair

# Two entities, a state change, and a sufficient cause. Each domain supports all four operations.
CARDS = {
    "substances": [
        ("wax", "resin", "solid", "liquid", "melting"),
        ("oak log", "pine log", "intact", "charred", "burning"),
        ("copper wire", "iron wire", "straight", "bent", "bending"),
        ("lump of clay", "tablet", "soft", "hard", "firing"),
    ],
    "motion": [
        ("barge", "raft", "upstream", "downstream", "a tow downriver"),
        ("brass weight", "stone weight", "raised", "lowered", "lowering the pulley"),
        ("wheel", "spindle", "still", "spinning", "engaging the drive"),
        ("carriage", "wagon", "outside", "inside", "entering the shed"),
    ],
    "learning": [
        (
            "pupil's proof",
            "tutor's proof",
            "incomplete",
            "complete",
            "adding the missing step",
        ),
        ("map", "atlas", "inaccurate", "accurate", "correcting the last error"),
        ("scroll", "book", "unread", "read", "a complete reading"),
        ("portrait", "sketch", "unsigned", "signed", "adding a signature"),
    ],
    "civic": [
        ("petition", "appeal", "pending", "granted", "official approval"),
        ("decree", "statute", "valid", "void", "annulment"),
        ("case", "inquiry", "open", "closed", "formal closure"),
        ("treaty", "pact", "secret", "public", "publication"),
    ],
    "workshop": [
        ("cushion", "mattress", "flat", "dented", "a heavy ball pressing down"),
        ("pane", "mirror", "clear", "foggy", "condensation"),
        ("tile", "brick", "cool", "warm", "heating in sunlight"),
        ("rope", "cord", "slack", "taut", "tightening the winch"),
    ],
    "garden": [
        ("bud", "blossom", "closed", "open", "blooming"),
        ("seed", "kernel", "dormant", "sprouting", "germination"),
        ("leaf", "frond", "green", "yellow", "loss of green pigment"),
        ("root", "stem", "dry", "wet", "soaking in water"),
    ],
    "music": [
        ("drum", "bell", "silent", "sounding", "a forceful strike"),
        ("harp", "lute", "untuned", "tuned", "careful tuning"),
        ("score", "hymn", "unpublished", "published", "official release"),
        ("song", "chant", "unfinished", "finished", "adding the final verse"),
    ],
}
SPLITS = dict(train=list(CARDS)[:4], dev=["workshop"], test=["garden", "music"])
FAMILIES = (
    ("testimony", "predicate_scope", "retraction", "inference"),
    ("alteration", "provenance", "transfer", "lineage"),
    ("sufficiency", "converse", "regularity", "intervention"),
    ("time", "subject", "quantifier", "exclusion"),
)
PILOT = [0, 1, 30, 31, 10, 11, 20, 21]


@dataclass(frozen=True)
class Example(Pair):
    family: str
    source: str


def scenario(axis, f, card, bit, split):
    x, y, a, b, c = card
    # bit varies the initial predicate or role. No label affects the question.
    u, v = (a, b) if bit == 0 else (b, a)
    t, s = ("dawn", "dusk") if bit == 0 else ("dusk", "dawn")
    x, y = ("the " + x, "the " + y)
    if axis == 0:
        claim = f"{x} is {u}"
        if f == 0:
            left, right = (
                ("endorses", "rejects")
                if split != "test"
                else ("upholds", "repudiates")
            )
            prefix = f"A witness considers the claim that {claim}. The witness "
            ends = [f"{w} it" for w in (left, right)]
            q = (
                "Does the witness affirm that claim?",
                "Does the witness deny that claim?",
            )
        elif f == 1:
            prefix = f"The predicate under discussion is being {u}. Of {x}, the judge says it "
            ends = [f"is {u}", f"is not {u}"]
            q = (
                "Is the predicate attributed to the subject?",
                "Is the predicate denied from the subject?",
            )
        elif f == 2:
            prefix = f"The first account says {claim}. A second denies it. Only one stands. The editor retracts the "
            ends = ["second account", "first account"]
            q = (
                f"Does the surviving account say {claim}?",
                f"Does it deny that {claim}?",
            )
        else:
            prefix = f"Let the proposition be that {claim}. A logician denies "
            ends = ["its negation", "the proposition"]
            q = (
                "Has the logician affirmed the proposition?",
                "Has the logician negated the proposition?",
            )
    elif axis == 1:
        # The final property always differs. The bearer can survive or be replaced.
        x, y = (x, y) if not bit else (y, x)
        if f == 0:
            prefix = f"At first {x} was {a}. The item here is now {b}. It is "
            ends = [
                "the original after an alteration",
                "a replacement after the original was removed",
            ]
            q = (
                "Did one individual undergo the change?",
                "Was the earlier individual replaced?",
            )
        elif f == 1:
            prefix = f"A red seal marked {x}, a blue one marked {y}. Seals cannot be moved. After both became {b}, the item on display bears the "
            ends = ["red seal", "blue seal"]
            if bit:
                prefix = (
                    prefix.replace("red", "gold")
                    .replace("blue", "red")
                    .replace("gold", "blue")
                )
                ends.reverse()
            q = (f"Is the exhibit still {x}?", f"Is the exhibit instead {y}?")
        elif f == 2:
            prefix = f"Mira received {x} and Sol received {y}. After both items changed, they "
            ends = ["kept their respective items", "exchanged their items"]
            q = (
                "Does Mira still have her initial item?",
                "Did Mira end up with Sol's initial item?",
            )
        else:
            prefix = f"Follow {x} from its {a} stage. It went to the east room, while {y} went west. Nothing moved again. The final sample came from the "
            ends = ["east room", "west room"]
            if bit:
                prefix = (
                    prefix.replace("east", "north")
                    .replace("west", "east")
                    .replace("north", "west")
                )
                ends.reverse()
            q = (
                "Is this the individual we were following?",
                "Is this the other individual?",
            )
    elif axis == 2:
        light, other = ("white", "black") if not bit else ("black", "white")
        if f == 0:
            prefix = f"By a fixed law a {light} flash makes {x} {b}. No other rule is given. The flash is "
            ends = [light, other]
            q = (
                f"Must {x} be {b} by this law?",
                "Could the stated rule leave the outcome undecided?",
            )
        elif f == 1:
            prefix = f"The only given implication runs from {c} to {x} becoming {b}. "
            ends = [f"We observe {c}", f"We observe that {x} became {b}"]
            q = (
                "Does the other event follow by necessity?",
                "Is the other event still logically uncertain?",
            )
            if bit:
                prefix = f"Nothing says the reverse. Whenever there is {c}, {x} becomes {b}. "
        elif f == 2:
            prefix = f"Every recorded instance of {c} preceded {x} becoming {b}. The relation is given as "
            ends = ["a sufficient causal law", "a sequence of past observations alone"]
            if bit:
                ends = [
                    "a rule guaranteeing the effect",
                    "a repeated coincidence with no rule stated",
                ]
            q = (
                "Does the premise guarantee the effect on the next occurrence?",
                "Could the next occurrence lack that effect under these premises?",
            )
        else:
            prefix = f"One of two levers causes {c}, making {x} {b}. The {light} lever does it and the {other} one is disconnected. We pull only the "
            ends = [light + " lever", other + " lever"]
            q = (
                "Did this intervention trigger the effect?",
                "Was this intervention ineffective?",
            )
    else:
        if f == 0:
            prefix = (
                f"One report says {x} was {u} at {t}. Another says it was not {u} at "
            )
            ends = [t, s]
            q = ("Must the reports conflict?", "Could both reports be true?")
        elif f == 1:
            x, y = (x, y) if not bit else (y, x)
            prefix = f"At noon {x} is {u}. At that same instant, the object said not to be {u} is "
            ends = [x, y]
            q = (
                "Do these claims contradict one another?",
                "Are these claims compatible?",
            )
        elif f == 2:
            prefix = f"Every item in the collection is {u}. Yet {x} is not {u}. It is "
            ends = ["a member of that collection", "outside that collection"]
            q = (
                "Is there a logical inconsistency?",
                "Can all the statements hold together?",
            )
        else:
            prefix = f"A rule forbids an item from being both {u} and {v} at once. Now {x} is {u}. A note says that at this instant it is also "
            ends = [v, u]
            q = ("Does the note violate the rule?", "Does the note fit the rule?")
    # Reverse the relation to the pivotal phrase, keeping its vocabulary balanced.
    if bit and (axis, f) in {(0, 0), (0, 2), (0, 3), (1, 0), (1, 2), (3, 2)}:
        if (axis, f) == (0, 0):
            prefix = f"The claim is that {claim}. The witness considers its exact opposite and "
        elif (axis, f) == (0, 2):
            prefix = f"One account denies that {claim}. A second affirms it. Only one stands. The editor retracts the "
        elif (axis, f) == (0, 3):
            prefix = f"Let the proposition be that {claim}. A logician asserts "
        elif (axis, f) == (1, 0):
            prefix = f"At first {x} was {a}. The item here is now {b}. Two histories are possible. The one explicitly ruled out is that it is "
        elif (axis, f) == (1, 2):
            prefix = f"Mira received {x} and Sol received {y}. Immediately they traded. After the items changed, they "
        else:
            prefix = (
                f"Every item outside the collection is {u}. Yet {x} is not {u}. It is "
            )
        ends.reverse()
    if split == "test":
        # New voices and ensuing questions; neither appears in extraction.
        prefix = ("Deposition. " if not bit else "Field notes. ") + prefix
        q = [f"According to the passage, {z[0].lower() + z[1:]}" for z in q]
        # Different verbal realizations and questions across domains.
        variants = [
            [
                ("The witness", "The examiner"),
                ("the judge says", "a critic reports"),
                ("account", "statement"),
                ("logician", "reasoner"),
            ],
            [
                ("original", "original specimen"),
                ("seal", "ribbon"),
                ("Mira", "Nell"),
                ("Sol", "Kai"),
                ("room", "wing"),
            ],
            [
                ("flash", "signal"),
                ("observe", "witness"),
                ("law", "principle"),
                ("lever", "switch"),
            ],
            [
                ("report", "record"),
                ("noon", "midnight"),
                ("collection", "set"),
                ("rule", "constraint"),
            ],
        ]
        for old, new in variants[axis]:
            prefix = prefix.replace(old, new)
            ends = [z.replace(old, new) for z in ends]
            q = [z.replace(old, new) for z in q]
    return [prefix + end + "." for end in ends], q


def make(axis, split):
    k = KANT_AXES.index(axis)
    ps = []
    for domain in SPLITS[split]:
        for f in range(4):
            for i, card in enumerate(CARDS[domain]):
                # Hold the physical example fixed between the two counterfactuals.
                bodies, qs = scenario(k, f, card, (i + f) % 2, split)
                for pol, q in zip([1, -1], qs):
                    ps.append(
                        Example(
                            axis,
                            domain,
                            i,
                            (i + f) % 2,
                            pol,
                            *bodies,
                            q,
                            FAMILIES[k][f],
                            [
                                "A72/B97",
                                "A182/B224",
                                "A189/B232 and Prolegomena 29",
                                "A150/B189",
                            ][k],
                        )
                    )
    return ps
