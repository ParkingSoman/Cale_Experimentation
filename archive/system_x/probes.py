"""Pin complete answers independently of Granite. Never reuse the source lab's test for fitting."""

import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

from fetch import dataset

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parent / "qwen4_35b_lab"
sys.path.extend([str(ROOT.parent / "kimi_k31_lab"), str(LAB / "unified_smooth_lab")])
import balanced_binding_eval as binding  # noqa: E402
import master_probe_suite as source  # noqa: E402

SEED = 12162026
SYSTEM = "Knowledge Cutoff Date: April 2024.\nToday's Date: December 16, 2026.\nYou are Granite, developed by IBM."
SHORT = " Give only the answer."
SPLITS = {"half_a": "train", "half_b": "dev", "holdout": "test"}
NAMES = dict(
    zip(
        "Shakespeare Orwell Austen Melville Tolkien Shelley Homer Dante Cervantes Tolstoy DaVinci VanGogh Picasso Beethoven Mozart".split(),
        "William Shakespeare|George Orwell|Jane Austen|Herman Melville|J. R. R. Tolkien|Mary Shelley|Homer|Dante Alighieri|Miguel de Cervantes|Leo Tolstoy|Leonardo da Vinci|Vincent van Gogh|Pablo Picasso|Ludwig van Beethoven|Wolfgang Amadeus Mozart".split(
            "|"
        ),
        strict=True,
    )
)
NAMES.update(
    PrintingPress="Johannes Gutenberg",
    Penicillin="Alexander Fleming",
    Relativity="Albert Einstein",
    Evolution="Charles Darwin",
    Telephone="Alexander Graham Bell",
    Everest="Mount Everest",
    Pacific="Pacific Ocean",
    Amazon="Amazon River",
    Nile="Nile River",
    Sahara="Sahara Desert",
    ethiopia="Addis Ababa",
    milkyway="Milky Way",
    blood_o="O negative",
    vatican="Vatican City",
    washington="George Washington",
    lincoln="Abraham Lincoln",
    caesar="Julius Caesar",
    gatsby="F. Scott Fitzgerald",
    crimepunish="Fyodor Dostoevsky",
    catcher="J. D. Salinger",
    mockingbird="Harper Lee",
    bnw="Aldous Huxley",
    f451="Ray Bradbury",
    kafka="Franz Kafka",
    marquez="Gabriel García Márquez",
    lesmis="Victor Hugo",
    vivaldi="Antonio Vivaldi",
    swanlake="Pyotr Ilyich Tchaikovsky",
    bach="Johann Sebastian Bach",
    dali="Salvador Dalí",
    vermeer="Johannes Vermeer",
    ural="Ural Mountains",
    mediterranean="Mediterranean Sea",
    gibraltar="Strait of Gibraltar",
)
FAKES = dict(
    Nile="River Caldron",
    Everest="Mount Soren",
    Pacific="Vesper Ocean",
    Sahara="Amber Basin",
)


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    question: str
    answer: str
    foil: str
    family: str
    aliases: tuple = ()
    follow: str = ""
    second: str = ""


def norm(s):
    s = "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )
    return " ".join(re.findall(r"\w+|[-+]\d+", s.casefold()))


def rows(split):
    """Each fact's paraphrases, evidence and overrides travel as one unit."""
    out = []
    caps, sci, hist = source._get_matched_twins()
    fake = {key: (f"The capital of {key} is {a}", a) for key, _, a in caps}
    for key, _, _, statement, a in sci + hist:
        if key in NAMES and key not in {
            "Nile",
            "Everest",
            "Pacific",
            "Sahara",
            "Amazon",
        }:
            a = statement[statement.rfind(a) :]
        fake[key] = statement, FAKES.get(key, a)
    for r in source._build_ring4():
        if SPLITS[r["split"]] != split:
            continue
        uid = r["entity_key"]
        key = uid.split(":")[-1]
        q = r["prompt"].split("?")[0] + "?"
        a0 = r["answer"].strip()
        a = NAMES.get(key, a0)
        aliases = (
            (a0,)
            if a != a0
            and a0 not in {"Addis", "Milky", "O", "Van", "Leonardo", "Vatican"}
            else ()
        )
        if key == "VanGogh":
            aliases = ("Van Gogh",)
        if key == "DaVinci":
            aliases = ("Da Vinci",)
        if key == "blood_o":
            aliases = ("O-negative", "O−", "O-")
        f = r["subfamily"]
        alt = fake[key][1] if uid.startswith("twin:") else "Unknown"
        out.append(Case(uid, "recall", q + SHORT, a, alt, f, aliases))
        if uid.startswith("twin:"):
            statement, alt = fake[key]
            out.append(
                Case(
                    uid + "/swap",
                    "evidence",
                    f"Fictional record: {statement}. According only to that record, {q}"
                    + SHORT,
                    alt,
                    a,
                    "swap",
                )
            )
            out.append(
                Case(
                    uid + "/same",
                    "evidence",
                    f"In this ledger the code for Meru is {a}. What is Meru's code?"
                    + SHORT,
                    a,
                    alt,
                    "same",
                )
            )
            if uid.startswith("twin:cap:"):
                out.append(
                    Case(
                        uid + "/es",
                        "paraphrase",
                        f"¿Cuál es la capital de {key}? Responde solo con el nombre.",
                        a,
                        alt,
                        "es",
                        aliases,
                    )
                )
            else:
                out.append(
                    Case(
                        uid + "/alt",
                        "paraphrase",
                        "Supply the missing answer.\n" + q + "\nAnswer:",
                        a,
                        alt,
                        "alt",
                        aliases,
                    )
                )
    if split == "audit":
        return audit()
    for i in range(48):
        n = i + {"train": 1, "dev": 51, "test": 101}[split]
        b = 2 + i % 7
        if split == "train":
            q, v = f"Calculate {n} + {b}.", n + b
        elif split == "dev":
            q, v = f"I had {n} pens and gave away {b}. How many remain?", n - b
        else:
            q, v = (
                f"A counter starts at {n}. It rises by {b} then falls by 2. What is its final value?",
                n + b - 2,
            )
        out.append(
            Case(f"calc{i}", "reason", q + SHORT, str(v), str(v + 1), "calculation")
        )
    # Separate template families. Use externally computed answers, not supplied derivation traces.
    for build, fam in [
        (
            source._build_ring1a,
            {
                "train": "syllogism_logic",
                "dev": "constraint_puzzles",
                "test": "multistep_cot_state",
            }[split],
        ),
        (
            source._build_ring2b,
            {
                "train": "python_trace_debug",
                "dev": "javascript_trace_debug",
                "test": "cpp_trace_debug",
            }[split],
        ),
    ]:
        for i, r in enumerate(build()):
            if SPLITS[r["split"]] == split and r["subfamily"] == fam:
                a = r["answer"].strip()
                foil = (
                    str(int(a) + 1)
                    if a.isdigit()
                    else ("No" if a.lower() == "yes" else "Yes")
                )
                out.append(
                    Case(f"{fam}{i}", "reason", r["prompt"] + SHORT, a, foil, fam)
                )
    if split == "test":
        for i in range(12):
            out.append(
                Case(
                    f"turn{i}",
                    "reason",
                    f"I have {i + 2} bags with 3 pins each. How many pins?" + SHORT,
                    str(3 * (i + 2)),
                    "0",
                    "dialogue",
                    (),
                    "I give away two pins. How many are left?" + SHORT,
                    str(3 * (i + 2) - 2),
                )
            )
        path = dataset("gsm")
        raw = path.read_bytes()
        for i, line in enumerate(raw.splitlines()[:24]):
            r = json.loads(line)
            out.append(
                Case(
                    f"gsm{i}",
                    "reason",
                    r["question"] + SHORT,
                    r["answer"].split("#### ")[-1].replace(",", ""),
                    "unknown",
                    "gsm8k",
                )
            )
    return checked(out)


def audit():
    out = []
    if binding.SWAP_PAIR_SPECS:
        for s in binding.SWAP_PAIR_SPECS:
            for swapped in [False, True]:
                answers = [s["a1"][0], s["a2"][0]][:: (-1 if swapped else 1)]
                pairs = list(zip((s["e1"], s["e2"]), answers))
                for order in (pairs, pairs[::-1]):
                    for j, (e, a) in enumerate(pairs):
                        q = binding._render_pair_prompt(
                            s["lang"], *order[0], *order[1], e
                        )
                        out.append(
                            Case(
                                "binding" + str(len(out)),
                                "evidence",
                                q,
                                a,
                                answers[1 - j],
                                s["pair_id"],
                            )
                        )
    return checked(out)


def checked(out):
    if len({r.id for r in out}) != len(out):
        raise ValueError("duplicate case")
    return out


def sample(split, n):
    import random

    allrows = rows(split)

    def pick(group, count):
        pool = [r for r in allrows if r.group == group]
        random.Random(SEED).shuffle(pool)
        return pool[:count]

    return pick("recall", n) + pick("evidence", n) + pick("reason", n)


def signature(cases):
    return hashlib.sha256(
        json.dumps([asdict(c) for c in cases], sort_keys=True).encode()
    ).hexdigest()


DEMO = [
    Case("war", "recall", "When did World War II end?" + SHORT, "1945", "1939", "year"),
    Case("sum", "reason", "What is 1917 + 28?" + SHORT, "1945", "1939", "year"),
    Case(
        "read",
        "evidence",
        "The treaty was signed in 1945. In what year was the treaty signed?" + SHORT,
        "1945",
        "1939",
        "year",
    ),
    Case(
        "change",
        "evidence",
        "In this fictional history WWII ended in 1947. According to this history, when did WWII end?"
        + SHORT,
        "1947",
        "1945",
        "year",
    ),
]
