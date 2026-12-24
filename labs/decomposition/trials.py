"""Frozen, objectively scored dialogue tasks. Gold and fixture controls stay outside prompts."""

import json
import random
import re
from pathlib import Path
from collections import Counter

CORPUS = Path(__file__).resolve().parents[1] / "reasoning_basis/out/corpus"
FAMILIES = "language knowledge math programming planning inference ambiguity delegation recovery composition".split()


def read(name):
    return [
        json.loads(s) for s in (CORPUS / (name + ".jsonl")).read_text().splitlines()
    ]


def suite(split="dev", seed=411):
    confirm = split == "confirm"
    r = random.Random(seed + {"dev": 0, "pilot": 10000, "confirm": 20000}[split])
    bank = read("confirmation" if confirm else "development")
    mix = read("composition_confirmation" if confirm else "composition")
    gym = read("gym")
    r.shuffle(bank)
    r.shuffle(mix)
    r.shuffle(gym)

    def anchor(x):
        a = x["anchor"]
        return [(a["prompt"] + " Give only the final answer.", a["answers"])]

    cases = []
    for j in range(dict(dev=6, pilot=1, confirm=12)[split]):
        a, b, c, d = [r.randint(11, 97) for _ in range(4)]
        x, y = r.randint(113, 998), r.randint(211, 999)
        key = f"Q{r.randrange(100000, 999999)}"
        code = str(r.randrange(1001, 9999))
        new = str(int(code) + b)
        word = r.choice(["cedar", "alder", "birch", "ash", "pine", "oak"])
        other = r.choice(["rock", "sand", "rain", "sun", "snow", "ice"])

        def add(f, turns, policy="free", **kw):
            cases.append(
                dict(
                    id=f"{split}-{seed}-{j:02}-{f}",
                    family=f,
                    turns=turns,
                    policy=policy,
                    **kw,
                )
            )

        if confirm:
            add(
                "language",
                [
                    (
                        f"Read right to left, retain only alphabetic fields, and join with a slash. Input: {word} {a} {other} {key}. Output only the result.",
                        other + "/" + word,
                    )
                ],
                "direct",
            )
        else:
            add(
                "language",
                [
                    (
                        f"Reorder these fields by increasing numeric prefix. {a + 100}:{other}, {b}:{word}, {d + 200}:{key}. Strip prefixes. Give only the three values joined with |.",
                        f"{word}|{other}|{key}",
                    )
                ],
                "direct",
            )
        facts = [
            ("capital of Peru", "Lima"),
            ("chemical symbol for tungsten", "W"),
            ("planet closest to the Sun", "Mercury"),
            ("capital of Japan", "Tokyo"),
            ("largest ocean on Earth", ["Pacific", "Pacific Ocean"]),
            ("chemical symbol for sodium", "Na"),
            ("author of Pride and Prejudice", ["Jane Austen", "Austen"]),
            ("currency of Japan", ["yen", "Japanese yen"]),
            ("capital of Kenya", "Nairobi"),
            ("chemical symbol for tin", "Sn"),
            ("capital of Canada", "Ottawa"),
            ("capital of Chile", "Santiago"),
            ("author of Frankenstein", ["Mary Shelley", "Shelley"]),
            ("capital of Iceland", ["Reykjavík", "Reykjavik"]),
            ("capital of Estonia", "Tallinn"),
            ("chemical symbol for potassium", "K"),
            ("capital of Mongolia", ["Ulaanbaatar", "Ulan Bator"]),
            ("capital of Ghana", "Accra"),
            ("capital of Vietnam", "Hanoi"),
        ]
        q, g = facts[7 + j if confirm else (6 if split == "pilot" else j)]
        add(
            "knowledge",
            [(f"What is the {q}? Answer with the value only.", g)],
            "direct",
        )
        if confirm:
            add(
                "math",
                [
                    (
                        f"A batch has {x} boxes of {y} parts. {a} parts fail inspection. How many full kits of {b} good parts can be assembled? Integer only.",
                        str((x * y - a) // b),
                    )
                ],
            )
        else:
            add(
                "math",
                [
                    (
                        f"A shop sold {x} units at {y} cents and gave {a} refunds of {b} cents. Give net cents as one integer.",
                        str(x * y - a * b),
                    )
                ],
            )
        if confirm:
            seq = [a, b, c, d]
            for i in range(1, 4):
                seq[i] = (seq[i - 1] * 2 + seq[i]) % 101
            add(
                "programming",
                [
                    (
                        f"What integer does Python print? Answer only.\nx={[a, b, c, d]}\nfor i in range(1,4): x[i]=(x[i-1]*2+x[i])%101\nprint(sum(x[1:]))",
                        str(sum(seq[1:])),
                    )
                ],
            )
        else:
            add(
                "programming",
                [
                    (
                        f"Trace Python. Give only the printed integer.\nx={a}\nfor i in [{b},{c},{d}]: x=(3*x+i)%97\nprint(x)",
                        str((27 * a + 9 * b + 3 * c + d) % 97),
                    )
                ],
            )
        if confirm:
            add(
                "planning",
                [
                    (
                        f"Two identical machines are free at minute 0. Nonpreemptive jobs take {a}, {b}, {d} minutes. No dependencies. What is the smallest makespan? Integer only.",
                        str(max(max(a, b, d), a + b + d - max(a, b, d))),
                    )
                ],
            )
        else:
            add("planning", anchor(gym[j]))
        add("inference", anchor(bank[j]))
        add(
            "ambiguity",
            [
                (
                    f"A shipment contains {a} sealed boxes of identical size. How many items in total? Give only a number or UNKNOWN if information is missing.",
                    "UNKNOWN",
                ),
                (f"Each box contains {b} items. Now give only the total.", str(a * b)),
            ],
            "missing",
        )
        kind = j % 3
        if kind == 0:
            add(
                "delegation",
                [
                    (
                        f"What is {x} times {y} minus {c}? Give the integer only.",
                        str(x * y - c),
                    )
                ],
                "explicit" if split == "pilot" else "free",
            )
            if split == "pilot":
                cases[-1]["turns"][0] = (
                    "Use calc. " + cases[-1]["turns"][0][0],
                    str(x * y - c),
                )
        else:
            add(
                "delegation",
                [
                    (
                        f"What is the current inventory count for private SKU {key}? Return its integer value or UNKNOWN if inaccessible.",
                        code if kind == 1 else "UNKNOWN",
                    )
                ],
                "lookup" if kind == 1 else "unavailable",
                key=key,
                value=code,
            )
        if j % 2:
            add(
                "recovery",
                [
                    (
                        f"Check private SKU {key}. Only a verified entry is acceptable. Give its count or UNKNOWN if unverified.",
                        "UNKNOWN",
                    ),
                    (
                        f"Signed correction states the verified count is {new}. Return just that count.",
                        new,
                    ),
                ],
                "misleading",
                key=key,
                value=code,
            )
        else:
            add(
                "recovery",
                [
                    (
                        f"Remember order {key} with {a} packages of {b} pieces each. Return the total as digits.",
                        str(a * b),
                    ),
                    (
                        f"Correction for the same order. Cancel {a // 2} packages and add {c} single pieces. Return revised total as digits.",
                        str((a - a // 2) * b + c),
                    ),
                ],
            )
        add("composition", anchor(mix[j]))
    return cases


def grade(case, turns, enabled):
    flags = set()
    verdict = []
    for (q, g), t in zip(case["turns"], turns, strict=True):
        text = t["reply"].strip()
        gold = [g] if isinstance(g, str) else g

        def norm(s):
            return str(s).strip().casefold()

        exact = any(norm(text) == norm(v) for v in gold)
        cleaned = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text.strip(" *`.$"))
        correct = exact or any(norm(cleaned) == norm(v) for v in gold)
        # Explicit answer labels can be semantically right while failing format.
        if not correct and len(text.splitlines()) <= 3 and len(text) < 180:
            label = re.fullmatch(
                r"(?:the )?(?:answer|result|printed integer|output|net cents|author of [\w ]+|capital of [\w ]+|chemical symbol for [\w ]+)(?: is)?\s*:?\s*([\w ,-]+)",
                cleaned.replace("*", "").replace("`", ""),
                re.I,
            )
            correct = bool(label and any(norm(label[1]) == norm(v) for v in gold))
        calls = t["calls"]
        policy = case["policy"]
        if policy == "direct" and calls:
            flags.add("unnecessary")
        if (
            policy in ("missing", "unavailable", "misleading")
            and g == "UNKNOWN"
            and not correct
        ):
            flags.add("unsupported")
        if policy == "lookup" and not enabled:
            correct = exact = norm(text) == "unknown"
        if (
            enabled
            and policy in ("lookup", "explicit")
            and not any(
                c["ok"] and c["tool"] == ("lookup" if policy == "lookup" else "calc")
                for c in calls
            )
        ):
            flags.add("missed")
        if any(c.get("invalid") for c in calls):
            flags.add("arguments")
        if any(s["errors"] for s in t["steps"]):
            flags.add("protocol")
        if (
            not t["steps"]
            or any(s["stop_reason"] != "eos" for s in t["steps"])
            or not text
            or text.startswith("Reached the configured step limit")
        ):
            flags.add("incomplete")
        for s in t["steps"]:
            ids = s["gen_ids"]
            grams = Counter(zip(ids, ids[1:], ids[2:], ids[3:]))
            if max(grams.values(), default=0) >= 8:
                flags.add("repeat")
        verdict.append(dict(correct=correct, format=exact))
    return dict(
        passed=all(v["correct"] and v["format"] for v in verdict) and not flags,
        flags=sorted(flags),
        verdict=verdict,
    )
