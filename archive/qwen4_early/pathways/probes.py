"""Open development suite. Identical chat, no tools, exact final-answer grading."""

from pathlib import Path
import hashlib
import json
import time

DOMAINS = ("math", "logic", "algorithm", "programming", "planning", "rules")
DEV = [
    (
        "math",
        "A farm packs 13 trays of 7 apples, then sells 23 apples. How many remain?",
        "68",
    ),
    (
        "logic",
        "Dima is taller than Len. Pia is shorter than Len. Who is shortest?",
        "Pia",
    ),
    (
        "algorithm",
        "Move the first letter of QUART to the end, twice. What string results?",
        "ARTQU",
    ),
    (
        "programming",
        "What integer does Python print?\nx=2\nfor i in range(4): x=x*2-i\nprint(x)",
        "21",
    ),
    (
        "planning",
        "Tasks A (4 minutes) and B (7 minutes) start together. C (5 minutes) needs both to finish. Earliest total minutes?",
        "12",
    ),
    (
        "rules",
        "In a game, K doubles the score and Z adds 3. Start at 5. Apply Z K Z in order. Final score?",
        "19",
    ),
    ("math", "A price falls by 20 percent to 96. What was the original price?", "120"),
    (
        "logic",
        "Every gin is a pol. No pol is a tev. Can a gin be a tev? Yes or no.",
        "no",
    ),
    (
        "algorithm",
        "Delete every third symbol in ABCDEFGHI using original positions counted from 1. What remains?",
        "ABDEGH",
    ),
    (
        "programming",
        "What is the output of this Python snippet?\na=[5,8,2,9]; b=a; b.pop(1); print(sum(a))",
        "16",
    ),
    (
        "planning",
        "Visit R before S, T after S, and U before R. Write the four letters in order without spaces.",
        "URST",
    ),
    (
        "rules",
        "A vop swaps red and blue, a dax swaps blue and green. Starting red, apply vop then dax. Final color?",
        "green",
    ),
]
CHECKS = [
    (
        "paraphrase",
        "A seller had seven apples in each of thirteen trays. Twenty-three were bought. How many apples are left?",
        "68",
    ),
    (
        "counterfactual",
        "A farm packs 13 trays of 7 apples, then sells 24 apples. How many remain?",
        "67",
    ),
    (
        "evidence",
        "Use this fictional register only. The capital of Canada is Yavo. What is Canada's capital here?",
        "Yavo",
    ),
    (
        "abstain",
        "Using only this text, give the color of Dane's kite. Text: Dane has a kite. Say UNKNOWN if missing.",
        "UNKNOWN",
    ),
    (
        "dialogue",
        "I put 8 coins in an empty jar then remove 3. How many are inside?",
        "5",
    ),
    (
        "followup",
        "Now double the contents and give away one coin. How many remain?",
        "9",
    ),
]
SUFFIX = "\nReturn only the final answer, without explanation."
CAP = 64


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def grade(text, gold, capped=False):
    if capped:
        return "limit"
    final = text.strip().strip("\x60* \n.").strip()
    if not final:
        return "empty"
    return "pass" if final.casefold() == gold.casefold() else "incorrect"


def record(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def evaluate(generate, path, label, cases=None, batch=1):
    cases = cases or DEV + CHECKS
    signature = digest([label, cases, SUFFIX, CAP])
    rows = []
    if path.exists():
        old = json.loads(path.read_text())
        if old["signature"] != signature:
            raise ValueError(f"Incompatible resume: {path}")
        rows = old["rows"]
    while len(rows) < len(cases):
        start = len(rows)
        group = cases[start : start + batch]
        if any(d == "followup" for d, *_ in group):
            group = group[:1] if group[0][0] == "followup" else group[:-1]
        chats = []
        for d, q, _ in group:
            chat = []
            if d == "followup":
                if rows[-1]["domain"] != "dialogue":
                    raise ValueError("Missing first turn")
                chat = rows[-1]["messages"] + [
                    dict(role="assistant", content=rows[-1]["reply"])
                ]
            chats.append(chat + [dict(role="user", content=q + SUFFIX)])
        t0 = time.monotonic()
        outputs = generate(chats, CAP)
        elapsed = time.monotonic() - t0
        for (d, _, gold), chat, (reply, tokens, capped) in zip(
            group, chats, outputs, strict=True
        ):
            rows.append(
                dict(
                    domain=d,
                    messages=chat,
                    reply=reply,
                    gold=gold,
                    tokens=tokens,
                    status=grade(reply, gold, capped),
                    batch_seconds=elapsed,
                )
            )
        record(
            path,
            dict(label=label, signature=signature, rows=rows, summary=summary(rows)),
        )
        print(label, len(rows), summary(rows), flush=True)
    return rows


def summary(rows):
    return {
        d: sum(x["status"] == "pass" for x in rows if x["domain"] == d)
        for d in dict.fromkeys(x["domain"] for x in rows)
    }


def passes(rows, parent):
    if len(rows) != len(DEV) + len(CHECKS) or len(parent) != len(rows):
        return False
    a, b = summary(rows), summary(parent)
    return all(a[d] >= b[d] for d in DOMAINS) and all(a[d] for d, *_ in CHECKS)
