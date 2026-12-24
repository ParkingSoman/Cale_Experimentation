"""Independent replay of grades, including contradictions in apparent successes."""

from decimal import Decimal, InvalidOperation
import re
from runtime import save
from trials import grade

EQUATION = re.compile(
    r"(?<![\w.])(\d[\d,]*)\s*([+*×−-])\s*(\d[\d,]*)\s*=\s*(\d[\d,]*)(?![\w.])"
)


def contradictions(text):
    bad = []
    for m in EQUATION.finditer(text.replace("*" + "*", "")):
        try:
            a, b, c = [Decimal(m.group(i).replace(",", "")) for i in (1, 3, 4)]
            op = m.group(2)
            if c != {"+": a + b, "*": a * b, "×": a * b, "−": a - b, "-": a - b}[op]:
                bad.append(m.group())
        except InvalidOperation:
            continue
    return bad


def review(rows, path):
    issues = {}
    for key, r in rows.items():
        judged = grade(r["case"], r["turns"], r["enabled"])
        if any(v != r[k] for k, v in judged.items()):
            raise ValueError("inconsistent raw grade " + key)
        for j, t in enumerate(r["turns"]):
            bad = contradictions(t["reply"])
            if bad:
                issues[f"{key}.{j}"] = bad
    save(path, issues)
    return issues
