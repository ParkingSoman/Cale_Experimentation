"""Grade the printed value in the M5 Python trace without loading MLX."""

import re


def correct_python_7x2_output(text: str) -> bool:
    # Prefer the last stated output over intermediate calculations in the trace.
    plain = text.lower().replace("**", "").replace("`", "").strip()
    answers = re.findall(
        r"\b(?:answer|result|output|prints?|print\(b\)|value of b|final value|final|b remains)"
        r"\s*(?:is\b|will be\b|returns?\b|outputs?\b)?\s*(?:->|[:=→])?\s*"
        r"([+−-]?\d+(?:\.\d+)?)(?=[.,!](?:\s|$)|\s*(?:$|\n)|\s+(?:because|since)\b)",
        plain,
    )
    if answers:
        return answers[-1] == "14"
    # A bare answer or the last line of an output block is also valid.
    return bool(re.search(r"(?:^|\n)\s*14[.!]?$", plain))
