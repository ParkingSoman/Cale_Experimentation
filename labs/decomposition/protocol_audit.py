"""Offline diagnostic. Count syntactically complete payloads missing only a control token.
No tools executed and no official score changes.
"""

from collections import Counter
from runtime import parse_strict_tool_calls, load_topia_tokenizer, save
from evidence import read_rows
from fast_fetch import ROOT, BASE


def audit(folder):
    tok = load_topia_tokenizer(ROOT)
    counts = Counter()
    isolated = []
    for key, r in read_rows(folder).items():
        for t in r["turns"]:
            for s in t["steps"]:
                counts.update(s["errors"])
                if s["stop_reason"] != "eos" or "unclosed_tool_call" not in s["errors"]:
                    continue
                if not s["text"].rstrip().endswith("</function>"):
                    continue
                ids = s["gen_ids"] + [tok.control_id("</tool_call>")]
                p = parse_strict_tool_calls(ids, tok)
                if p.protocol_valid and len(p.tool_calls) == 1:
                    c = p.tool_calls[0]
                    isolated.append(dict(case=key, tool=c.name, arguments=c.arguments))
    return dict(error_counts=dict(counts), missing_only_closing_token=isolated)


if __name__ == "__main__":
    a = audit(BASE / "reference/dev")
    save(BASE / "protocol_audit.json", a)
    print(a["error_counts"], len(a["missing_only_closing_token"]))
