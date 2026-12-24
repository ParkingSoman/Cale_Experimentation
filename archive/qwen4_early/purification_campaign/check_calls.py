"""Replay only a completed, schema-valid requested multiplication through the lab calculator."""

from pathlib import Path
import sys
from dataclasses import asdict
from cases import FRESH

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rcm_recovery"))
from common import KIT, P2, load, save, sha
from topia.protocol.tool_parser import parse_strict_tool_calls
from topia.protocol.tokenizer import load_topia_tokenizer

sys.path.insert(0, str(P2))
from chat_mlx_rcm import safe_eval_calc
from qwen4_protocol_and_graders import parse_strict_qwen4_tool_response_ids


def execute(row, tok):
    ids = row["ids"]
    if tok.decode(ids, skip_special_tokens=False) != row["raw"]:
        raise ValueError("inconsistent transcript")
    parsed = parse_strict_tool_calls(ids, tok)
    lab = parse_strict_qwen4_tool_response_ids(ids, tok)
    calls = [asdict(t) for t in parsed.tool_calls]
    entry = dict(
        calls=calls,
        stopped=row["status"] == "eos",
        errors=parsed.protocol_errors,
        lab_errors=lab["errors"],
        lab_valid=lab["valid_pure_tool_call"],
        topia_valid=parsed.protocol_valid,
        runtime="Topia",
        executed=False,
        ok=False,
    )
    if not (
        entry["stopped"]
        and parsed.protocol_valid
        and len(calls) == 1
        and not parsed.content.strip()
        and row["raw"].count("<parameter=") == 1
    ):
        return entry
    call = calls[0]
    if call["name"] != "calc" or set(call["arguments"]) != {"expr"}:
        return entry
    expr = str(call["arguments"]["expr"]).replace(" ", "").replace("×", "*")
    if expr not in next(r["expressions"] for r in FRESH if r["id"] == "loomcalc"):
        return entry
    value = safe_eval_calc(expr)
    return dict(entry, executed=True, value=value, ok=value == str(287 * 463))


def run(tag):
    tok = load_topia_tokenizer(KIT)
    path = HERE / "out" / f"stream_{tag}.json"
    rows = load(path)["rows"]
    if any(v["loomcalc"]["status"] == "running" for v in rows.values()):
        raise ValueError("Pending generation")
    results = {k: execute(v["loomcalc"], tok) for k, v in rows.items()}
    report = dict(
        source=sha(path), calculator=sha(P2 / "chat_mlx_rcm.py"), rows=results
    )
    save(HERE / "out" / f"stream_{tag}_calls.json", report)
    print(results)


if __name__ == "__main__":
    run(sys.argv[1])
