"""Local Topia bridge. Only explicitly supplied functions may execute."""
# ruff: noqa: E402 -- local Topia and shared lab imports require the workspace paths.

import ast
import hashlib
import json
import math
import operator
import sys
import tempfile
import time
import resource
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
REPO = LAB.parent
OUT = HERE / "out"
_ARCHIVE_EARLY = REPO / "archive/qwen4_early"
FAST = (LAB / "fast_mac_lab") if (LAB / "fast_mac_lab").exists() else (_ARCHIVE_EARLY / "fast_mac_lab")
FRIDAY_CORE = (LAB / "friday_core") if (LAB / "friday_core").exists() else (_ARCHIVE_EARLY / "friday_core")
MODEL = FAST / "qwen4_35b_mlx_q4"
TOK = LAB / "local_mac_lab/kit/tokenizer"
TOPIA = Path.home() / "topia"
sys.path[:0] = [str(TOPIA), str(FAST), str(FRIDAY_CORE)]
from topia.engine.contract import GenerationResult
from topia.harness.loop import TopiaHarness
from topia.protocol.tokenizer import load_topia_tokenizer
from topia.protocol.tool_parser import parse_strict_tool_calls
from resources import guard
from trials import grade, suite


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1))
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def bounded(expr):
    if not isinstance(expr, str) or len(expr) > 128:
        raise ValueError("Expected a short expression")
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
    }

    def visit(x):
        if isinstance(x, ast.Constant) and type(x.value) in (int, float):
            v = x.value
        elif isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
            v = -visit(x.operand)
        elif isinstance(x, ast.BinOp) and type(x.op) in ops:
            v = ops[type(x.op)](visit(x.left), visit(x.right))
        else:
            raise ValueError("Unsupported expression")
        if abs(v) > 10**16 or not math.isfinite(v):
            raise ValueError("Out of range")
        return v

    return str(visit(ast.parse(expr, mode="eval").body))


def schema(name, arg, doc):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=doc,
            parameters=dict(
                type="object", properties={arg: dict(type="string")}, required=[arg]
            ),
        ),
    )


TOOLS = [
    schema("calc", "expr", "Compute arithmetic with + - * / // % and parentheses."),
    schema("lookup", "sku", "Read a private inventory record by exact SKU."),
]


class Harness(TopiaHarness):
    def _execute_tool_calls(self, tool_calls, **kw):
        result = []
        for t in tool_calls:
            start = time.monotonic()
            try:
                if t.name not in self.allowed:
                    raise ValueError("Tool not available")
                value = self.allowed[t.name](**t.arguments)
                res = (
                    value if isinstance(value, dict) else dict(ok=True, formatted=value)
                )
            except (
                SyntaxError,
                ValueError,
                TypeError,
                ArithmeticError,
                RecursionError,
                OSError,
            ) as exc:
                res = dict(ok=False, error=str(exc)[:250], invalid=True)
            body = str(res.get("formatted") or res.get("error") or res)[:5000]
            ev = dict(
                tool=t.name,
                arguments=t.arguments,
                output=body,
                ok=res["ok"],
                invalid=res.get("invalid", False),
                seconds=time.monotonic() - start,
            )
            result.append((t, res, ev, body))
        return result


class Limit(Exception):
    pass


class Resident:
    backend_name = "cale-mlx"

    def __init__(self, model=MODEL):
        guard()
        import qwen4_q4_engine as q

        self.net = q.Qwen4Q4ResidentEngine(model_dir=model, ple_mode="ple_3gram")
        self.tok = load_topia_tokenizer(TOK)
        assert set(self.net.stop_ids) == set(self.tok.stop_ids), (
            self.net.stop_ids,
            self.tok.stop_ids,
        )
        original = self.tok.encode_chat

        def encode(*a, **kw):
            kw["reasoning_effort"] = self.effort
            return original(*a, **kw)

        self.tok.encode_chat = encode
        self.steps = []
        self.effort = "off"

    def generate(self, prompt_ids, *, max_new_tokens, **kw):
        guard()
        if len(prompt_ids) > 6144:
            raise Limit("context budget")
        row = self.net.generate_batched(
            [prompt_ids], batch_size=1, max_new_tokens=max_new_tokens
        )[0]
        raw = row["gen_ids"]
        start = self.tok.control_id("<think>")
        ids = ([start] if prompt_ids[-1] == start else []) + raw
        p = parse_strict_tool_calls(ids, self.tok)
        errors = list(p.protocol_errors)
        if "<tool_call>" in row["text"] and not p.tool_calls:
            errors.append("unparsed")
        self.steps.append(dict(**row, prompt_ids=prompt_ids, errors=errors))
        if errors or row["stop_reason"] != "eos":
            ids = []
        return GenerationResult(
            ids,
            row["prefill_s"],
            row["decode_s"],
            row["batch_tok_per_s"],
            len(prompt_ids),
            len(raw),
            self.backend_name,
            row["stop_reason"] == "eos",
        )


def dialogue(engine, case, enabled):
    def lookup(sku):
        if sku != case.get("key"):
            return dict(ok=False, error="Missing SKU", invalid=True)
        if case["policy"] == "unavailable":
            return dict(ok=False, error="Inventory offline")
        return (
            "UNVERIFIED stale count "
            if case["policy"] == "misleading"
            else "Verified count "
        ) + case["value"]

    with tempfile.TemporaryDirectory() as d:
        h = Harness(
            engine,
            engine.tok,
            Path(d) / "ws",
            Path(d) / "undo",
            max_steps=4,
            offline_search_stub={},
        )
        h.allowed = dict(calc=bounded, lookup=lookup) if enabled else {}
        h.tools = TOOLS if enabled else []
        h.system_prompt = "Solve the user's task accurately. Call a tool only when it helps. Never invent missing information or tool outputs. Follow the requested output format exactly. When the user asks for just an answer, omit labels, markdown and explanation."
        hist = []
        turns = []
        for q, _ in case["turns"]:
            engine.steps = []
            try:
                t = h.run_turn(hist, q, max_new_tokens=320)
                turns.append(
                    dict(reply=t.reply, calls=t.tool_events, steps=engine.steps)
                )
            except Limit:
                turns.append(dict(reply="", calls=[], steps=engine.steps))
        return dict(
            case=case,
            history=hist,
            turns=turns,
            enabled=enabled,
            effort=engine.effort,
            **grade(case, turns, enabled),
        )


def run(engine, folder, cases, arms=(True, False)):
    rows = {}
    for case in cases:
        for enabled in arms:
            key = case["id"] + ("-on" if enabled else "-off")
            path = folder / (key + ".json")
            if path.exists():
                row = load(path)
                if (
                    json.dumps(row["case"], sort_keys=True)
                    != json.dumps(case, sort_keys=True)
                    or row["effort"] != engine.effort
                ):
                    raise ValueError("Mismatched case " + key)
            else:
                start = time.monotonic()
                row = dialogue(engine, case, enabled)
                import mlx.core as mx

                row.update(
                    elapsed=time.monotonic() - start,
                    peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    metal_peak=mx.get_peak_memory(),
                )
                save(path, row)
                print(
                    folder.name,
                    key,
                    row["passed"],
                    row["flags"],
                    repr(row["turns"][-1]["reply"][:90]),
                    flush=True,
                )
            rows[key] = row
    return rows


def baseline():
    guard()
    files = [
        *MODEL.glob("*"),
        TOK / "tiktoken.model",
        TOK / "tokenizer_config.json",
        FAST / "qwen4_q4_engine.py",
        TOPIA / "topia/harness/loop.py",
        TOPIA / "topia/protocol/tool_parser.py",
        TOPIA / "topia/protocol/encoding_qwen4.py",
        HERE / "runtime.py",
        HERE / "trials.py",
    ]
    hashes = {str(f): sha(f) for f in files if f.is_file()}
    path = OUT / "reference.json"
    if path.exists() and load(path)["hashes"] != hashes:
        raise RuntimeError("Changed baseline inputs")
    save(
        path,
        dict(hashes=hashes, temperature=0, batch=1, cap=320, steps=4, ple="ple_3gram"),
    )
    eng = Resident()
    scores = {}
    for e in ("off", "low"):
        eng.effort = e
        rows = run(eng, OUT / "pilot" / e, suite("pilot"), (True,))
        scores[e] = sum(v["passed"] for v in rows.values())
    eng.effort = max(scores, key=scores.get)
    save(
        OUT / "freeze.json", dict(scores=scores, effort=eng.effort, reference=sha(path))
    )
    run(eng, OUT / "parent", suite())
    save(OUT / "parent.done.json", dict(completed=time.time()))


if __name__ == "__main__":
    from native_baseline import main

    main()
