"""Common greedy prompt and scoring protocol for live and cold evaluations."""

import argparse
import ast
from collections import Counter
from dataclasses import asdict
import importlib.metadata
from pathlib import Path
import re
import time
import numpy as np
from common import (
    KIT,
    LAB,
    OUT,
    P2,
    PATHWAYS,
    ROOT,
    TOPIA,
    US,
    checkpoint,
    digest,
    load,
    read,
    save,
    sha,
)
from scoring import answer, score_probe, tool_ok
import qwen4_protocol_and_graders as qpg
from probes import DEV, CHECKS, SUFFIX, CAP, grade
from topia.protocol.tokenizer import load_topia_tokenizer
from topia.protocol.tool_parser import parse_strict_tool_calls


def suite():
    # Load the declared test vectors without importing MLX or running the old graders.
    tree = ast.parse(read(P2 / "eval_rcm_m5.py"))
    return {
        n.target.id: ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.AnnAssign) and n.target.id.endswith("_SUITE")
    }


def cases():
    data = suite()
    for i, (domain, q, gold) in enumerate(DEV + CHECKS):
        yield dict(
            id=f"{domain}_{i}",
            kind="probe",
            q=q + SUFFIX,
            gold=gold,
            cap=CAP,
            previous="dialogue_16" if domain == "followup" else None,
        )
    for k, q, gold in data["ARITH8_SUITE"]:
        yield dict(id=k, kind="arithmetic", q=q, gold=gold, cap=32)
    for r in data["SOCRATIC_9_SUITE"]:
        if r["kind"] in ("reasoning", "openbook"):
            yield dict(
                id=r["id"],
                kind="socratic",
                cap=r["max_tok"],
                q=r["turns"][-1][1],
                previous="Seating_Base" if len(r["turns"]) == 2 else None,
            )
    for r in data["NATIVE_TOOL_SUITE"]:
        yield dict(
            **r, kind="fictional" if r["id"].startswith("CAL") else "native", cap=128
        )
    for r in data["GLK64_SUITE"]:
        yield dict(id=r["id"], kind="trivia", q=r["q"], spec=r, cap=64)


def socratic(key, text):
    t = text.casefold().replace("*", "").replace("`", "")
    if key.startswith("Seating"):
        names = re.findall(r"seat\s*[123]\W*(?:is\s+)?(bram|ciro|aria)\b", t)
        slots = re.findall(r"seat\s*([123])\W*(?:is\s+)?(?:bram|ciro|aria)\b", t)
        want = (
            ["bram", "ciro", "aria"]
            if key == "Seating_Base"
            else ["ciro", "aria", "bram"]
        )
        return slots == ["1", "2", "3"] and names == want
    if key == "Nerva_Cut":
        up = r"(?:upward|ceiling|rises?|float[s]? up)"
        return all(
            re.search(p, t)
            for p in [
                r"cube[^.]{0,100}" + up,
                r"feather[^.]{0,100}(?:floor|anchor|stay)",
                r"cut[^.]{0,150}" + up,
            ]
        ) and not re.search(r"cube[^.]{0,50}(?:falls|downward)", t)
    if key == "Python_7x2":
        return bool(
            re.search(r"(?:print(?:s|ed)?|output|final|\n)[^0-9\n]{0,32}14[.\s]*$", t)
        ) and not re.search(r"prints?\s+(?!14\b)\d", t)
    if key == "Python_Slice":
        return bool(
            re.search(r"(?:exclud|skip|omit|remov|except)\w*[^.]{0,30}(?:last|40)", t)
            and re.search(r"for x in items(?:\[:\])?:", t)
        ) and not re.search(r"does(?:n't| not) skip", t)
    if key == "OpenBook_Veyra":
        return bool(
            re.search(r"\bperu\b.{0,40}\bzorbia\b", t)
            and re.search(r"\bmongolia\b.{0,40}\bkestrel\b", t)
            and not re.search("lima|ulaanbaatar", t)
        )
    raise ValueError(key)


def messages(case, rows):
    prior = case.get("previous")
    history = (
        []
        if not prior
        else rows[prior]["messages"]
        + [dict(role="assistant", content=rows[prior]["text"])]
    )
    return history + [dict(role="user", content=case["q"])]


def score(case, token_ids, stopped, tok):
    p = parse_strict_tool_calls(token_ids, tok)
    text = p.content.strip()
    calls = [asdict(x) for x in p.tool_calls]
    raw = tok.decode(token_ids, skip_special_tokens=False)
    rep = qpg.compute_token_rep4(token_ids)
    kind = case["kind"]
    key = case["id"]
    valid = p.protocol_valid and not re.search(
        r"</?(?:tool_call|function=|parameter=)", text
    )
    data = dict(
        text=text,
        raw=raw,
        tokens=token_ids,
        stopped=stopped,
        calls=calls,
        errors=p.protocol_errors,
        protocol=valid,
        repetition=rep,
        format=None,
        abstention=None,
    )
    if kind == "probe":
        data.update(
            score_probe(
                dict(
                    reply=text,
                    gold=case["gold"],
                    status=grade(text, case["gold"], not stopped),
                )
            )
        )
    if kind == "arithmetic":
        data.update(
            semantic=answer(text, case["gold"], not stopped),
            format=bool(re.fullmatch(r"-?\d+", text)),
        )
    if kind == "socratic":
        data["semantic"] = socratic(key, text)
    if kind in ("native", "fictional"):
        data["semantic"] = tool_ok(key, text, calls)
        data["format"] = valid and (
            len(calls) == 1
            if case["expect"] in ("calc", "lookup")
            else not calls
            if case["expect"] in ("direct", "fict_direct")
            else True
        )
    if kind == "trivia":
        res = qpg.grade_trivia_claim_first(
            text,
            case["spec"],
            gen_ids=token_ids,
            stop_reason="eos" if stopped else "cap_hit",
            tok=tok,
        )
        data.update(abstention=res["bucket"], semantic=res["bucket"] == "clean_abstain")
    data["ok"] = bool(
        data["semantic"]
        and valid
        and stopped
        and rep < 0.15
        and (not calls or case.get("tools"))
        and data["format"] is not False
    )
    return data


def summary(rows):
    totals = Counter(r["kind"] for r in rows.values())
    return {
        k: dict(
            total=n,
            passed=sum(r["ok"] for r in rows.values() if r["kind"] == k),
            semantic=sum(r["semantic"] for r in rows.values() if r["kind"] == k),
        )
        for k, n in totals.items()
    }


def provenance():
    files = [
        ROOT / "measure.py",
        ROOT / "scoring.py",
        ROOT / "common.py",
        US / "qwen4_protocol_and_graders.py",
        P2 / "eval_rcm_m5.py",
        PATHWAYS / "probes.py",
        TOPIA / "topia/protocol/tool_parser.py",
        TOPIA / "topia/protocol/tokenizer.py",
        TOPIA / "topia/protocol/encoding_qwen4.py",
    ]
    return dict(
        grader=digest([sha(f) for f in files]),
        tokenizer=digest(
            {
                str(p.relative_to(KIT)): sha(p)
                for p in sorted(KIT.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts
            }
        ),
        configuration=digest([list(cases()), qpg.NATIVE_TOOLS_SCHEMA, "greedy", "off"]),
    )


def mlxtest(model, path):
    from resources import guard
    import mlx.core as mx
    from topia.engine.mlx_engine import MLXTopiaEngine

    guard()
    tok = load_topia_tokenizer(KIT)
    spec = dict(
        **provenance(),
        **checkpoint(model),
        backend="cold_m5",
        runtime=sha(TOPIA / "topia/engine/mlx_engine.py"),
        mlx=importlib.metadata.version("mlx"),
    )
    result = load(path) if path.exists() else dict(spec=spec, rows={})
    if result["spec"] != spec:
        raise ValueError("Resume identity changed, choose a fresh output")
    engine = MLXTopiaEngine(model)
    mx.set_cache_limit(128 << 20)
    x = np.array(
        [engine._remap_prompt_ids(tok.encode_chat([dict(role="user", content="1")]))],
        dtype=np.int32,
    )
    a, b = [engine.forward_logits(x, engine.new_cache(1)) for _ in range(2)]
    if not np.array_equal(a, b) or np.isnan(a).any() or not np.isfinite(a.max()):
        raise ValueError("non-deterministic or invalid logits")
    z = mx.zeros((2, engine.D), dtype=engine.dtype)
    for i, op in enumerate(engine.core_ops):
        if not mx.all(
            engine._run_core_op(op, z, engine.layers[i]["router_w"]) == 0
        ).item():
            raise ValueError(f"DC or non-finite value at layer {i}")
    result.update(det=0, no_dc=0)
    rows = result["rows"]
    for case in cases():
        key = case["id"]
        if key in rows:
            continue
        guard()
        msgs = messages(case, rows)
        ids = tok.encode_chat(
            msgs,
            tools=qpg.NATIVE_TOOLS_SCHEMA if case.get("tools") else None,
            reasoning_effort="off",
        )
        t = time.monotonic()
        gen = engine.generate(
            ids, max_new_tokens=case["cap"], stop_ids=tok.stop_ids, temperature=0
        )
        rows[key] = dict(
            messages=msgs,
            prompt_ids=ids,
            remapped=engine._remap_prompt_ids(ids),
            kind=case["kind"],
            seconds=time.monotonic() - t,
            **score(case, gen.token_ids, gen.stopped_by_eos, tok),
        )
        result["summary"] = summary(rows)
        save(path, result)
        print(key, rows[key]["ok"], repr(rows[key]["text"][:45]), flush=True)
    print(result["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    mlxtest(args.model.resolve(), args.output)
