"""Release gates for an immutable candidate. Missing evidence is a failure."""

import argparse
import ast
from dataclasses import asdict
from pathlib import Path
import re
import sys
from unittest.mock import patch
import zipfile

from common import OUT, ROOT, TOPIA, FRIDAY, KIT, load, save, sha, digest, checkpoint
from measure import (
    provenance,
    score,
    messages,
    qpg,
    CHECKS,
    cases,
    load_topia_tokenizer,
    parse_strict_tool_calls,
)
from scoring import failure
from protocol_review import tool_status
import evaluate

BFCL = "3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a"
GSM = "c22b81bccaaebfd1123be296e8b3c3dca3ddc704c46b70bf4a50603bb627e197"


def scorers(deps):
    # Run only the unmodified checker definitions from hash-pinned sources.
    # The official package root imports unrelated hosted model clients and training code.
    wheel = deps / "bfcl_eval-2026.3.23-py3-none-any.whl"
    gsm = deps / "dataset.py"
    if sha(wheel) != BFCL or sha(gsm) != GSM:
        raise ValueError("unverified upstream scorer")
    with zipfile.ZipFile(wheel) as z:
        enums = z.read("bfcl_eval/constants/enums.py")
        checker = z.read("bfcl_eval/eval_checker/ast_eval/ast_checker.py")
    from enum import Enum

    env = {"re": re, "Enum": Enum}
    for src in (gsm.read_bytes(), enums, checker):
        tree = ast.parse(src)
        tree.body = [
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.Assign))
            or (isinstance(n, ast.ClassDef) and n.name == "Language")
        ]
        exec(compile(tree, "pinned upstream", "exec"), env)

    def check(text, calls, gold, tools):
        if isinstance(gold, str):
            return not calls and env["is_correct"](text, {"answer": "#### " + gold})
        if any("." in k for k in gold) or len(calls) != 1:
            return False
        return env["ast_checker"](
            [t["function"] for t in tools],
            [{c.name: c.arguments} for c in calls],
            [gold],
            env["Language"].PYTHON,
            "simple_python",
            "native",
        )["valid"]

    return check


def gate(model, battery):
    ident = checkpoint(model)
    receipt = load(model.with_suffix(".receipt.json"))
    manifest = load(model.with_suffix(".manifest.json"))
    spec = battery["spec"]
    for k, v in ident.items():
        if receipt.get(k) != v or spec.get(k) != v:
            raise ValueError("checkpoint identity mismatch")
    if not (
        ident["params"] < 3_000_000_000
        and manifest["text_config"]["num_hidden_layers"] == 40
        and manifest["text_fitting"] is False
        and manifest["protocol_only"] is True
        and manifest["v_sub"] == 32768
        and manifest["ranking"] in ("aimer", "gram")
        and all(
            manifest[k] == receipt[k]
            for k in ("source_hash", "recipe", "ranking", "experts", "channels")
        )
        and spec["backend"] == "cold_m5"
        and battery["det"] == battery["no_dc"] == 0
        and all(spec[k] == v for k, v in provenance().items())
    ):
        raise ValueError("failed integrity")
    tok = load_topia_tokenizer(KIT)
    rows = battery["rows"]
    if set(rows) != {c["id"] for c in cases()}:
        raise ValueError("incomplete battery")
    required = {name for name, _, _ in CHECKS}
    replay = {}
    failed = []
    for case in cases():
        key = case["id"]
        r = rows[key]
        msgs = messages(case, replay)
        ids = tok.encode_chat(
            msgs,
            tools=qpg.NATIVE_TOOLS_SCHEMA if case.get("tools") else None,
            reasoning_effort="off",
        )
        if r["prompt_ids"] != ids or len(r["tokens"]) > case["cap"]:
            raise ValueError(f"input or budget mismatch {key}")
        graded = score(case, r["tokens"], r["stopped"], tok)
        replay[key] = dict(messages=msgs, **graded)
        if case["kind"] == "probe" and key.rsplit("_", 1)[0] not in required:
            continue
        if not graded["ok"]:
            failed.append(key)
    if failed:
        raise ValueError("Failed " + ", ".join(failed))
    if spec["runtime"] != sha(TOPIA / "topia/engine/mlx_engine.py"):
        raise ValueError("runtime changed")
    return dict(
        **ident,
        runtime=spec["runtime"],
        mlx=spec["mlx"],
        receipt=sha(model.with_suffix(".receipt.json")),
    )


def external(engine, tok, out, spec, deps):
    from resources import guard

    check = scorers(deps)
    rows = []
    for key, msgs, tools, gold in evaluate.fixed_cases():
        guard()
        ids = tok.encode_chat(msgs, tools=tools, reasoning_effort="off")
        gen = engine.generate(
            ids,
            max_new_tokens=256 if tools else 512,
            stop_ids=tok.stop_ids,
            temperature=0,
        )
        parsed = parse_strict_tool_calls(gen.token_ids, tok)
        passed = (
            gen.stopped_by_eos
            and parsed.protocol_valid
            and check(parsed.content, parsed.tool_calls, gold, tools)
        )
        rows.append(
            dict(
                id=key,
                prompt_ids=ids,
                tokens=gen.token_ids,
                stopped=gen.stopped_by_eos,
                parsed=asdict(parsed),
                passed=passed,
            )
        )
        save(
            out / "external.json",
            dict(
                spec=spec,
                upstream=[BFCL, GSM],
                dataset=sha(FRIDAY / "external.json"),
                rows=rows,
            ),
        )
    if len(rows) != 24:
        raise ValueError("incomplete validation")
    return sum(r["passed"] for r in rows)


def gauntlet(engine, tok, label, seed, spec):
    from eval import real_world_gauntlet as gt

    original = gt.TopiaHarness.run_turn
    generate = engine.generate
    out = OUT / label
    archive = out / f"traces_{seed}.json"
    traces = {}

    def trace(harness, history, *args, **kwargs):
        turns = []
        key = harness.workspace.parent.name
        traces[key] = dict(turns=turns, history=history, complete=False)

        def observe(prompt_ids, **options):
            result = guarded(prompt_ids, **options)
            parsed = parse_strict_tool_calls(result.token_ids, tok)
            turns.append(
                dict(
                    prompt_ids=prompt_ids,
                    tokens=result.token_ids,
                    stopped=result.stopped_by_eos,
                    parsed=asdict(parsed),
                    protocol=parsed.protocol_valid
                    and not re.search(
                        r"</?(?:tool_call|function=|parameter=)", parsed.content
                    ),
                    budget=options["max_new_tokens"],
                    tool_status=tool_status(
                        parsed.protocol_valid,
                        parsed.tool_calls,
                        parsed.content,
                        required=True,
                    ),
                )
            )
            save(archive, dict(spec=spec, traces=traces))
            return result

        guarded = engine.generate
        with patch.object(engine, "generate", observe):
            turn = original(harness, history, *args, **kwargs)
        artifacts = {
            str(f.relative_to(harness.workspace)): sha(f)
            for f in harness.workspace.rglob("*")
            if f.is_file()
            and not f.is_symlink()
            and f.resolve().is_relative_to(harness.workspace)
        }
        traces[key] = dict(
            turns=turns,
            events=turn.tool_events,
            history=history,
            artifacts=artifacts,
            complete=True,
        )
        save(archive, dict(spec=spec, traces=traces))
        return turn

    with (
        patch.object(gt.TopiaHarness, "run_turn", trace),
        patch.object(evaluate, "ROOT", ROOT),
        patch.object(engine, "generate", generate),
    ):
        report = evaluate.gauntlet(engine, tok, label, seed)
    for row in report["modes"]["single"]["rows"]:
        record = traces[row["task_id"]]
        turns = record["turns"]
        record["verifier"] = row
        record["classification"] = failure(
            bool(turns) and all(t["protocol"] for t in turns),
            any(t["parsed"]["tool_calls"] for t in turns),
            record["events"],
            row["passed"],
        )
        if record["classification"] == "no_call" and any(
            t["tool_status"] == "tool_like_text" for t in turns
        ):
            record["classification"] = "tool_like_text"
    save(archive, dict(spec=spec, traces=traces))
    return len(traces) == 6 and all(
        t["classification"] == "pass" for t in traces.values()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("battery", type=Path)
    parser.add_argument("--deps", type=Path, default=Path("/private/tmp/rcm_deps"))
    a = parser.parse_args()
    spec = gate(a.model, load(a.battery))
    spec.update(
        provenance(),
        battery=sha(a.battery),
        dataset=sha(FRIDAY / "external.json"),
        seed=42,
    )
    scorers(a.deps)
    spec["harness"] = digest(
        [
            sha(p)
            for p in [
                ROOT / "qualify.py",
                ROOT / "protocol_review.py",
                TOPIA / "eval/real_world_gauntlet.py",
                TOPIA / "topia/harness/loop.py",
                TOPIA / "topia/harness/sandbox.py",
                FRIDAY / "evaluate.py",
            ]
        ]
    )
    label = "frozen_" + digest(spec)[:20]
    out = OUT / label
    from resources import guard

    guard()
    from topia.engine.mlx_engine import MLXTopiaEngine

    engine = MLXTopiaEngine(a.model)
    tok = load_topia_tokenizer(KIT)
    if out.exists():
        raise FileExistsError("frozen evaluation already started")
    save(out / "lock.json", spec)
    if not gauntlet(engine, tok, label, 42, spec):
        sys.exit("G1-G6 failed")
    count = external(engine, tok, out, spec, a.deps)
    print(f"External references passed {count}/24")
    save(
        out / "pending_blind.json",
        dict(
            spec=spec,
            released=False,
            external_passed=count,
            required=["independent blind multi-turn interview", "unseen task families"],
        ),
    )
    print("Awaiting independent blind evaluation. No automatic release.")


if __name__ == "__main__":
    main()
