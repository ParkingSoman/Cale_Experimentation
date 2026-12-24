"""Model-only comparison using Topia's original single-agent gauntlet and graders."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import calibration as cal
from resources import admit, guard
from topia.engine.contract import GenerationResult
from topia.protocol.tool_parser import parse_strict_tool_calls

ROOT = cal.ROOT


def fixed_cases():
    pin = json.loads((ROOT / "external.json").read_text())

    def records(key):
        raw = (ROOT / "datasets" / (key + ".jsonl")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin[key]:
            raise ValueError(f"Unpinned {key} revision")
        return list(map(json.loads, raw.splitlines()))

    gsm = records("gsm8k")
    tasks = {x["id"]: x for x in records("bfcl")}
    gold = {x["id"]: x["ground_truth"][0] for x in records("answers")}
    for i in pin["gsm8k_test"]:
        yield (
            f"gsm8k_{i}",
            [
                dict(
                    role="user",
                    content=gsm[i]["question"]
                    + " End with #### followed by the numerical answer.",
                )
            ],
            None,
            gsm[i]["answer"].split("#### ")[-1].strip(),
        )
    for i in pin["simple_python"]:
        row = tasks[i]
        tools = [dict(type="function", function=fn) for fn in row["function"]]
        yield i, row["question"][0], tools, gold[i]


def score(text, calls, truth):
    if isinstance(truth, str):
        m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)\s*\.?\s*$", text)
        return bool(m and m[1].replace(",", "") == truth.replace(",", ""))
    if len(calls) != 1 or calls[0].name not in truth:
        return False
    given = calls[0].arguments
    expect = truth[calls[0].name]
    return set(given) <= set(expect) and all(
        given.get(k, "") in allowed for k, allowed in expect.items()
    )


class Competitor:
    """Native MLX-LM tokenizer and greedy generation adapter, single-agent only."""

    backend_name = "mlx-lm-qwen3.5-bf16"

    def __init__(self, path):
        from mlx_lm import load

        self.model, self.tok = load(str(path))
        self.stop_ids = set(self.tok.eos_token_ids)

    def info(self):
        return dict(
            backend=self.backend_name,
            revision=(
                ROOT
                / "weights/competitor/.cache/huggingface/download/config.json.metadata"
            )
            .read_text()
            .splitlines()[0],
        )

    def encode_chat(self, messages, tools=None, **kwargs):
        return self.tok.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def decode(self, ids, **kwargs):
        return self.tok.decode(ids, **kwargs)

    def control_id(self, s):
        ids = self.tok.encode(s, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else -1

    def generate(
        self,
        prompt_ids,
        max_new_tokens=256,
        stop_ids=None,
        temperature=0,
        stream_cb=None,
    ):
        from mlx_lm import stream_generate

        assert not temperature
        ids = []
        for item in stream_generate(
            self.model, self.tok, prompt_ids, max_tokens=max_new_tokens
        ):
            if item.token not in self.stop_ids:
                ids.append(item.token)
                if stream_cb:
                    stream_cb(item.token)
        return GenerationResult(
            ids,
            len(prompt_ids) / max(1e-6, item.prompt_tps),
            len(ids) / max(1e-6, item.generation_tps),
            item.generation_tps,
            len(prompt_ids),
            len(ids),
            self.backend_name,
            item.finish_reason == "stop",
        )


def external(engine, tok, out):
    results = json.loads(out.read_text()) if out.exists() else []
    if [r["id"] for r in results] != [case[0] for case in fixed_cases()][
        : len(results)
    ]:
        raise ValueError("Mismatched result set")
    for name, msgs, tools, gold in list(fixed_cases())[len(results) :]:
        guard()
        ids = tok.encode_chat(
            msgs, tools=tools, add_generation_prompt=True, reasoning_effort="off"
        )
        start = time.perf_counter()
        gen = engine.generate(
            ids,
            max_new_tokens=256 if tools else 512,
            stop_ids=tok.stop_ids,
            temperature=0,
        )
        parsed = parse_strict_tool_calls(gen.token_ids, tok)
        passed = parsed.protocol_valid and score(
            parsed.content, parsed.tool_calls, gold
        )
        results.append(
            dict(
                id=name,
                ok=passed,
                elapsed=time.perf_counter() - start,
                tokens=gen.n_gen_tokens,
                tps=gen.tok_per_s,
                reply=tok.decode(gen.token_ids, skip_special_tokens=False),
            )
        )
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(name, passed, gen.n_gen_tokens, flush=True)
    print(
        "GSM8K/BFCL exact",
        sum(x["ok"] for x in results[:12]),
        sum(x["ok"] for x in results[12:]),
    )


def gauntlet(engine, tok, label, seed):
    from eval import real_world_gauntlet as gt
    from topia.harness.sandbox import build_macos_seatbelt_profile
    import subprocess
    import tempfile
    from unittest.mock import patch

    # The upstream verifier imports generated code. Launch that subprocess under
    # the same Seatbelt policy used for the model's shell. Do not change graders.
    def isolated(ws, script, timeout_s=15):
        with tempfile.TemporaryDirectory() as td:
            profile = build_macos_seatbelt_profile(ws, Path(td))
            p = subprocess.run(
                [
                    "/usr/bin/sandbox-exec",
                    "-p",
                    profile,
                    sys.executable,
                    "-IS",
                    "-c",
                    script,
                ],
                capture_output=True,
                text=True,
                cwd=ws,
                timeout=timeout_s,
                env=dict(PATH="/usr/bin:/bin:/opt/homebrew/bin", TMPDIR=td, HOME=td),
            )
            if p.returncode:
                return False, [("runner_crash", False, p.stderr[-400:])]
            return True, json.loads(p.stdout.strip().splitlines()[-1])

    from topia.harness import loop

    search = loop.run_web_search

    def offline(**kwargs):
        kwargs["offline_stub"] = kwargs.get("offline_stub") or {}
        return search(**kwargs)

    generate = engine.generate if engine else None

    def guarded(*args, **kwargs):
        guard()
        return generate(*args, **kwargs)

    if engine:
        engine.generate = guarded
    with (
        patch.object(gt, "_run_hidden_py", isolated),
        patch.object(loop, "run_web_search", offline),
    ):
        if label == "selftest":
            return gt.run_self_test(seed)
        out = ROOT / "out" / label
        # A guard pause must not discard previously graded independent
        # domains. Each filtered run uses upstream budgets and workspaces.
        final = out / f"gauntlet_{label}_seed{seed}.json"
        if final.is_file():
            raise FileExistsError(final)
        rows = []
        base_tasks = gt.build_six_domain_gauntlet(42)
        for baseline, task in zip(
            base_tasks, gt.build_six_domain_gauntlet(seed), strict=True
        ):
            if (
                label.endswith("_variants")
                and baseline.prompt == task.prompt
                and baseline.setup_files == task.setup_files
            ):
                continue
            name = f"{label}_{task.task_id}"
            receipt = out / f"gauntlet_{name}_seed{seed}.json"
            if receipt.exists():
                result = json.loads(receipt.read_text())
                if result["engine"].get("backend") != engine.info()[
                    "backend"
                ] or result["engine"].get("revision") != engine.info().get("revision"):
                    raise ValueError("Inconsistent backend")
            else:
                guard()
                result = gt.run_gauntlet(
                    engine,
                    tok,
                    label=name,
                    seed=seed,
                    modes=("single",),
                    out_dir=out,
                    task_filter=[task.task_id],
                )
            (row,) = result["modes"]["single"]["rows"]
            assert row["task_id"] == task.task_id and result["seed"] == seed
            rows.append(row)
        aggregate = dict(
            label=label,
            seed=seed,
            engine=engine.info(),
            modes=dict(
                single=dict(
                    passed=f"{sum(int(r['passed']) for r in rows)}/{len(rows)}",
                    mean_score=round(sum(r["score"] for r in rows) / len(rows), 3),
                    rows=rows,
                )
            ),
        )
        final.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False))
        print("Completed", label, aggregate["modes"]["single"]["passed"], flush=True)
        return aggregate


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("label")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--suite", choices=["external", "gauntlet", "both"], default="both")
    a = ap.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", a.label):
        ap.error("Unsafe label")
    if a.label == "selftest":
        gauntlet(None, None, a.label, a.seed)
        sys.exit(0)
    admit()
    import mlx.core as mx

    mx.set_cache_limit(128 << 20)
    if a.model.is_dir():
        engine = tok = Competitor(a.model.resolve())
    else:
        from topia.engine.mlx_engine import MLXTopiaEngine

        tok = cal.load_topia_tokenizer(cal.KIT / "tokenizer")
        engine = MLXTopiaEngine(a.model.resolve())
    out = ROOT / "out" / a.label
    out.mkdir(parents=True, exist_ok=True)
    if a.suite != "gauntlet":
        external(engine, tok, out / "external.json")
    if a.suite != "external":
        guard()
        gauntlet(engine, tok, a.label, a.seed)
