"""Offline single-model, two-turn gauntlet. Does not modify the frozen baseline."""

from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from contextlib import contextmanager
import fcntl
import sys
import time
import os

import admission
import gauntlet
from fast import Fast, BASE
from fast_export import reload_compact
from runtime import (
    GenerationResult,
    Limit,
    HERE,
    save,
    load,
    sha,
    parse_strict_tool_calls,
)

OUT = HERE / "out" / "neuron_tree"
END = 1797533186 + 14400
SPECIMEN = BASE / "search/original/rescue128/specimen/checkpoint"
CONFIG = dict(context=32768, cap=8192, effort="low", batch=1)


def steady():
    """Require measured stability on a warning after loading resident weights."""
    import mlx.core as mx
    import shutil
    import subprocess

    for attempt in range(5):
        p = admission.pressure()
        free, sw, pg = admission.state()
        print("pressure", int(time.time()), p, free, sw, pg, flush=True)
        if p == 2 and mx.get_active_memory() >= 10 << 30 and free >= 768 << 20:
            mx.clear_cache()
            time.sleep(3)
            f2, s2, p2 = admission.state()
            if (
                f2 >= 768 << 20
                and s2 == sw
                and p2 - pg < 32 << 20
                and admission.pressure() == 2
                and shutil.disk_usage(OUT).free > 2 << 30
            ):
                jobs = subprocess.check_output(
                    ["ps", "-axo", "pid=,rss=,comm="], text=True
                )
                busy = False
                for line in jobs.splitlines():
                    pid, rss, command = line.strip().split(None, 2)
                    if (
                        int(pid) != os.getpid()
                        and int(rss) > 1000000
                        and any(
                            k in command.lower()
                            for k in ("python", "ollama", "llama-server", "mlx_lm")
                        )
                    ):
                        busy = True
                if not busy:
                    print("stable resident warning", f2, s2 - sw, p2 - pg, flush=True)
                    return
        try:
            admission.check()
            return
        except RuntimeError as err:
            if "memory pressure" not in str(err) or p > 2 or attempt == 4:
                raise
            time.sleep(3)


@contextmanager
def worker():
    OUT.mkdir(exist_ok=True, parents=True)
    with (BASE / "native.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if os.getenv("TREE_WAIT") else fcntl.LOCK_NB))
        admission.install()
        gauntlet.guard = steady
        yield


def engine(name):
    if os.getenv("TREE_SLOTS"):
        from demand import cold

        e = cold(int(os.environ["TREE_SLOTS"]))
        e.identity["resident_slots"] = int(os.environ["TREE_SLOTS"])
    else:
        e = reload_compact(SPECIMEN) if name == "rescue128" else Fast()
    e.effort = CONFIG["effort"]
    return e


def repeated(tokens):
    # Only abort clear exact cycles. Never turn a truncated call into a successful one.
    if len(tokens) < 256 or len(tokens) % 32:
        return False
    return any(
        tokens[-size * max(8, 256 // size) :] == tokens[-size:] * max(8, 256 // size)
        for size in range(1, min(128, len(tokens) // 8) + 1)
    )


def repeated_exchange(steps, prompt):
    """Require three exact copies of the entire action and feedback since the prior prompt."""
    if len(steps) < 3:
        return False
    ps = [s["prompt_ids"] for s in steps[-3:]] + [prompt]
    if any(len(b) <= len(a) or b[: len(a)] != a for a, b in zip(ps, ps[1:])):
        return False
    parts = [b[len(a) :] for a, b in zip(ps, ps[1:])]
    return parts[0] == parts[1] == parts[2] and all(
        s["gen_ids"] == steps[-1]["gen_ids"] for s in steps[-3:]
    )


class LongRun:
    def __init__(self, e, until):
        self.e, self.tok, self.until = e, e.tok, until
        self.backend_name = e.backend_name
        self.steps = []
        self.prefix = []
        self.saved = None
        self.reuse = os.getenv("TREE_PREFIX") in ("1", "2")

    def generate(self, prompt_ids, *, max_new_tokens, **kw):
        import gc
        import mlx.core as mx

        gc.collect()
        memory = mx.get_active_memory()
        large = memory > 14 << 30
        print("live MiB", memory >> 20, "peak", mx.get_peak_memory() >> 20, flush=True)
        # Long transcripts already create a large live KV cache. Do not retain
        # another copy during prefill or decoding once the history is large.
        if len(prompt_ids) > (7168 if large else 12288):
            self.saved = None
            self.reuse = False
            mx.clear_cache()
        if repeated_exchange(self.steps, prompt_ids):
            print("Exact repeated action and feedback", flush=True)
            self.steps.append(
                dict(
                    prompt_ids=prompt_ids,
                    gen_ids=[],
                    errors=[],
                    text="",
                    prefill_s=0.0,
                    decode_s=0.0,
                    stop_reason="exchange_cycle",
                    reused=0,
                )
            )
            return GenerationResult(
                [], 0.0, 0.0, 0.0, len(prompt_ids), 0, self.e.backend_name, False
            )
        steady()
        if time.time() >= self.until:
            raise Limit("campaign time")
        n = min(max_new_tokens, CONFIG["context"] - len(prompt_ids))
        if n < 1:
            raise Limit("context budget")
        from importlib import import_module

        generation = import_module("mlx_lm.generate")
        generate = generation.generate_step
        halt = []
        prefix_used = 0

        def bounded(tokens, fn, **kwargs):
            nonlocal prefix_used
            if self.reuse:
                import copy

                def clone(source):
                    if os.getenv("TREE_PREFIX") != "2":
                        return copy.deepcopy(source)
                    import mlx.core as mx
                    from mlx.utils import tree_map

                    fresh = self.e.model.make_cache()
                    for old, new in zip(source, fresh, strict=True):
                        assert type(old) is type(new)
                        new.state = tree_map(
                            lambda x: mx.array(x) if isinstance(x, mx.array) else x,
                            old.state,
                        )
                    return fresh

                size = kwargs["prefill_step_size"]
                last = min(
                    4096 if large else 8192, (len(prompt_ids) - 1) // size * size
                )
                if (
                    self.saved is not None
                    and self.prefix == prompt_ids[: len(self.prefix)]
                    and last >= len(self.prefix)
                ):
                    try:
                        resumed = clone(self.saved)
                    except (TypeError, ValueError) as err:
                        print("Exact prefix unavailable", err, flush=True)
                        self.saved = None
                    else:
                        prefix_used = len(self.prefix)
                        tokens = tokens[prefix_used:]
                        kwargs["prompt_cache"] = resumed

                cache_source = kwargs["prompt_cache"]

                def snapshot(processed, total):
                    if (
                        processed
                        and last > prefix_used
                        and processed + prefix_used == last
                    ):
                        try:
                            cloned = clone(cache_source)
                        except (TypeError, ValueError) as err:
                            print("Keeping earlier prefix", err, flush=True)
                        else:
                            self.prefix = list(prompt_ids[:last])
                            self.saved = cloned

                kwargs["prompt_progress_callback"] = snapshot
            recent = []
            swap = admission.state()[1]
            for token, logprobs in generate(tokens, fn, **kwargs):
                recent.append(token)
                yield token, logprobs
                if len(recent) % 512 == 0:
                    _, current, _ = admission.state()
                    if admission.pressure() > 2 or current - swap > 256 << 20:
                        raise RuntimeError("critical pressure or sustained swap")
                    swap = current
                if repeated(recent) or time.time() >= self.until:
                    halt.append("cycle" if repeated(recent) else "time")
                    return

        with patch.object(generation, "generate_step", bounded):
            row = self.e.generate_batched([prompt_ids], batch_size=1, max_new_tokens=n)[
                0
            ]
        if halt:
            row["stop_reason"] = halt[0]
        row["reused"] = prefix_used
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
            self.e.backend_name,
            row["stop_reason"] == "eos",
        )


def evaluate(e, name, seed=73, tasks=(1,), until=END):
    folder = OUT / name / f"seed{seed}"
    signature = dict(
        config=CONFIG,
        model=e.identity,
        label=name,
        seed=seed,
        verifier=sha(HERE / "gauntlet.py"),
        tasks=sha(Path(gauntlet.gauntlet.__file__)),
    )
    if (folder / "settings.json").exists() and load(
        folder / "settings.json"
    ) != signature:
        raise ValueError("Stale results")
    save(folder / "settings.json", signature)

    def selected(items, start=0):
        for i, t in enumerate(items, start):
            if not hasattr(t, "task_id"):
                yield i, t
            elif i in tasks and time.time() < until:
                yield i, replace(t, max_new_tokens=CONFIG["cap"])

    with patch.object(gauntlet, "enumerate", selected, create=True):
        gauntlet.milestones(LongRun(e, until), folder, seed)
    save(folder / "memory.json", e.stats())
    for f in sorted(folder.glob("G*/result.json")):
        a = load(f)
        print(
            name,
            f.parent.name,
            a["passed"],
            [(t["verdict"]["passed"], t.get("error")) for t in a["turns"]],
            flush=True,
        )


if __name__ == "__main__":
    with worker():
        name = sys.argv[1]
        assert name in ("parent", "rescue128")
        evaluate(
            engine(name),
            os.getenv("TREE_LABEL", name),
            int(sys.argv[2]) if len(sys.argv) > 2 else 73,
            tuple(map(int, sys.argv[3:])) or (1,),
        )
