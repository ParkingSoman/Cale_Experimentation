"""One bounded Studio stage per process. All model outputs are stored verbatim."""

import sys
import time
import json
import signal
import hashlib
from pathlib import Path
from .. import CKPT_ROOT, HYPERLAB_OUT
from ..hardware_profile import apply_metal_profile
from ..hyper_daemon import load_hyper_engine
from ..hyper_arena import generate_batch_prefix_shared

ROOT = Path(__file__).parent
OUT = HYPERLAB_OUT / "trace_study_v1"
EXPECTED = "161a17ffdc371b24cedf34cc48056e2475069e6b115ff912657652502c0bb6a6"
CHECKPOINTS = {
    "py0": "trace_v1_base",
    "py16": "trace_v1_python",
    "10b": "core_6b_redist_flat_b6_alldense",
    "6b": "core_6b_recovery_r2_fullh_a05",
}


def suite():
    raw = (ROOT / "frozen.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED
    return json.loads(raw)


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def generate(e, rows, path, batch=36):
    if path.exists():
        assert [r["prompt"] for r in json.loads(path.read_text())] == [
            r["prompt"] for r in rows
        ]
        return
    e.effort = "low"
    results = []
    for i in range(0, len(rows), batch):
        sub = rows[i : i + batch]
        pids = [
            e.tok.encode_chat(
                [dict(role="user", content=r["prompt"])],
                tools=None,
                add_generation_prompt=True,
            )
            for r in sub
        ]
        out = generate_batch_prefix_shared(
            e,
            pids,
            [2048] * len(sub),
            repeat_loop_k=8,
            enable_mtp_tail=True,
            verbose=True,
        )
        assert len(out) == len(sub)
        for pid, r, o in zip(pids, sub, out):
            results.append({**r, "prompt_ids": list(map(int, pid)), **o})
    save(path, results)
    print(
        "saved", path.name, len(results), sum(r["n_gen"] for r in results), flush=True
    )


def main():
    signal.alarm(295)
    stage, name = sys.argv[1:3]
    OUT.mkdir(parents=True, exist_ok=True)
    suite()
    apply_metal_profile(verbose=True)
    t = time.monotonic()
    e, parent, _ = load_hyper_engine(enable_mtp=True)
    if stage == "harvest":
        from .donors import prompts

        generate(e, prompts(name), OUT / f"donor_{name}.json", 24)
    elif stage == "score":
        from .donors import extract

        extract(e, name, OUT)
    elif stage == "build":
        from .build import build

        build(e, parent, name, OUT)
    elif stage in ("test", "regress", "stretch", "code"):
        if name != "parent":
            from ..fast_obs import load_sharded_packed_moe_fast

            ck = CKPT_ROOT / CHECKPOINTS.get(name, "trace_v1_" + name)
            load_sharded_packed_moe_fast(
                e.model, ck, parent_mlps=parent, free_parent_switch=False, verbose=True
            )
        if stage == "code":
            rows = [
                dict(id=r["id"], prompt=r["prompt"])
                for r in suite()
                if r["skill"] == "python"
            ]
            generate(e, rows, OUT / f"code_{name}.json")
        elif stage == "stretch":
            raw = (ROOT / "stretch.json").read_bytes()
            assert (
                hashlib.sha256(raw).hexdigest()
                == "7bca9cabd4dd603853927855d6254ea78bd8417639a0dd45dd38cb1f80a19c8c"
            )
            generate(
                e,
                [dict(id=c["id"], prompt=c["prompt"]) for c in json.loads(raw)],
                OUT / f"stretch_{name}.json",
            )
        elif stage == "test":
            for pack in map(int, sys.argv[3:] or [0, 1]):
                tasks = [
                    {k: r[k] for k in ("id", "prompt")}
                    for r in suite()
                    if r["pack"] == pack
                ]
                generate(e, tasks, OUT / f"test_{name}_{pack}.json")
        else:
            from ..hyper_arena import run_unified_eval_super_arena
            from .arena_tools import isolated_tools

            with isolated_tools():
                res = run_unified_eval_super_arena(
                    e,
                    tag="trace_v1_" + name,
                    model_label=name,
                    enable_mtp_tail=True,
                    verbose=True,
                )
            save(OUT / f"regress_{name}.json", res)
    else:
        raise ValueError(stage)
    print("DONE", stage, name, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    main()
