"""Freeze and measure one real, ragged, resident Qwen4 at a time."""

import argparse
from pathlib import Path
from functools import partial
from unittest.mock import patch
from collections import defaultdict
import time
import hashlib
import gc
import numpy as np
import mlx.core as mx
from fast import Fast, backend, ROOT
from tree_run import worker, steady, save, sha, load, OUT
from tree_choice import measure, pairs
from runtime import run as dialogue_suite
from trials import suite
from rung_pack import pack
from rung_fold import fit, selection, carriers, histories
from rung_math import HOME, BUDGETS, RULES
from rung_rank import RANK


def resident():
    backend(ROOT)
    import mlx_vlm.utils as v

    with patch.object(
        v, "load_model_weights", partial(v.load_model_weights, lazy=True)
    ):
        e = Fast()
    e.effort = "off"
    return e


def digest(tensors):
    h = hashlib.sha256()
    for k, x in sorted(tensors.items()):
        h.update(str((k, x.shape, x.dtype)).encode())
        h.update(
            memoryview(np.ascontiguousarray(np.asarray(x.view(mx.uint8)))).cast("B")
        )
    return h.hexdigest()


def build(rule, cut, arm, dest, *, override=None, bits=4, hook=None):
    mask = selection(rule, cut) if override is None else override
    assert mask.shape == (40, 256, 512) and mask.dtype == bool
    assert int(mask.sum()) == int(mask.size * cut / 100)
    parent = arm in ("direct", "shuffled")
    parents = carriers(mask, arm == "shuffled") if parent else None
    hist = histories() if parent else None
    extra = np.zeros((40 * 256, 2048), "f")
    e = resident()
    tick = time.monotonic()
    from rung_stream import Stream

    stream = Stream(e.model.model, probe=hook is not None) if arm != "delete" else None
    layers = e.model.model.layers
    for i, b in enumerate(layers):
        steady()
        sw = b.mlp.switch_mlp
        if hook is not None:
            hook.before(i, b, stream)
        if arm == "delete":
            from rung_delete import delete

            writes, bias, deltas = delete(sw, mask[i])
        else:
            writes, bias, deltas = fit(
                i,
                sw,
                mask[i],
                parents[i] if parent else None,
                hist,
                z=stream.step(i, b),
                legacy=override is None,
            )
        for key, v in deltas.items():
            extra[key] += v
        op = pack(sw, mask[i], writes, bias, bits=bits)
        if hook is not None:
            hook.after(i, b, op)
        b.mlp["switch_mlp"] = op
        del sw, writes, bias, deltas
        mx.clear_cache()
        print(
            "packed",
            i,
            round(time.monotonic() - tick, 2),
            mx.get_active_memory() >> 20,
            flush=True,
        )
    if not np.isfinite(extra).all():
        raise ArithmeticError("parent updates")
    banks = []
    for i, b in enumerate(layers):
        op = b.mlp.switch_mlp
        t = op.tensors
        if parent:
            t["bias"] = (t["bias"] + mx.array(extra[i * 256 : (i + 1) * 256])).astype(
                mx.float16
            )
        mx.eval(*t.values())
        if not mx.all(mx.isfinite(t["bias"])).item():
            raise ArithmeticError(i)
        banks.append(
            dict(
                sha=digest(t),
                bytes=sum(x.nbytes for x in t.values()),
                width=int((~mask[i]).sum()),
                padding=int((-int((~mask[i]).sum())) % 64),
            )
        )
    rec = (
        load(RANK / "masks.json")["report"][str(cut)]
        if override is None
        else dict(
            sha=hashlib.sha256(mask.tobytes()).hexdigest(),
            text=35037607076 - int(mask.sum()) * 6144,
            ple=20480458752,
        )
    )
    proof = dict(
        rule=rule,
        cut=cut,
        arm=arm,
        mask=rec["sha"],
        banks=banks,
        ranking=sha(RANK / "masks.json"),
        source={
            f.name: sha(f)
            for f in sorted(Path(__file__).parent.glob("rung_*.py"))
            if f.stem
            in (
                "rung_run",
                "rung_pack",
                "rung_fold",
                "rung_stream",
                "rung_cache",
                "rung_delete",
            )
        },
        parameters=rec["text"] + rec["ple"] + extra.size,
        padding=sum(b["padding"] for b in banks) * 6144,
        bank_bytes=sum(b["bytes"] for b in banks),
        ancestor_writes=int((extra != 0).any(1).sum()),
    )
    if override is not None:
        proof.update(down_bits=bits, ridge="original-width")
    if hook is not None:
        proof["endpoints"] = hook.finish()
        proof["parameters"] += proof["endpoints"]["additional_parameters"]
    e.identity.update(fold=proof)
    freeze(dest, e.identity)
    return e


def freeze(folder, obj):
    p = folder / "frozen.json"
    if p.exists() and load(p) != obj:
        # A scratch-cache change may coincide with an identical numerical model.
        from copy import deepcopy

        old, new = load(p), deepcopy(obj)
        if "fold" not in old or "fold" not in new:
            raise ValueError("Changed frozen model")
        old["fold"].pop("source")
        new["fold"].pop("source")
        if old != new:
            raise ValueError("Changed frozen model")
        save(folder / ("rebuild-" + sha(Path(__file__))[:12] + ".json"), obj)
        obj.update(load(p))
        return
    save(p, obj)
    print("frozen", folder, sha(p), flush=True)


def score(rows):
    groups = defaultdict(list)
    for q in rows:
        groups[q["kind"], q["pair"]].append(q["margin"])
    ans = {}
    for name in ("solve", "retrieve"):
        m = np.array([a for (k, _), a in groups.items() if k == name])
        if m.size:
            assert m.shape[1] == 2 and np.isfinite(m).all()
            ans[name] = dict(
                pairs=len(m),
                correct=int((m.mean(1) > 0).sum()),
                both=int((m.min(1) > 0).sum()),
                margin=float(m.mean()),
            )
    return ans


def choices(e, dest, short=False):
    questions = list(pairs())
    assert questions == load(OUT / "gold/settings.json")["cases"]
    if short:
        questions = [r for i, r in enumerate(questions) if i % 16 < 2]
    p = dest / ("screen.json" if short else "paired.json")
    rows = load(p) if p.exists() else []
    assert len(rows) <= len(questions)
    for q, r in zip(questions, rows):
        assert all(r[k] == v for k, v in q.items())
    for i, q in enumerate(questions[len(rows) :], len(rows)):
        if i % 20 == 0:
            steady()
        rows.append(measure(e, q))
        if len(rows) % 2 == 0:
            save(p, rows)
    result = score(rows)
    print(dest, result, flush=True)
    save(p.with_suffix(".summary.json"), result)


def main(args):
    dest = HOME / "runs" / f"{args.cut}-{args.rule}-{args.arm}"
    if args.arm == "parent":
        e = resident()
        freeze(dest, e.identity)
    else:
        e = build(args.rule, args.cut, args.arm, dest)
    gc.collect()
    if args.test in ("work", "gauntlet", "all"):
        from rung_long import long_work

        long_work(
            e,
            dest,
            args.tasks if args.test == "work" else (4, 6, 5, 3, 2, 1),
            args.seed,
        )
    if args.test in ("merit", "short", "all"):
        from rung_merit import assess

        assess(e, dest, short=args.test == "short")
    if args.test in ("screen", "paired", "all"):
        choices(e, dest, args.test == "screen")
    if args.test in ("pilot", "all"):
        cases = suite("pilot")
        dialogue_suite(e, dest / "pilot", cases, arms=(True,))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("cut", type=lambda x: next(i for i in BUDGETS if i == float(x)))
    p.add_argument("rule", choices=RULES)
    p.add_argument("arm", choices=["parent", "delete", "sibling", "direct", "shuffled"])
    p.add_argument(
        "test",
        choices=[
            "work",
            "merit",
            "short",
            "screen",
            "paired",
            "pilot",
            "gauntlet",
            "all",
        ],
    )
    p.add_argument("--tasks", type=int, nargs="+", choices=range(1, 7), default=(4,))
    p.add_argument("--seed", type=int, default=73)
    return p.parse_args()


if __name__ == "__main__":
    with worker():
        main(parse())
