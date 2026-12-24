"""H100 live interventions and cold verification. No ranking receives evaluation data."""

import argparse
import gc
from pathlib import Path
from contextlib import contextmanager
import torch
from common import ROOT, OUT, US, digest, load, save, sha, checkpoint
from extract import GRID, order, smoke
from selection import pick
from h100 import (
    CACHE,
    Original,
    native_ple,
    Qwen4BF16Engine,
    enforce_exact_det,
)
from repair import byte_remapper
from export_rcm_from_h100 import build_core_bpe_keep_ids
from routed_subspace_core import CompressedCorePluginHooks

SHARED = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}
DATA = OUT / "inputs.json"
W = OUT / "weights"
SCRIPTS = [
    ROOT / "experiment.py",
    ROOT / "common.py",
    ROOT / "probes.py",
    US / "qwen4_protocol_and_graders.py",
    US / "stage_and_probe_qwen4.py",
    US / "phase52_dispatch_fusions_and_falsify.py",
    US / "peak_restore_deconfound_bf16.py",
    US / "oracle_35b_unified_ctx_wiener_bf16.py",
    ROOT / "topia/protocol/tool_parser.py",
    ROOT / "topia/protocol/tokenizer.py",
    ROOT / "extract.py",
    ROOT / "selection.py",
    ROOT / "export_rcm_from_h100.py",
    ROOT / "h100.py",
    ROOT / "repair.py",
    ROOT / "cold.py",
    ROOT / "diag_rebalance_confidence_xray_bf16.py",
    US / "bf16_fast_engine.py",
    US / "triton_blackwell_kernels.py",
    US / "routed_subspace_core.py",
]


@contextmanager
def vocabulary(engine, small):
    if not small:
        yield list
        return
    ids, _ = build_core_bpe_keep_ids(
        CACHE / "tokenizer-compat/tokenizer.json", None, protocol_only=True
    )
    remap = byte_remapper(ids)
    project = engine.project_logits_exact
    valid = torch.zeros(engine.V, dtype=torch.bool, device=engine.device)
    valid[ids] = True

    def restricted(h, exact_m1=True):
        return project(h, exact_m1=exact_m1).masked_fill(~valid, -torch.inf)

    engine.project_logits_exact = restricted
    try:
        yield remap
    finally:
        del engine.project_logits_exact


def evaluate(label, identity, generate, tok, remap, batch, full):
    dest = OUT / "remote" / (label + ".json")
    spec = dict(
        **identity,
        inputs=sha(DATA),
        runner=digest([sha(p) for p in SCRIPTS]),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        batch=batch,
        full=full,
    )
    log = load(dest) if dest.exists() else dict(spec=spec, rows={})
    if spec != log["spec"]:
        raise ValueError(f"stale result {dest}")
    rows = log["rows"]
    tests = load(DATA)["inputs"]
    for followup in (False, True):
        todo = [
            r
            for r in tests
            if bool(r["previous"]) == followup
            and r["id"] not in rows
            and (full or r["kind"] in ("probe", "trivia"))
        ]
        for i in range(0, len(todo), batch):
            group = todo[i : i + batch]
            ids = []
            for r in group:
                seq = r["ids"]
                if followup:
                    # Re-render the actual assistant response as literal user-visible text.
                    from topia.protocol.tokenizer import load_topia_tokenizer

                    t = load_topia_tokenizer(CACHE)
                    first = rows[r["previous"]]
                    from topia.protocol.tool_parser import parse_strict_tool_calls

                    msg = parse_strict_tool_calls(first["tokens"], t).content.strip()
                    seq = t.encode_chat(
                        [
                            dict(role="user", content=r["first"]),
                            dict(role="assistant", content=msg),
                            dict(role="user", content=r["followup"]),
                        ]
                    )
                ids.append(seq)
            mapped = list(map(remap, ids))
            caps = [r["cap"] for r in group]
            results = generate(mapped, caps)
            for r, orig, inp, (tokens, stopped) in zip(
                group, ids, mapped, results, strict=True
            ):
                rows[r["id"]] = dict(
                    prompt_ids=orig, remapped=inp, tokens=tokens, stopped=stopped
                )
            save(dest, log)
    print(label, len(rows), flush=True)


def arms():
    yield "parent", False, None, False, None
    yield "ple_off", False, None, False, None
    yield "shared", False, None, True, None
    yield "vocab", True, None, False, None
    yield "shared_vocab", True, None, True, None
    for e, c in GRID:
        # Matched single-factor and combined interventions. Endpoints already isolate a cut.
        yield f"full_vocab_{e}x{c}", False, (e, c), False, "aimer"
        if 8 < e < 256:
            yield f"expert_only_{e}", False, (e, 512), False, "aimer"
            yield f"channel_only_{c}", False, (256, c), False, "aimer"
        for mode in ("aimer", "random", "reverse"):
            yield f"{mode}_{e}x{c}", True, (e, c), False, mode
        yield f"shared_{e}x{c}", True, (e, c), True, "aimer"


def live(start, stop, gram):
    src = load(W / "source.json")
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    if getattr(engine, "ple_absorber", None) is not None:
        raise ValueError("Refuse fitted PLE substitutes")
    native = None
    grid = (
        list(arms())
        if not gram
        else [
            (f"gram_{e}x{c}", True, (e, c), False, "gram") for e, c in GRID if c < 512
        ]
    )
    ranks = {}
    for label, small, shape, adjust, mode in grid[start:stop]:
        if label == "parent":
            native = native_ple(engine)
            parent = dict(src)
            for shard in sorted((ROOT / "ple").glob("*.safetensors")):
                parent[shard.name] = sha(shard)
            if len(parent) - len(src) != 10:
                raise ValueError("unverified PLE shards")
        else:
            native = None
        if shape and mode not in ranks:
            ranks[mode] = [
                order(bank, mode, i) for i, bank in enumerate(engine.moe_bf16)
            ]
        ops = {}
        # For large restorations, stream the original banks from host RAM to avoid double residency.
        offload = shape and shape[0] * shape[1] > 8192
        try:
            if shape:
                for i, bank in enumerate(engine.moe_bf16):
                    op = pick(bank, ranks[mode][i], shape, "restricted")
                    if offload:
                        bank.cpu()
                    ops[i] = op
            hook = (
                Original(engine, native)
                if native is not None
                else CompressedCorePluginHooks(
                    label, engine, core_ops=ops, sh_scales=SHARED if adjust else {}
                )
            )

            def generate(inputs, caps, hook=hook):
                _, tokens, meta, _, _ = engine.greedy_generate_batch(
                    inputs, caps, hooks=hook, exact_m1=True
                )
                if isinstance(hook, Original) and not hook.calls:
                    raise RuntimeError("missing native PLE")
                return [
                    (t, s == "eos")
                    for t, s in zip(tokens, meta["stop_reasons"], strict=True)
                ]

            with vocabulary(engine, small) as remap:
                evaluate(
                    label,
                    dict(
                        backend="live_h100",
                        checkpoint=digest(parent if native is not None else src),
                        label=label,
                        small=small,
                        shape=list(shape) if shape else None,
                        adjust=adjust,
                        mode=mode,
                    ),
                    generate,
                    engine.tokenizer,
                    remap,
                    1 if native is not None else 8,
                    mode in ("aimer", None) and (small or not shape),
                )
            del hook, generate
        finally:
            ops.clear()
            gc.collect()
            torch.cuda.empty_cache()
            if offload:
                for bank in engine.moe_bf16:
                    bank.to(engine.device)


def cold(path):
    from cold import Cold
    from stage_and_probe_qwen4 import load_qwen4_tokenizer

    model = Cold(path, torch.device("cuda"))
    ident = checkpoint(path)
    if path.with_suffix(".receipt.json").exists():
        receipt = load(path.with_suffix(".receipt.json"))
        if any(v != receipt[k] for k, v in ident.items()):
            raise ValueError("hash mismatch")
    tok = load_qwen4_tokenizer(CACHE)
    model.attach_tokenizer_remapper(tok)

    def generate(inputs, caps):
        tokens, _ = model.generate_greedy(inputs[0], max_new_tokens=caps[0])
        return [(tokens, len(tokens) < caps[0])]

    evaluate(
        "cold_" + path.stem,
        dict(backend="cold_h100", **ident),
        generate,
        tok,
        model.remap_ids,
        1,
        True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=5)
    parser.add_argument("--gram", action="store_true")
    a = parser.parse_args()
    if (
        not (
            0 <= a.start < a.stop <= (3 if a.gram else len(list(arms())))
            and a.stop - a.start <= 5
        )
        and not a.cold
    ):
        raise ValueError("review every five iterations")
    smoke()
    enforce_exact_det(0)
    if torch.cuda.mem_get_info()[0] < 75 * (1 << 30):
        raise RuntimeError("H100 occupied")
    with torch.no_grad():
        if a.cold:
            cold(a.cold)
        else:
            live(a.start, a.stop, a.gram)
