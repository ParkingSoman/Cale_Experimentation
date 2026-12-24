"""Live paired controls using the unmodified local backbone and the retained export."""

import argparse
from pathlib import Path
import importlib.metadata
from common import OUT, KIT, TOPIA, save, load, sha, checkpoint
from audit_weights import BACKBONE, MODEL
from measure import cases, score, messages, provenance, load_topia_tokenizer, summary
from resources import admit, guard


def run(label):
    admit()
    from topia.engine.mlx_engine import MLXTopiaEngine
    import mlx.core as mx

    mx.set_cache_limit(128 << 20)
    ident = checkpoint(MODEL)
    audit = load(OUT / "weights_audit.json")
    if (
        audit["mismatch"]
        or any(audit[k] != v for k, v in ident.items())
        or sha(BACKBONE) != audit["backbone"]
    ):
        raise ValueError("Backbone audit failed")
    full = "vocab" in label
    adjust = "shared" in label
    spec = dict(
        **provenance(),
        backend="live_m5",
        runner=sha(Path(__file__)),
        runtime=sha(TOPIA / "topia/engine/mlx_engine.py"),
        mlx=importlib.metadata.version("mlx"),
        base=ident,
        backbone=audit["backbone"],
        small=not full,
        adjust=adjust,
        batch=8,
        full=False,
        shape=[256, 16],
        mode="aimer",
        equivalent_params=ident["params"]
        + (2048 * 2 * (248320 - 32768) if full else 0),
    )
    path = OUT / "graded" / f"m5_{label}.json"
    result = load(path) if path.exists() else dict(spec=spec, rows={})
    if spec != result["spec"]:
        raise ValueError("Cannot resume altered configuration")
    engine = MLXTopiaEngine(MODEL)
    tok = load_topia_tokenizer(KIT)
    if adjust:
        for i, scale in enumerate((0.5, 0.25, 0, 0)):
            layer = engine.layers[i]
            layer["sh_down_proj"] = (
                layer["sh_down_proj"].astype(mx.float32) * scale
            ).astype(mx.bfloat16)
    if full:
        weights = mx.load(str(BACKBONE))
        engine.embed_w = weights["model.language_model.embed_tokens.weight"]
        engine.lm_w = weights["lm_head.weight"]
        engine.embed_is_corebpe = engine.lm_is_corebpe = False
        engine._corebpe_o2sub_orig = None
        del weights
    if engine.zero_input_max_abs_core_ops() != 0:
        raise ValueError("zero input failed")
    rows = result["rows"]
    for followup in (False, True):
        group = [
            c
            for c in cases()
            if c["kind"] in {"probe", "trivia"} and bool(c.get("previous")) == followup
        ]
        for i in range(0, len(group), spec["batch"]):
            batch = group[i : i + spec["batch"]]
            if all(c["id"] in rows for c in batch):
                continue
            guard()
            turns = [messages(c, rows) for c in batch]
            prompts = [tok.encode_chat(m, reasoning_effort="off") for m in turns]
            caps = {c["cap"] for c in batch}
            if len(caps) != 1:
                raise ValueError("unequal token budgets")
            gens = engine.generate_batch(
                prompts, max_new_tokens=caps.pop(), temperature=0, stop_ids=tok.stop_ids
            )
            for c, m, ids, g in zip(batch, turns, prompts, gens, strict=True):
                rows[c["id"]] = dict(
                    messages=m,
                    prompt_ids=ids,
                    remapped=engine._remap_prompt_ids(ids),
                    kind=c["kind"],
                    **score(c, g.token_ids, g.stopped_by_eos, tok),
                )
            result["summary"] = summary(rows)
            save(path, result)
            print(label, len(rows), result["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=["base", "shared", "vocab", "shared_vocab"])
    run(parser.parse_args().label)
