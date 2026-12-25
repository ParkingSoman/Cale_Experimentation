"""Run standalone U17D with the identical tokenized user turns from the parent."""

import sys
import json
import time
import signal
from ..hyper_mtp import is_exact_ngram_loop
from .. import DECOMP_DIR, HYPERLAB_OUT

import numpy as np
import mlx.core as mx

local = DECOMP_DIR.parent / "local_mac_lab" / "pillar2_lab"
sys.path.insert(0, str(local))
from mlx_rcm_runtime import (  # noqa: E402
    load_cold_standalone_mlx_rcm,
    load_qwen4_tokenizer,
    KIT_DEFAULT_DIR,
)

out = HYPERLAB_OUT / "trace_study_v1"
model, man = load_cold_standalone_mlx_rcm(
    next((local / "out/ckpts").glob("u17d_1*.safetensors"))
)
tok = load_qwen4_tokenizer(KIT_DEFAULT_DIR / "tokenizer")
remap = None
if model.is_core_bpe:
    from backbone_compress_m5 import build_remapper_from_sub_to_orig
    from mlx_qwen4_ops import mx_to_np

    remap = build_remapper_from_sub_to_orig(
        mx_to_np(model.embed_mod.sub_to_orig, np.int64).tolist()
    )
print("Standalone", man["total_B"], flush=True)


def batch(rows):
    # Feed remaining prompt tokens in lockstep with decoding. No padding tokens.
    seqs = [
        remap.encode_orig_ids_to_sub(r["prompt_ids"]) if remap else r["prompt_ids"]
        for r in rows
    ]
    gen = [[] for _ in rows]
    done = [None] * len(rows)
    cursor = min(map(len, seqs))
    x = mx.array([s[:cursor] for s in seqs], dtype=mx.int32)
    cache = model.make_cache()
    t = time.monotonic()
    signal.alarm(295)
    while not all(done):
        logits = model.forward_step(
            x, cache=cache, already_sub_ids=bool(remap), return_last_only=True
        )
        tokens = mx.argmax(logits[:, -1], axis=-1).tolist()
        for i, sub in enumerate(tokens):
            if cursor < len(seqs[i]):
                tokens[i] = seqs[i][cursor]
            elif not done[i]:
                orig = int(remap.sub_to_orig[sub]) if remap else sub
                if orig in (248046, 248044):
                    done[i] = "eos"
                else:
                    gen[i].append(orig)
                    if len(gen[i]) >= 2048:
                        done[i] = "cap_hit"
                    elif len(gen[i]) % 4 == 0 and is_exact_ngram_loop(gen[i], k=8):
                        done[i] = "repeat_ngram_loop"
        cursor += 1
        x = mx.array(tokens, dtype=mx.int32)[:, None]
    signal.alarm(0)
    elapsed = time.monotonic() - t
    print("batch", len(rows), elapsed, done, flush=True)
    return [
        dict(
            id=r["id"],
            prompt=r["prompt"],
            stop_reason=reason,
            gen_ids=g,
            n_gen=len(g),
            text=tok.decode(g, skip_special_tokens=False),
            batch_seconds=elapsed,
        )
        for r, g, reason in zip(rows, gen, done)
    ]


native = "--native" in sys.argv
label = "3bnative" if native else "3b"
for pack in (0, 1):
    rows = json.loads((out / f"test_parent_{pack}.json").read_text())
    if native:
        from qwen4_protocol_and_graders import encode_qwen4_user_ids

        for r in rows:
            r["prompt_ids"] = encode_qwen4_user_ids(
                tok, r["prompt"], reasoning_effort="off"
            )
    path = out / f"test_{label}_{pack}.json"
    res = json.loads(path.read_text()) if path.exists() else []
    for j in range(len(res), len(rows), 18):
        res.extend(batch(rows[j : j + 18]))
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(res))
        tmp.replace(path)
