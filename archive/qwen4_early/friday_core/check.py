"""Cold parity and measured shared-weight decoding on Topia, with no server."""

import argparse
import gc
import json
from pathlib import Path
import resource
import time
import numpy as np
import calibration as cal
import base as b
from backbone_compress_m5 import build_remapper_from_sub_to_orig
from topia.engine.mlx_engine import MLXTopiaEngine
from resources import guard, admit

mx = b.mx
PROBES = (
    "Explain why shadows move during the day.",
    "A box has 6 rows of 11 beads. How many beads?",
    "Résumé du texte en français : Le vent déplace les nuages.",
    "Complete the Python expression for a list of odd squares.",
    "Inspect the current directory and describe the text files.",
)


def prompts(tok):
    return [
        tok.encode_chat(
            [dict(role="user", content=q)],
            tools=b.DISJOINT_TOPIA_TOOLS if i == 4 else None,
        )
        for i, q in enumerate(PROBES)
    ]


def research_logits(model, remap, tok):
    result = []
    for prompt in prompts(tok):
        ids = mx.array([remap.encode_orig_ids_to_sub(prompt)], dtype=mx.int32)
        cache = model.make_cache()
        for x in (ids[:, :-1], ids[:, -1:]):
            lg = model.forward_step(
                x, cache, already_sub_ids=True, return_last_only=True
            )
            result.append(b.mx_to_np(lg[0, -1]).copy())
    return np.stack(result)


def check(path, speed=False):
    admit()
    mx.set_cache_limit(256 << 20)
    tok = cal.load_topia_tokenizer(cal.KIT / "tokenizer")
    m, man = b.load_cold_standalone_mlx_rcm(path)
    keep = b.mx_to_np(m.embed_mod.sub_to_orig, np.int64).tolist()
    remap = build_remapper_from_sub_to_orig(keep)
    fused = research_logits(m, remap, tok)
    np.testing.assert_array_equal(fused, research_logits(m, remap, tok))
    from precision import deployment_precision

    with deployment_precision():
        ref = research_logits(m, remap, tok)
    del m
    gc.collect()
    b.mx_clear_cache()
    guard()
    engine = MLXTopiaEngine(path)
    actual = []
    for prompt in prompts(tok):
        ids = engine._remap_prompt_ids(prompt)
        assert ids == remap.decode_sub_ids_to_orig(remap.encode_orig_ids_to_sub(prompt))
        cache = engine.new_cache()
        for x in (ids[:-1], ids[-1:]):
            lg = engine._forward_mx(mx.array([x], dtype=mx.int32), cache)
            actual.append(b.mx_to_np(lg[0, -1, mx.array(keep)]).copy())
    actual = np.stack(actual)
    gap = np.max(np.abs(ref - actual), axis=1)
    rel = np.linalg.norm(ref - actual, axis=1) / np.maximum(
        np.linalg.norm(ref, axis=1), 1e-9
    )
    top1 = ref.argmax(1) == actual.argmax(1)
    finite = bool(np.isfinite(ref).all() and np.isfinite(actual).all())
    metrics = dict(
        path=str(path),
        params=man["total_real_bf16_params"],
        deterministic=True,
        research_mode="deployment_precision",
        fused_top1_matches=int((fused.argmax(1) == actual.argmax(1)).sum()),
        fused_rel_l2=(
            np.linalg.norm(fused - actual, axis=1)
            / np.maximum(np.linalg.norm(actual, axis=1), 1e-9)
        ).tolist(),
        zero_input_error=engine.zero_input_max_abs_core_ops(),
        rel_l2=rel.tolist(),
        max_abs=gap.tolist(),
        top1_matches=int(top1.sum()),
        positions=len(ref),
        finite=finite,
    )
    metrics["parity"] = bool(
        finite and max(rel) <= 0.05 and top1.all() and metrics["zero_input_error"] == 0
    )
    print(metrics, flush=True)
    if not finite:
        raise ValueError("Invalid logits")
    if not speed or not metrics["parity"]:
        return metrics
    reasoning = cal.ROOT / "out" / (path.stem + ".m5.json")
    if not reasoning.exists() or not json.loads(reasoning.read_text()).get(
        "socratic_summary"
    ):
        raise RuntimeError(
            "Measure reasoning with battery.py before benchmarking speed"
        )
    mx.reset_peak_memory()
    for n in (1, 3):
        guard()
        start = time.perf_counter()
        replies = engine.generate_batch(
            prompts(tok)[:n], max_new_tokens=96, stop_ids=tok.stop_ids, temperature=0
        )
        elapsed = time.perf_counter() - start
        total = sum(len(r.token_ids) for r in replies)
        dt = max(r.decode_s for r in replies)
        metrics[f"B{n}"] = dict(
            tokens=total,
            decode_s=dt,
            elapsed=elapsed,
            decode_tps=total / max(dt, 1e-9),
            wall_tps=total / elapsed,
            texts=[tok.decode(r.token_ids) for r in replies],
        )
    metrics["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metrics["peak_metal_bytes"] = mx.get_peak_memory()
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--speed", action="store_true")
    args = p.parse_args()
    report = check(args.path.resolve(), args.speed)
    out = cal.ROOT / "out"
    out.mkdir(exist_ok=True)
    (out / (args.path.stem + ".parity.json")).write_text(json.dumps(report, indent=2))
    print({k: (v["decode_tps"] if k in ("B1", "B3") else v) for k, v in report.items()})
    if not report["parity"]:
        raise SystemExit("Parity gate failed")
