#!/usr/bin/env python3
"""35B Parent Ground-Truth `PLE=ON` Bug Isolation & Verification (`nt_ple_parent_verify.py`).

Uses the untouched 35B Parent with exact unmodified `L01.ple` (`PLE=ON`, 0 approximations) to:
  1. `--part bug`:
       - Pinpoint the exact layer/component causing the `prefill_step_size=512` vs `4096` divergence
         (L00, L01.ple, L01, L02, L03, L04, final logits) on the 902-token multi-turn prompt.
       - Pinpoint the exact layer/component causing the `B=5` vs `B=1` (`nt_warp_eval`) vs
         `B=1` (`fast.py`) divergence on the 5 smoke prompts under `PLE=ON`.
       - Verify `ple.rows_read > 0` on every step.
  2. `--part gate`:
       - Run full Parent `PLE=ON` Gate-0: parity checks + Blind `D1-D5` (`T=0.0`, `max_turns=12`)
         + Exact-Copy / Digit-Echo sanity check.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

OUT_DIR = THIS_DIR / "out/neuron_tree/nt_fast/ple_audit"


def _build_902tok_prompt(tok) -> List[int]:
    from nt_help_menu_harness import ALL_TOOL_DECLS

    msgs = [
        {
            "role": "user",
            "content": (
                "The workspace contains `items.json` and a buggy Python script `process.py` that skips "
                "the last number when printing items and computing their sum. Fix `process.py`, run it "
                "to verify it prints all numbers including the last one and the correct total, and report the total."
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": "Let me read items.json and process.py first to inspect the code and data.",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "items.json"}}},
                {"id": "c2", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "process.py"}}},
            ],
        },
        {"role": "tool", "name": "files", "tool_call_id": "c1", "content": '{\n  "items": [10, 20, 30, 40]\n}'},
        {
            "role": "tool",
            "name": "files",
            "tool_call_id": "c2",
            "content": "import json\ndata = json.load(open('items.json'))\nvals = data['items'][:-1]\nfor x in vals:\n    print(x)\nprint('TOTAL:', sum(vals))\n",
        },
        {
            "role": "assistant",
            "reasoning_content": "Let me run process.py.",
            "content": "",
            "tool_calls": [
                {"id": "c3", "type": "function", "function": {"name": "python", "arguments": {"code": "process.py"}}},
            ],
        },
        {
            "role": "tool",
            "name": "python",
            "tool_call_id": "c3",
            "content": (
                "exit=1\nSTDERR:\nTraceback (most recent call last):\n"
                '  File "_run_ws_tmp.py", line 1, in <module>\n'
                "    process.py\n"
                "    ^^^^^^^\n"
                "NameError: name 'process' is not defined"
            ),
        },
    ]
    return tok.encode_chat(msgs, tools=ALL_TOOL_DECLS, add_generation_prompt=True, preserve_thinking=True)


def _trace_prefill_layers(e, pid: List[int], step_sz: int) -> Dict[str, Any]:
    """Run chunked prefill on `pid` (B=1) and capture exact outputs at L00, L01.ple, L01, L02, L03, L04, logits."""
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.language import _create_qwen3_5_attention_mask, q35_language
    _create_qwen3_5_ssm_mask = q35_language._create_qwen3_5_ssm_mask

    model = e.model
    inner = model.model
    cache = model.make_cache()
    if hasattr(model, "_rope_deltas"):
        model._rope_deltas = None

    ids_full = mx.array(np.asarray(pid, dtype=np.int32)[None, :])
    T = len(pid)
    traces: Dict[str, List[np.ndarray]] = {k: [] for k in ("L00", "L01_ple", "L01", "L02", "L03", "L04", "L39")}
    ple_rows_total = 0

    pos = 0
    last_logits = None
    while pos < T:
        ed = min(T, pos + step_sz)
        x_chunk = ids_full[:, pos:ed]
        e.ple.rows_read = 0

        # Manually mirror Qwen4ExpModel.__call__ so we can inspect exact intermediate activations!
        h = inner.embed_tokens(x_chunk)
        h = mx.tile(h, (1, 1, inner.args.hc_count))
        fa_mask = _create_qwen3_5_attention_mask(h, cache[inner.fa_idx])
        ssm_mask = _create_qwen3_5_ssm_mask(h, cache[inner.ssm_idx])

        # Compute position_ids matching Qwen4ExpModel
        offset = cache[inner.fa_idx].offset
        pos_1d = mx.arange(offset, offset + (ed - pos), dtype=mx.int32)
        position_ids = mx.broadcast_to(pos_1d[None, None, :], (3, 1, ed - pos))

        for li, (layer, lcache) in enumerate(zip(inner.layers, cache)):
            lmask = ssm_mask if layer.is_linear else fa_mask
            if "ple" in layer:
                layer.ple.ple_embedding.schedule_host_inputs(x_chunk, lcache)
                ple_out = layer.ple(h, x_chunk, lcache, lmask)
                mx.eval(ple_out)
                traces["L01_ple"].append(np.asarray(ple_out.astype(mx.float32))[0])
                h = h + ple_out
            # Run rest of layer (attn + mlp) directly
            mixed, hyper_input, inj = layer.attn_hyper_connection(h)
            if layer.is_linear:
                br = layer.linear_attn(mixed, mask=lmask, cache=lcache)
            else:
                br = layer.self_attn(mixed, mask=lmask, cache=lcache, position_ids=position_ids)
            h = hyper_input + (br[..., None, :] * inj[..., None]).reshape(*hyper_input.shape)

            mixed, hyper_input, inj = layer.mlp_hyper_connection(h)
            br = layer.mlp(mixed)
            h = hyper_input + (br[..., None, :] * inj[..., None]).reshape(*hyper_input.shape)

            if li in (0, 1, 2, 3, 4, 39):
                mx.eval(h)
                traces[f"L{li:02d}"].append(np.asarray(h.astype(mx.float32))[0])

        ple_rows_total += int(e.ple.rows_read)
        mx.eval([c.state for c in cache])
        if ed == T:
            # Final norm + lm_head on last token (matching Qwen4ExpModel)
            h_last = h[:, -1:, :]
            h_final = inner.hyper_connection_mixer(h_last)
            if hasattr(model, "lm_head") and model.lm_head is not None and not inner.args.tie_word_embeddings:
                logits = model.lm_head(h_final)
            else:
                logits = inner.embed_tokens.as_linear(h_final)
            mx.eval(logits)
            last_logits = np.asarray(logits[0, -1, :].astype(mx.float32))
        pos = ed

    out_np = {k: np.concatenate(v, axis=0) for k, v in traces.items()}
    return dict(traces=out_np, last_logits=last_logits, ple_rows=ple_rows_total)


def _check_chunk_bug(e) -> Dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    e._ple_off = False
    e.effort = "low"
    pid = _build_902tok_prompt(e.tok)
    print(f"\n=== [Bug Check 1: Prefill Chunk 512 vs 4096 Layer-by-Layer] len={len(pid)} ===", flush=True)

    # First verify model's own forward (generate_step) chunk=512 vs 4096
    def _run_gen(step_sz: int):
        cache = e.model.make_cache()
        if hasattr(e.model, "_rope_deltas"):
            e.model._rope_deltas = None
        rows = 0

        def step_fn(x, cache):
            nonlocal rows
            e.ple.rows_read = 0
            logits = e.model(x, cache=cache, logits_to_keep=1).logits
            assert e.ple.rows_read > 0, f"PLE inactive! rows_read={e.ple.rows_read}"
            rows += int(e.ple.rows_read)
            return logits

        toks, lps = [], []
        for tok_id, lp in generate_step(
            mx.array(pid, mx.int32), step_fn, prompt_cache=cache, max_tokens=10, prefill_step_size=step_sz
        ):
            toks.append(int(tok_id))
            lps.append(np.asarray(lp.astype(mx.float32)))
        mx.synchronize()
        return toks, lps, rows

    t512, lp512, r512 = _run_gen(512)
    t4096, lp4096, r4096 = _run_gen(4096)
    step0_diff = float(np.max(np.abs(lp512[0] - lp4096[0])))
    max10_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(lp512, lp4096)))
    print(
        f"  [generate_step] 512 vs 4096: exact_10={t512 == t4096} step0_max_diff={step0_diff:.5f} "
        f"max10_diff={max10_diff:.5f} rows=({r512},{r4096})",
        flush=True,
    )

    # Now trace layer-by-layer to pinpoint WHICH layer diverges across the t=512 boundary!
    tr512 = _trace_prefill_layers(e, pid, step_sz=512)
    tr4096 = _trace_prefill_layers(e, pid, step_sz=4096)

    layer_diffs: Dict[str, Any] = {}
    for k in ("L00", "L01_ple", "L01", "L02", "L03", "L04", "L39"):
        a, b = tr512["traces"][k], tr4096["traces"][k]
        d_pre = float(np.max(np.abs(a[:512] - b[:512])))
        d_bnd = float(np.max(np.abs(a[512:528] - b[512:528])))
        d_post = float(np.max(np.abs(a[512:] - b[512:])))
        d_last = float(np.max(np.abs(a[-1] - b[-1])))
        rel_last = float(np.linalg.norm(a[-1] - b[-1]) / max(np.linalg.norm(b[-1]), 1e-8))
        layer_diffs[k] = dict(pre512=round(d_pre, 6), bnd_512_528=round(d_bnd, 6), post512=round(d_post, 6), last_abs=round(d_last, 6), last_rel=round(rel_last, 6))
        print(
            f"  [Layer {k:7s}] pre512={d_pre:.6f} | bnd[512:528]={d_bnd:.6f} | post512={d_post:.6f} | last_abs={d_last:.6f} (rel={rel_last:.6f})",
            flush=True,
        )

    # Also check exact manual logits diff vs generate_step step0!
    manual_logit_diff = float(np.max(np.abs(tr512["last_logits"] - tr4096["last_logits"])))
    print(f"  [Manual Prefill Last Logits] max_abs_diff={manual_logit_diff:.5f} top1=({int(np.argmax(tr512['last_logits']))}, {int(np.argmax(tr4096['last_logits']))})", flush=True)

    return dict(
        prompt_len=len(pid),
        generate_step_exact_10=bool(t512 == t4096),
        step0_max_lp_diff=round(step0_diff, 5),
        max10_lp_diff=round(max10_diff, 5),
        toks_512=t512,
        toks_4096=t4096,
        rows_512=r512,
        rows_4096=r4096,
        layer_diffs=layer_diffs,
        manual_logit_diff=round(manual_logit_diff, 5),
    )


def _check_batch_bug(e) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_instant_fold_m5 import SMALL_SMOKE_TESTS as SMALL_SMOKE_PROMPTS
    from nt_warp_eval import (
        _generate_one_batch_mlx,
        _resolve_pad_id,
        _to_batch_cache,
        build_left_padded_batch,
    )

    e._ple_off = False
    e.effort = "low"
    pids = [e.tok.encode_chat([dict(role="user", content=it["prompt"])]) for it in SMALL_SMOKE_PROMPTS]
    lens = [len(p) for p in pids]
    pad_id = _resolve_pad_id(e)
    print(f"\n=== [Bug Check 2: B=5 vs B=1 (nt_warp_eval) vs B=1 (fast.py) on 35B Parent PLE=ON] ===", flush=True)
    print(f"  prompt lens={lens} pad_id={pad_id}", flush=True)

    # 1. Exact prefill-logit comparison: B=5 left-padded vs B=1 unpadded (no decode yet!)
    pref_np, left_pad = build_left_padded_batch(pids, pad_id=pad_id)
    cache_b5 = [_to_batch_cache(c, left_pad) for c in e.model.make_cache()]
    if hasattr(e.model, "_rope_deltas"):
        e.model._rope_deltas = None
    e.ple.rows_read = 0
    logits_b5 = e.model(mx.array(pref_np, dtype=mx.int32), cache=cache_b5, logits_to_keep=1).logits[:, -1, :]
    mx.eval(logits_b5)
    rows_b5 = int(e.ple.rows_read)
    l_b5_np = np.asarray(logits_b5.astype(mx.float32))

    # Also test step-1 decode logits (after 1 greedy token) in B=5 vs B=1!
    nxt_b5 = mx.argmax(logits_b5, axis=-1).astype(mx.int32)
    mx.eval(nxt_b5)
    from nt_warp_eval import _finalize_ssm_caches
    _finalize_ssm_caches(cache_b5)
    logits_b5_s1 = e.model(nxt_b5[:, None], cache=cache_b5, logits_to_keep=1).logits[:, -1, :]
    mx.eval(logits_b5_s1)
    l_b5_s1_np = np.asarray(logits_b5_s1.astype(mx.float32))
    del cache_b5

    prefill_rows = []
    for bi, (it, pid) in enumerate(zip(SMALL_SMOKE_PROMPTS, pids)):
        c1 = e.model.make_cache()
        if hasattr(e.model, "_rope_deltas"):
            e.model._rope_deltas = None
        e.ple.rows_read = 0
        l1 = e.model(mx.array(np.asarray(pid, dtype=np.int32)[None, :]), cache=c1, logits_to_keep=1).logits[:, -1, :]
        mx.eval(l1)
        l1_np = np.asarray(l1.astype(mx.float32))[0]
        n1 = mx.argmax(l1, axis=-1).astype(mx.int32)
        mx.eval(n1)
        l1_s1 = e.model(n1[:, None], cache=c1, logits_to_keep=1).logits[:, -1, :]
        mx.eval(l1_s1)
        l1_s1_np = np.asarray(l1_s1.astype(mx.float32))[0]
        del c1

        d0 = float(np.max(np.abs(l_b5_np[bi] - l1_np)))
        d1 = float(np.max(np.abs(l_b5_s1_np[bi] - l1_s1_np)))
        top0_eq = int(np.argmax(l_b5_np[bi])) == int(np.argmax(l1_np))
        top1_eq = int(np.argmax(l_b5_s1_np[bi])) == int(np.argmax(l1_s1_np))
        row = dict(id=it["id"], len=len(pid), left_pad=left_pad[bi], step0_max_diff=round(d0, 5), step1_max_diff=round(d1, 5), top0_eq=top0_eq, top1_eq=top1_eq)
        prefill_rows.append(row)
        print(
            f"  [Prefill/S1 {it['id']:17s}] pad={left_pad[bi]:2d} | s0_diff={d0:.5f} (top0_eq={top0_eq}) | s1_diff={d1:.5f} (top1_eq={top1_eq})",
            flush=True,
        )

    # 2. Full 64-token rollout comparison: B=5 vs B=1 (nt_warp_eval) vs B=1 (fast.py)
    r_b5 = _generate_one_batch_mlx(e, pids, [64] * len(pids), prefill_step_size=512, verbose=False)
    r_b1w = [_generate_one_batch_mlx(e, [p], [64], prefill_step_size=512, verbose=False)[0] for p in pids]
    r_b1f = [e.generate_batched([p], 1, 64, temperature=0.0, prefill_step_size=4096)[0] for p in pids]

    rollout_rows = []
    for it, a, b, c in zip(SMALL_SMOKE_PROMPTS, r_b5, r_b1w, r_b1f):
        ga, gb, gc_ = a["gen_ids"], b["gen_ids"], c["gen_ids"]
        fd_ab = next((i for i, (x, y) in enumerate(zip(ga, gb)) if x != y), -1 if len(ga) == len(gb) else min(len(ga), len(gb)))
        fd_bc = next((i for i, (x, y) in enumerate(zip(gb, gc_)) if x != y), -1 if len(gb) == len(gc_) else min(len(gb), len(gc_)))
        row = dict(id=it["id"], b5_eq_b1w=(ga == gb), b1w_eq_b1f=(gb == gc_), first_diff_b5_b1w=fd_ab, first_diff_b1w_b1f=fd_bc)
        rollout_rows.append(row)
        print(
            f"  [Rollout64 {it['id']:17s}] B5==B1w:{str(ga==gb):5s} (diff@{fd_ab:2d}) | B1w==fast:{str(gb==gc_):5s} (diff@{fd_bc:2d})",
            flush=True,
        )

    return dict(rows_b5=rows_b5, prefill_rows=prefill_rows, rollout_rows=rollout_rows)


def _run_parent_gate(e) -> Dict[str, Any]:
    from nt_help_menu_harness import build_demo_tasks, run_help_session
    from nt_warp_eval import generate_batched_warp

    e._ple_off = False
    e.effort = "low"

    # Quick exact-copy / digit-echo sanity check
    copy_prompts = [
        ("Copy_Digits_8", "Repeat this exact confirmation number and nothing else: 35689194", "35689194"),
        ("Copy_Digits_9", "Extract and print only the exact code from this log line: [OK] batch_id=878458567 status=done", "878458567"),
        ("Copy_UUID", "Echo this exact token verbatim: kx9-Q4_7721-zB0", "kx9-Q4_7721-zB0"),
    ]
    pids = [e.tok.encode_chat([dict(role="user", content=p[1])]) for p in copy_prompts]
    res_copy = generate_batched_warp(e, pids, 256, batch_size=3, prefill_step_size=4096, verbose=True)
    copy_rows = []
    for (cid, _, needle), r in zip(copy_prompts, res_copy):
        ok = needle in r["text"]
        copy_rows.append(dict(id=cid, passed=ok, text=r["text"][:160]))
        print(f"  [Copy {cid}] passed={ok} text={r['text'][:120]!r}", flush=True)

    # Full Blind D1-D5 Harness (T=0.0, max_turns=12)
    h_rows = []
    for task in build_demo_tasks():
        with tempfile.TemporaryDirectory(prefix=f"ws_parent_{task['id']}_") as td:
            ws = Path(td)
            for rel, body in task["files"].items():
                fp = ws / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(body, encoding="utf-8")
            sess = run_help_session(
                e, task["prompt"], ws, help_only=False, max_turns=12, temperature=0.0, verbose=False
            )
            passed, detail = task["verify"](ws, sess["final_reply"])
            h_rows.append(dict(id=task["id"], passed=bool(passed), turns=sess.get("turns"), detail=detail[:140]))
            print(f"  [Parent D1-D5 {task['id']}] passed={passed} turns={sess.get('turns')} detail={detail[:100]}", flush=True)

    n_hp = sum(1 for r in h_rows if r["passed"])
    n_cp = sum(1 for r in copy_rows if r["passed"])
    return dict(copy_passed=f"{n_cp}/{len(copy_rows)}", copy_rows=copy_rows, d1_d5_passed=f"{n_hp}/{len(h_rows)}", d1_d5_rows=h_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("bug", "gate", "all"), default="bug")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from tree_run import worker

    t0 = time.monotonic()
    out: Dict[str, Any] = dict(part=args.part)
    with worker():
        e = fast_resident()
        e._ple_off = False
        mx.set_cache_limit(512 << 20)
        if args.part in ("bug", "all"):
            out["chunk_bug"] = _check_chunk_bug(e)
            out["batch_bug"] = _check_batch_bug(e)
        if args.part in ("gate", "all"):
            out["parent_gate"] = _run_parent_gate(e)
        del e
        gc.collect()
        mx.clear_cache()

    out["wall_s"] = round(time.monotonic() - t0, 1)
    p = OUT_DIR / f"parent_ple_{args.part}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {p} ({out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
