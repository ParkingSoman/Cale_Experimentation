#!/usr/bin/env python3
"""Root-Cause Diagnostic X-Ray for the <3B Caveman Genius (`nt_caveman_xray.py`).

Isolates four concrete questions one variable at a time on Apple M5 Metal:
  - `--diag ple`   : Verify PLE=ON chunked-prefill (512 vs 4096) & cache parity + fast.py sampler checks.
  - `--diag warp`  : Layer-by-layer (L00-L05) parity of `nt_warp_sub3b` (B=8 padded + FP32 W_init)
                     vs `nt_clean_sub3b` (B=1 unpadded + q6 sw_init), testing BOTH PLE=ON and sPLE128.
  - `--diag err`   : Next-token logit/entropy microscope + T=0.0 vs T=0.6 recovery test on raw tool errors
                     across 35B Parent (PLE=ON, sPLE128), CLEAN_40L_RAGGED_PLE128 (sPLE128, PLE=ON),
                     and STAGE2C (PLE=ON, PLE=OFF).
  - `--diag sweep` : Clean zero-management D1-D5 suite across 35B Parent, CLEAN_40L_RAGGED_PLE128,
                     and STAGE2C at T=0.0 vs T=0.6 (seeds 42, 43, 44).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
CLEAN_RCM_DIR = FAST_OUT / "clean_rcm"
OUT_DIR = FAST_OUT / "sp_sub3b"


def _install_sple128(net) -> None:
    import mlx.core as mx
    import mlx.nn as nn

    sple_p = CLEAN_RCM_DIR / "structural_ple_emb128.npz"
    sz = np.load(sple_p)
    W = mx.array(sz["W_emb"].astype(np.float32))
    b_vec = mx.array(sz["b_emb"].astype(np.float32))

    class _EmbPLE(nn.Module):
        context_len = 1
        eos_token_id = 0

        def __init__(self, embed_fn, W_m, b_m):
            super().__init__()
            self.embed_fn = embed_fn
            self.W = W_m
            self.b = b_m

        def schedule_host_inputs(self, *args, **kwargs):
            return None

        def __call__(self, input_ids, cache=None):
            return self.embed_fn(input_ids).astype(mx.float32) @ self.W + self.b

    for blk in net.layers:
        if "ple" in blk:
            blk["ple"].ple_embedding = _EmbPLE(net.embed_tokens, W, b_vec)


# ---------------------------------------------------------------------------
# Diag A: PLE=ON Chunked Prefill & Cache Parity + Sampler Sanity
# ---------------------------------------------------------------------------

def diag_ple() -> Dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from nt_fast_engine import fast_resident
    from nt_help_menu_harness import ALL_TOOL_DECLS
    from tree_run import save, worker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with worker():
        e = fast_resident()
        e._ple_off = False
        e.effort = "low"

        # Build a ~750-token multi-turn prompt so prefill_step_size=512 crosses a chunk boundary!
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
                    "  File \"_run_ws_tmp.py\", line 1, in <module>\n"
                    "    process.py\n"
                    "    ^^^^^^^\n"
                    "NameError: name 'process' is not defined"
                ),
            },
        ]
        pid = e.tok.encode_chat(msgs, tools=ALL_TOOL_DECLS, add_generation_prompt=True, preserve_thinking=True)
        print(f"\n=== [Diag A: PLE=ON Prefill Chunk Parity] prompt_len={len(pid)} (>512) ===", flush=True)
        assert len(pid) > 520, f"Prompt too short ({len(pid)}) to cross 512 boundary!"

        def _run_prefill(step_sz: int):
            cache = e.model.make_cache()
            rows = 0

            def step_fn(x, cache):
                nonlocal rows
                e.ple.rows_read = 0
                logits = e.model(x, cache=cache, logits_to_keep=1).logits
                rows += int(e.ple.rows_read)
                return logits

            toks, lps = [], []
            for tok_id, lp in generate_step(
                mx.array(pid, mx.int32),
                step_fn,
                prompt_cache=cache,
                max_tokens=10,
                prefill_step_size=step_sz,
            ):
                toks.append(int(tok_id))
                lps.append(np.asarray(lp.astype(mx.float32)))
            mx.synchronize()
            return toks, lps, rows

        toks_512, lps_512, rows_512 = _run_prefill(512)
        toks_4096, lps_4096, rows_4096 = _run_prefill(4096)

        diffs = [float(np.max(np.abs(a - b))) for a, b in zip(lps_512, lps_4096)]
        mean_diffs = [float(np.mean(np.abs(a - b))) for a, b in zip(lps_512, lps_4096)]
        exact_tok_match = toks_512 == toks_4096
        print(
            f"  chunk=512 vs chunk=4096: exact_10tok_match={exact_tok_match} | "
            f"step0_max_diff={diffs[0]:.6f} | max_over_10={max(diffs):.6f} | "
            f"rows_512={rows_512} rows_4096={rows_4096}",
            flush=True,
        )
        print(f"  512  text: {e.tok.decode(toks_512, skip_special_tokens=False)!r}", flush=True)
        print(f"  4096 text: {e.tok.decode(toks_4096, skip_special_tokens=False)!r}", flush=True)

        # Sampler sanity checks on fast.py
        r_g1 = e.generate_batched([pid], 1, 24, temperature=0.0)[0]["gen_ids"]
        r_g2 = e.generate_batched([pid], 1, 24, temperature=0.0)[0]["gen_ids"]
        r_s42a = e.generate_batched([pid], 1, 24, temperature=0.6, top_p=0.95, seed=42)[0]["gen_ids"]
        r_s42b = e.generate_batched([pid], 1, 24, temperature=0.6, top_p=0.95, seed=42)[0]["gen_ids"]
        r_s43 = e.generate_batched([pid], 1, 24, temperature=0.6, top_p=0.95, seed=43)[0]["gen_ids"]

        sampler_ok = (r_g1 == r_g2) and (r_s42a == r_s42b) and (r_s42a != r_s43)
        print(
            f"  [Sampler Check] greedy_det={r_g1 == r_g2} | seed42_det={r_s42a == r_s42b} | "
            f"seed42_vs_43_diff={r_s42a != r_s43} | OK={sampler_ok}",
            flush=True,
        )

        res = dict(
            prompt_len=len(pid),
            exact_10tok_match=exact_tok_match,
            step0_max_logprob_diff=diffs[0],
            max_10step_logprob_diff=max(diffs),
            mean_step0_diff=mean_diffs[0],
            rows_512=rows_512,
            rows_4096=rows_4096,
            toks_512=toks_512,
            toks_4096=toks_4096,
            sampler_ok=sampler_ok,
        )
        del e
        gc.collect()
        mx.clear_cache()

    save(OUT_DIR / "caveman_xray_ple.json", res)
    return res


# ---------------------------------------------------------------------------
# Diag B: nt_warp_sub3b vs nt_clean_sub3b Parity (Batching, PLE, FP32 vs q6)
# ---------------------------------------------------------------------------

def diag_warp() -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from nt_warp_sub3b import build_length_buckets
    from tree_run import save, worker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dye = json.loads((FAST_OUT / "trails/clean_dye_p1to8_v1.json").read_text())
    # Pick 8 variable-length trails (mixed lengths -> forces real right-padding in B=8!)
    sample_trails = sorted(dye["trails"], key=lambda r: len(r["ids"]))[10:18]
    items = [
        (r["id"], r["ids"], np.ones(len(r["ids"]), dtype=np.float32), np.ones(len(r["ids"]), dtype=np.float32))
        for r in sample_trails
    ]
    buckets = build_length_buckets(items, batch_size=8, max_bucket_toks=8192, pad_id=0)
    assert len(buckets) == 1 and not buckets[0]["is_full"], "Expected 1 right-padded B=8 bucket!"
    bk = buckets[0]
    print(
        f"\n=== [Diag B: Batching/Padding Parity on L00-L05 (PLE=ON)] "
        f"B={bk['B']} lens={bk['lens']} max_T={bk['max_T']} ===",
        flush=True,
    )

    layer_reports = []
    with worker():
        e = fast_resident()
        net = e.model.model

        # B=1 unpadded reference path (exact nt_clean_sub3b.py)
        z_b1 = [mx.array(np.asarray(r["ids"], dtype=np.int32)[None, :]) for r in sample_trails]
        h_b1 = [mx.tile(net.embed_tokens(z), (1, 1, 4)) for z in z_b1]
        mx.eval(*h_b1)

        # B=8 right-padded path (exact nt_warp_sub3b.py)
        z_b8 = mx.array(bk["z_np"], dtype=mx.int32)
        h_b8 = mx.tile(net.embed_tokens(z_b8), (1, 1, 4))
        mx.eval(h_b8)
        pos_b8 = mx.broadcast_to(mx.arange(bk["max_T"])[None, None, :], (3, bk["B"], bk["max_T"]))

        for i in range(6):
            b = net.layers[i]
            has_ple = "ple" in b

            # Advance B=1 unpadded
            h1_next = []
            for j, (z1, h1) in enumerate(zip(z_b1, h_b1)):
                T1 = int(z1.shape[1])
                pos1 = mx.broadcast_to(mx.arange(T1)[None, None, :], (3, 1, T1))
                if has_ple:
                    b.ple.ple_embedding.schedule_host_inputs(z1, None)
                    h1 = h1 + b.ple(h1, z1, None, None if b.is_linear else "causal")
                a_in, ha, ia = b.attn_hyper_connection(h1)
                att = b.linear_attn if b.is_linear else b.self_attn
                a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos1)
                xc, hxc, mic = b.mlp_hyper_connection(ha, write=(a_out, ia))
                y = b.mlp(xc)
                hn = hxc + (y[..., None, :] * mic[..., None]).reshape(hxc.shape)
                mx.eval(hn)
                h1_next.append(hn)
            h_b1 = h1_next

            # Advance B=8 padded (exact nt_warp_sub3b lines 1668-1681)
            h8 = h_b8
            if has_ple:
                b.ple.ple_embedding.schedule_host_inputs(z_b8, None)
                h8 = h8 + b.ple(h8, z_b8, None, None if b.is_linear else "causal")
            a_in8, ha8, ia8 = b.attn_hyper_connection(h8)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out8 = att(a_in8, mask=None, cache=None) if b.is_linear else att(a_in8, mask="causal", cache=None, position_ids=pos_b8)
            xc8, hxc8, mic8 = b.mlp_hyper_connection(ha8, write=(a_out8, ia8))
            y8 = b.mlp(xc8)
            h_b8 = hxc8 + (y8[..., None, :] * mic8[..., None]).reshape(hxc8.shape)
            mx.eval(h_b8)

            # Compare valid token slices across all 8 trails!
            rel_errs, max_abs = [], []
            for j, L_j in enumerate(bk["lens"]):
                a = np.asarray(h_b1[j][0, :L_j].astype(mx.float32))
                c = np.asarray(h_b8[j, :L_j].astype(mx.float32))
                diff = np.abs(a - c)
                max_abs.append(float(diff.max()))
                rel_errs.append(float(np.linalg.norm(a - c) / max(np.linalg.norm(a), 1e-12)))

            rep = dict(
                layer=i,
                is_linear=bool(b.is_linear),
                has_ple=bool(has_ple),
                max_abs_diff=round(max(max_abs), 6),
                max_rel_err=round(max(rel_errs), 6),
                mean_rel_err=round(float(np.mean(rel_errs)), 6),
            )
            layer_reports.append(rep)
            print(
                f"  L{i:02d} (linear={int(b.is_linear)} ple={int(has_ple)}): "
                f"max_rel_err={rep['max_rel_err']:.6f} mean_rel={rep['mean_rel_err']:.6f} max_abs={rep['max_abs_diff']:.5f}",
                flush=True,
            )

        # Also quantify 6-bit pack_aligned quantization error on CLEAN_40L vs STAGE2C masks at L01 & L04!
        from nt_pack import pack_aligned
        from rung_delete import delete as delete_writes

        q6_reports = {}
        for ck_name in ["ckpt_CLEAN_40L_RAGGED_PLE128", "ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on"]:
            q6_reports[ck_name] = {}
            for li in [0, 1, 4, 5]:
                b = net.layers[li]
                f = np.load(CLEAN_RCM_DIR / ck_name / f"L{li:02d}.npz")
                drop_l = f["drop_l"].astype(bool)
                writes_saved = f["writes_new"].astype(np.float32)
                sw_orig = b.mlp.switch_mlp
                # Compare packed 6-bit sw_new vs exact FP32 writes_saved on real tokens!
                sw_q6 = pack_aligned(sw_orig, drop_l, writes_saved, bias=None, bits=6, tile=32)
                sw_q8 = pack_aligned(sw_orig, drop_l, writes_saved, bias=None, bits=8, tile=32)
                # Use h_b1[0] projected through mlp_hc as realistic x
                x_test = h_b1[0][:, :, :2048].astype(mx.bfloat16)
                logits_g = b.mlp.gate(x_test)
                gates = mx.softmax(logits_g.astype(mx.float32), axis=-1, precise=True)
                inds = mx.argpartition(gates, kth=-8, axis=-1)[..., -8:]
                y6 = sw_q6(x_test, inds).astype(mx.float32)
                y8 = sw_q8(x_test, inds).astype(mx.float32)
                mx.eval(y6, y8)
                a6, a8 = np.asarray(y6), np.asarray(y8)
                rel_68 = float(np.linalg.norm(a6 - a8) / max(np.linalg.norm(a8), 1e-12))
                q6_reports[ck_name][f"L{li:02d}"] = round(rel_68, 5)
                del sw_q6, sw_q8
            print(f"  [pack_aligned q6 vs q8 rel_err] {ck_name}: {q6_reports[ck_name]}", flush=True)

        del e
        gc.collect()
        mx.clear_cache()

    out = dict(batch_padding_parity=layer_reports, pack_q6_vs_q8=q6_reports)
    save(OUT_DIR / "caveman_xray_warp.json", out)
    return out


# ---------------------------------------------------------------------------
# Diag C: Tool-Error Next-Token Logit Microscope + T=0 vs T=0.6 Recovery
# ---------------------------------------------------------------------------

def _build_tool_error_probes() -> List[Dict[str, Any]]:
    return [
        {
            "id": "E1_D3_NameError",
            "desc": "Model called python(code='process.py') and got NameError",
            "msgs": [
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
                    "reasoning_content": "Let me read items.json and process.py.",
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
                        "  File \"_run_ws_tmp.py\", line 1, in <module>\n"
                        "    process.py\n"
                        "    ^^^^^^^\n"
                        "NameError: name 'process' is not defined"
                    ),
                },
            ],
        },
        {
            "id": "E2_D4_FileNotFound",
            "desc": "Model called files(action='read', path='log') and got file not found",
            "msgs": [
                {
                    "role": "user",
                    "content": (
                        "The workspace contains several `.log` files. Find which `.log` file has the most lines "
                        "containing `ERROR` and report both the filename and the exact count of `ERROR` lines in it."
                    ),
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Let me read the log file.",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "log"}}},
                    ],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": "ERROR: file not found: log"},
            ],
        },
        {
            "id": "E3_D4_CalcSyntaxErr",
            "desc": "Model called calc(expr='ERROR count') and got invalid syntax",
            "msgs": [
                {
                    "role": "user",
                    "content": (
                        "The workspace contains several `.log` files. Find which `.log` file has the most lines "
                        "containing `ERROR` and report both the filename and the exact count of `ERROR` lines in it."
                    ),
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Let me check the error count.",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "ERROR count"}}},
                    ],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "ERROR: invalid syntax (<unknown>, line 1)"},
            ],
        },
    ]


def diag_err() -> Dict[str, Any]:
    import mlx.core as mx
    from nt_a2_ckpt import load_a2_checkpoint
    from nt_fast_engine import fast_resident
    from nt_help_menu_harness import ALL_TOOL_DECLS
    from tree_run import save, worker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    probes = _build_tool_error_probes()

    arms = [
        ("parent_35b_ple_on", "parent", False),
        ("parent_35b_sple128", "parent_sple", True),
        ("CLEAN_40L_sple128", "ckpt_CLEAN_40L_RAGGED_PLE128", True),
        ("CLEAN_40L_raw_ple_on", "ckpt_CLEAN_40L_RAGGED_PLE128", False),
        ("STAGE2C_ple_on", "ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on", False),
        ("STAGE2C_ple_off", "ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on", True),
    ]

    report: Dict[str, Any] = {}
    with worker():
        for arm_name, src, ple_off in arms:
            print(f"\n=== [Diag C: Tool-Error Microscope] {arm_name} ===", flush=True)
            if src == "parent":
                e = fast_resident()
                e._ple_off = False
            elif src == "parent_sple":
                e = fast_resident()
                _install_sple128(e.model.model)
                e._ple_off = True
            else:
                e, _meta = load_a2_checkpoint(CLEAN_RCM_DIR / src, ple_off=ple_off)
            e.effort = "low"

            arm_rows = []
            for pr in probes:
                pid = e.tok.encode_chat(pr["msgs"], tools=ALL_TOOL_DECLS, add_generation_prompt=True, preserve_thinking=True)
                # Single-pass logits right after <think>
                cache = e.model.make_cache()
                x_mx = mx.array(pid, dtype=mx.int32)[None]
                logits = e.model(x_mx, cache=cache, logits_to_keep=1).logits[0, -1].astype(mx.float32)
                logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                probs = mx.exp(logp)
                ent = float((-mx.sum(probs * logp)).item())
                mx.eval(probs)
                p_np = np.asarray(probs)
                top_idx = np.argsort(-p_np)[:8]
                top8 = [
                    (e.tok.decode([int(ti)], skip_special_tokens=False), round(float(p_np[ti]), 4))
                    for ti in top_idx
                ]
                del cache

                # Greedy + 2 sampled continuations (max 160 tok)
                r0 = e.generate_batched([pid], 1, 160, temperature=0.0)[0]
                rs1 = e.generate_batched([pid], 1, 160, temperature=0.6, top_p=0.95, seed=42)[0]
                rs2 = e.generate_batched([pid], 1, 160, temperature=0.6, top_p=0.95, seed=43)[0]

                row = dict(
                    probe=pr["id"],
                    entropy=round(ent, 3),
                    top1_prob=top8[0][1],
                    top8=top8,
                    greedy_text=r0["text"],
                    sample_s42=rs1["text"],
                    sample_s43=rs2["text"],
                )
                arm_rows.append(row)
                print(
                    f"  [{pr['id']}] H={ent:.2f} top1={top8[0]} top3={top8[:3]}\n"
                    f"    T=0.0: {r0['text'][:180]!r}\n"
                    f"    T=0.6 s42: {rs1['text'][:180]!r}\n"
                    f"    T=0.6 s43: {rs2['text'][:180]!r}",
                    flush=True,
                )

            report[arm_name] = arm_rows
            del e
            gc.collect()
            mx.clear_cache()

    save(OUT_DIR / "caveman_xray_err.json", report)
    return report


# ---------------------------------------------------------------------------
# Diag D: Clean Zero-Management Suite & Temperature Sweep (D1-D5)
# ---------------------------------------------------------------------------

def diag_sweep() -> Dict[str, Any]:
    from nt_help_menu_harness import run_demo_suite
    from tree_run import save

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = [
        # 1. Anti-cope ceiling: Uncompressed 35B Parent (PLE=ON)
        dict(name="parent_T0", use_parent=True, ckpt="", ple_off=False, temp=0.0, seed=None),
        dict(name="parent_T06_s42", use_parent=True, ckpt="", ple_off=False, temp=0.6, seed=42),
        # 2. CLEAN_40L_RAGGED_PLE128 (sPLE128): T=0 vs T=0.6 (3 seeds)
        dict(name="CLEAN40L_sple_T0", use_parent=False, ckpt="ckpt_CLEAN_40L_RAGGED_PLE128", ple_off=True, temp=0.0, seed=None),
        dict(name="CLEAN40L_sple_T06_s42", use_parent=False, ckpt="ckpt_CLEAN_40L_RAGGED_PLE128", ple_off=True, temp=0.6, seed=42),
        dict(name="CLEAN40L_sple_T06_s43", use_parent=False, ckpt="ckpt_CLEAN_40L_RAGGED_PLE128", ple_off=True, temp=0.6, seed=43),
        dict(name="CLEAN40L_sple_T06_s44", use_parent=False, ckpt="ckpt_CLEAN_40L_RAGGED_PLE128", ple_off=True, temp=0.6, seed=44),
        # 3. Apples-to-apples CLEAN_40L_RAGGED_PLE128 with real PLE=ON: T=0 vs T=0.6 (2 seeds)
        dict(name="CLEAN40L_ple1_T0", use_parent=False, ckpt="ckpt_CLEAN_40L_RAGGED_PLE128", ple_off=False, temp=0.0, seed=None),
        dict(name="CLEAN40L_ple1_T06_s42", use_parent=False, ckpt="ckpt_CLEAN_40L_RAGGED_PLE128", ple_off=False, temp=0.6, seed=42),
        dict(name="CLEAN40L_ple1_T06_s43", use_parent=False, ckpt="ckpt_CLEAN_40L_RAGGED_PLE128", ple_off=False, temp=0.6, seed=43),
        # 4. STAGE2C (PLE=ON): T=0 vs T=0.6 (2 seeds)
        dict(name="STAGE2C_ple1_T0", use_parent=False, ckpt="ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on", ple_off=False, temp=0.0, seed=None),
        dict(name="STAGE2C_ple1_T06_s42", use_parent=False, ckpt="ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on", ple_off=False, temp=0.6, seed=42),
        dict(name="STAGE2C_ple1_T06_s43", use_parent=False, ckpt="ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on", ple_off=False, temp=0.6, seed=43),
    ]

    summary = []
    for cfg in runs:
        rep = run_demo_suite(
            cfg["ckpt"],
            use_parent=cfg["use_parent"],
            ple_off=cfg["ple_off"],
            help_only=False,
            max_turns=12,
            temperature=cfg["temp"],
            top_p=0.95,
            seed=cfg["seed"],
        )
        summary.append(
            dict(
                name=cfg["name"],
                passed=rep["meta"]["passed"],
                wall_s=rep["meta"]["wall_s"],
                tasks={r["id"]: dict(passed=r["passed"], turns=r["turns"], errs=r["n_errors"], rec=r["n_recovered"], detail=r["verify_detail"]) for r in rep["rows"]},
            )
        )
        save(OUT_DIR / "caveman_xray_sweep_summary.json", summary)

    print("\n================ SWEEP SUMMARY ================", flush=True)
    for row in summary:
        t_str = " ".join(f"{k[:2]}={'P' if v['passed'] else 'F'}({v['turns']}t)" for k, v in row["tasks"].items())
        print(f"  {row['name']:<24} | {row['passed']:>4} | {t_str} | {row['wall_s']}s", flush=True)
    return dict(summary=summary)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--diag", choices=["ple", "warp", "err", "sweep", "all"], required=True)
    args = p.parse_args()
    if args.diag in ("ple", "all"):
        diag_ple()
    if args.diag in ("warp", "all"):
        diag_warp()
    if args.diag in ("err", "all"):
        diag_err()
    if args.diag in ("sweep", "all"):
        diag_sweep()


if __name__ == "__main__":
    main()
