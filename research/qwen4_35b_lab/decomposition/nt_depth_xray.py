#!/usr/bin/env python3
"""Exact Single-Layer Skip Sensitivity X-Ray for Qwen4-35B DeltaNet Layers (`nt_depth_xray.py`).

Measures exact end-to-end final-layer hidden-state distortion (`end_rel` + `loc_rel`) when replacing
any single DeltaNet layer `l` with an exact identity map (`H_{l+1} = H_l`, zero params, zero compute)
on the untouched 35B teacher (`PLE=ON`, clean broad calibration subset, zero eval overlap!).
NOTE: KL-based ranking is explicitly banned by workspace doctrine (`GEMINI.md`); layers are ranked
strictly by structural hidden-state distortion (`end_rel`), and any candidate MUST be verified by
live `V1-V12` transcripts.

Protects by construction:
  - ALL 10 FullAttn layers (`L03, L07, L11, L15, L19, L23, L27, L31, L35, L39`)
  - Input/PLE/detok layers (`L00, L01, L02, L38`)

Usage:
  python3 nt_depth_xray.py --self-test
  out/fast/env/bin/python -Bu nt_depth_xray.py
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_backbone_diet import BASE_40L_32K_UNTOUCHED_B  # noqa: E402
from nt_routing_bakeoff import _load_balanced_buckets  # noqa: E402
from nt_routing_xray import D_MODEL, DEFAULT_CORPUS, FAST_OUT, N_LAYERS  # noqa: E402

# Exact non-MoE params saved per dropped DeltaNet layer (from Qwen4-35B safetensors headers):
#   DeltaNet(33.72M) + HC(8.575M) + ShExp(3.148M) + Router(0.524M) = 45.967M
DELTANET_LAYER_BB_B = 0.045967
PROTECTED_LAYERS = {0, 1, 2, 3, 7, 11, 15, 19, 23, 27, 31, 35, 38, 39}


def depth_pruned_budget_report(dropped_dn_layers: Sequence[int]) -> Dict[str, Any]:
    """Exact `<2.990B` parameter budget when dropping `dropped_dn_layers` DeltaNet layers (100% raw remaining BB!)."""
    drop_set = sorted(set(int(l) for l in dropped_dn_layers))
    for l in drop_set:
        assert 0 <= l < N_LAYERS and l not in PROTECTED_LAYERS, f"Layer {l} is protected (FullAttn/PLE/end)!"
    n_drop = len(drop_set)
    n_keep = N_LAYERS - n_drop
    bb_B = BASE_40L_32K_UNTOUCHED_B - n_drop * DELTANET_LAYER_BB_B
    moe_room_B = max(0.0, 2.988 - bb_B)
    max_tiles = int(moe_room_B * 1e9 // (32 * 3 * D_MODEL))
    return dict(
        dropped_layers=drop_set,
        n_layers_kept=n_keep,
        backbone_B=round(bb_B, 4),
        moe_budget_B=round(max_tiles * 32 * 3 * D_MODEL / 1e9, 4),
        total_B=round(bb_B + max_tiles * 32 * 3 * D_MODEL / 1e9, 4),
        max_32ch_tiles=max_tiles,
        avg_ch_per_kept_layer=round(max_tiles * 32 / n_keep, 1),
    )


def run_depth_xray(*, corpus_path: Path = DEFAULT_CORPUS, max_traces: int = 8, max_seq_len: int = 192) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from tree_run import worker

    buckets = _load_balanced_buckets(
        corpus_path, max_seq_len=max_seq_len, batch_size=2, max_traces=max_traces, dedup_prefixes=False
    )
    cand_layers = [l for l in range(N_LAYERS) if l not in PROTECTED_LAYERS]
    out_p = FAST_OUT / "avengers_fp/depth_xray.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    with worker():
        mx.set_cache_limit(128 << 20)
        e = fast_resident()
        e._ple_off = False
        net = e.model.model

        pos_cache: Dict[Any, Any] = {}
        def _get_pos(B_b: int, T_b: int):
            if (B_b, T_b) not in pos_cache:
                pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[(B_b, T_b)]

        def _run_layer(l: int, h_in: Any, z: Any, B_b: int, T_b: int) -> Any:
            b = net.layers[l]
            att = b.linear_attn if b.is_linear else b.self_attn
            h = h_in
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                h = h + b.ple(h, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(h)
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(
                a_in, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
            )
            x, hx, mi = b.mlp_hyper_connection(ha, write=(a_out, ia))
            y = b.mlp(x)
            return hx + (y[..., None, :] * mi[..., None]).reshape(hx.shape)

        # 1. Cache exact Teacher states H_T[l] (l = 0..40) on 4 compact batches!
        t0 = time.monotonic()
        ids_mx = [mx.array(bk["ids_np"]) for bk in buckets]
        H_T: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS + 1)]
        for bi, bk in enumerate(buckets):
            h = mx.tile(net.embed_tokens(ids_mx[bi]), (1, 1, 4))
            mx.eval(h)
            H_T[0].append(np.asarray(h.astype(mx.float16)))
        for l in range(N_LAYERS):
            for bi, bk in enumerate(buckets):
                h_in = mx.array(H_T[l][bi]).astype(mx.bfloat16)
                h_out = _run_layer(l, h_in, ids_mx[bi], bk["B"], bk["T"])
                mx.eval(h_out)
                H_T[l + 1].append(np.asarray(h_out.astype(mx.float16)))
                del h_in, h_out
        mx.clear_cache()

        # Reference final-layer hidden states (structural sensitivity only — no KL optimization!)
        ref_h_last = [mx.array(H_T[N_LAYERS][bi]).astype(mx.float32) for bi in range(len(buckets))]
        ref_h_sq = sum(float(mx.sum(h * h).item()) for h in ref_h_last)
        mx.clear_cache()

        print(f"[depth_xray] Cached 40L teacher states in {time.monotonic()-t0:.1f}s; testing {len(cand_layers)} DeltaNet skips...", flush=True)
        rows = []
        for l_skip in cand_layers:
            tl = time.monotonic()
            # Local delta norm ||H_{l+1} - H_l|| / ||H_{l+1}||
            loc_num, loc_den = 0.0, 0.0
            for bi in range(len(buckets)):
                dh = H_T[l_skip + 1][bi].astype(np.float32) - H_T[l_skip][bi].astype(np.float32)
                loc_num += float(np.sum(dh * dh))
                loc_den += float(np.sum(H_T[l_skip + 1][bi].astype(np.float32) ** 2))
            loc_rel = float(np.sqrt(loc_num / max(loc_den, 1e-12)))

            # Propagate H_T[l_skip] through l_skip+1 .. 39 (skipping l_skip!)
            end_err_sq = 0.0
            for bi, bk in enumerate(buckets):
                h = mx.array(H_T[l_skip][bi]).astype(mx.bfloat16)
                for ll in range(l_skip + 1, N_LAYERS):
                    h = _run_layer(ll, h, ids_mx[bi], bk["B"], bk["T"])
                mx.eval(h)
                diff = h.astype(mx.float32) - ref_h_last[bi]
                end_err_sq += float(mx.sum(diff * diff).item())
                del h, diff
            end_rel = float(np.sqrt(end_err_sq / max(ref_h_sq, 1e-12)))
            row = dict(layer=l_skip, loc_rel=round(loc_rel, 4), end_rel=round(end_rel, 4))
            rows.append(row)
            print(f"  skip L{l_skip:02d} ({time.monotonic()-tl:4.1f}s): loc_rel={loc_rel:.4f} | end_rel={end_rel:.4f}", flush=True)
            mx.clear_cache()

        rows_sorted = sorted(rows, key=lambda r: r["end_rel"])
        res = dict(rows_by_layer=rows, ranked_by_structural_end_rel=rows_sorted)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("\nLOWEST STRUCTURAL DISTORTION DELTANET LAYERS (by end_rel; verify on V1-V12 transcripts!):", flush=True)
        for r in rows_sorted[:10]:
            print(f"  L{r['layer']:02d}: end_rel={r['end_rel']:.4f} | loc_rel={r['loc_rel']:.4f}", flush=True)
        del e
        gc.collect()
        mx.clear_cache()
    return res


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_depth_xray.py ===", flush=True)
    for k, sample in ((4, [24, 28, 32, 36]), (6, [20, 24, 28, 30, 32, 36]), (8, [6, 10, 20, 24, 28, 30, 32, 36])):
        rep = depth_pruned_budget_report(sample)
        assert rep["total_B"] < 2.990 and rep["n_layers_kept"] == 40 - k
        print(f"  [PASS] {rep['n_layers_kept']}L raw-BB budget: {rep['total_B']}B (BB={rep['backbone_B']}B + MoE={rep['moe_budget_B']}B, {rep['max_32ch_tiles']} tiles, avg={rep['avg_ch_per_kept_layer']} ch/L)", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--corpus", type=str, default=str(DEFAULT_CORPUS))
    ap.add_argument("--max-traces", type=int, default=16)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        run_depth_xray(corpus_path=Path(args.corpus), max_traces=args.max_traces)
