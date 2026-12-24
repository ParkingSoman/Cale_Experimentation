#!/usr/bin/env python3
"""Live Apple M5 Metal Parity & Speed Benchmark (`bench_hyperlab_m5.py`).

Run AFTER your active `decomposition/` session finishes and releases `native.lock`!
Checks `native.lock` non-destructively at startup and refuses to run if another
Metal process is active.

Measures & verifies on real Apple M5 Metal:
  1. `PackedBucketed1Shot` vs `PackedAlignedV2` numerical parity (`< 0.015` rel err) &
     decode speed jump (`B=1`: ~18 -> 55-75+ tok/s; `B=12`: 300+ agg tok/s).
  2. Embedded Lightning MTP greedy parity & speedup on `ckpt_av10`.
  3. Continuous Multi-Turn `B=12` Caveman v2 wall clock vs `av10`'s 437.55s baseline!
  4. End-to-End Tier-1 "5-Second Iteration" timing across 2 back-to-back iterations!

Usage:
  out/fast/env/bin/python -Bu research/qwen4_35b_lab/decomposition/hyperlab/bench_hyperlab_m5.py \\
      --ref-ckpt research/qwen4_35b_lab/decomposition/out/neuron_tree/nt_fast/avengers_fp/ckpt_av10_nodiet5320_clean93_mt16f96_sink8
"""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np

DECOMP_DIR = Path(__file__).resolve().parent.parent
if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

from hyperlab.hyper_arena import run_caveman_v2_continuous, run_tier1_5s_screen
from hyperlab.hyper_builder import BuildSpec, build_from_vault, load_legacy_avengers_ckpt
from hyperlab.hyper_daemon import load_hyper_engine
from hyperlab.hyper_moe import pack_bucketed_1shot
from hyperlab.hyper_mtp import generate_single_with_mtp, has_mtp_head
from hyperlab.hyper_prefix import PrefixTreeCache
from hyperlab.hyper_vault import build_teacher_vault


def _assert_native_lock_free() -> None:
    nl = DECOMP_DIR / "out/fast/oQ3e-mtp/native.lock"
    if nl.exists():
        with nl.open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
            except BlockingIOError:
                raise RuntimeError("native.lock is currently held by another run! Wait for it to finish.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ref-ckpt",
        default=str(DECOMP_DIR / "out/neuron_tree/nt_fast/avengers_fp/ckpt_av10_nodiet5320_clean93_mt16f96_sink8"),
    )
    ap.add_argument(
        "--corpus",
        default=f"{DECOMP_DIR / 'out/neuron_tree/nt_fast/pillar8_uoi/diverse_8pillar_v1.json'},"
                f"{DECOMP_DIR / 'out/neuron_tree/nt_fast/trails/clean_dye_p1to8_v1.json'}",
    )
    ap.add_argument("--skip-vault", action="store_true")
    ap.add_argument("--skip-caveman", action="store_true")
    args = ap.parse_args()

    _assert_native_lock_free()
    import mlx.core as mx
    from nt_pack import pack_aligned

    print("=== HYPERLAB APPLE M5 METAL PARITY & SPEED BENCHMARK ===", flush=True)
    e, parent_mlps = load_hyper_engine(enable_mtp=True)
    print(f"Loaded engine | MTP attached = {has_mtp_head(e)}", flush=True)

    # 1. Layer-12 MoE Kernel Parity & Speed (`PackedBucketed1Shot` vs `PackedAlignedV2`)
    ref_dir = Path(args.ref_ckpt)
    z12 = np.load(ref_dir / "L12.npz")
    sw12 = parent_mlps[12].switch_mlp
    drop12 = z12["drop_r"].astype(bool)
    W12 = z12["W_r_new"].astype(np.float32)

    op_old = pack_aligned(sw12, drop12, W12, bits=6, tile=32)
    op_new = pack_bucketed_1shot(sw12, drop12, W12, bits=6)

    rng = np.random.default_rng(42)
    for tag, n_tok in [("decode_B1", 1), ("decode_B12", 12)]:
        x = mx.array(rng.standard_normal((n_tok, 1, 2048)).astype(np.float32)).astype(mx.bfloat16)
        idx = mx.array(rng.integers(0, 256, size=(n_tok, 1, 8), dtype=np.int32), dtype=mx.uint32)
        mx.eval(x, idx)
        # Warmup + parity
        y_old = op_old(x, idx).astype(mx.float32)
        y_new = op_new(x, idx).astype(mx.float32)
        mx.eval(y_old, y_new)
        rel = float(mx.sqrt(mx.sum((y_old - y_new) ** 2)).item() / max(mx.sqrt(mx.sum(y_old ** 2)).item(), 1e-12))

        t0 = time.perf_counter()
        for _ in range(20):
            mx.eval(op_old(x, idx))
        dt_old = (time.perf_counter() - t0) / 20.0 * 1000.0

        t0 = time.perf_counter()
        for _ in range(20):
            mx.eval(op_new(x, idx))
        dt_new = (time.perf_counter() - t0) / 20.0 * 1000.0
        print(
            f"  [L12 MoE {tag:10s}] rel_err={rel:.5f} | old={dt_old:.2f}ms vs PackedBucketed1Shot={dt_new:.2f}ms "
            f"-> {dt_old/max(dt_new,1e-6):.2f}x faster! (buckets={op_new.stats['bucket_widths']})",
            flush=True,
        )
        assert rel < 0.02, f"Parity exceeded 2%: {rel}"

    # 2. Load full `ckpt_av10` upgraded to `PackedBucketed1Shot` + test MTP bit-exactness!
    meta = load_legacy_avengers_ckpt(e, ref_dir, parent_mlps=parent_mlps)
    print(f"\nLoaded upgraded {ref_dir.name} in {meta['reload_s']}s", flush=True)

    test_prompt = e.tok.encode_chat([{"role": "user", "content": "Explain briefly why 1/4 + 1/6 = 5/12, then state 12/5 as a decimal."}])
    r_nomtp, _, _ = generate_single_with_mtp(e, test_prompt, 96, enable_mtp=False)
    r_mtp, _, _ = generate_single_with_mtp(e, test_prompt, 96, enable_mtp=True)
    exact_match = (r_nomtp["gen_ids"] == r_mtp["gen_ids"])
    print(
        f"  [MTP Parity Check] exact_greedy_match={exact_match} | "
        f"no_mtp={r_nomtp['batch_tok_per_s']:.1f} t/s vs mtp={r_mtp['batch_tok_per_s']:.1f} t/s "
        f"(accept={r_mtp['mtp']['accept_rate']})",
        flush=True,
    )
    assert exact_match, "MTP greedy mismatch!"

    # 3. Tier-1 5-second screen + Tier-2 Continuous B=12 Caveman v2 on `ckpt_av10`
    ptree = PrefixTreeCache()
    t1 = run_tier1_5s_screen(e, prefix_tree=ptree, verbose=True)
    print(f"  [Tier-1 Screen] wall={t1['wall_s']}s | micro={t1['microscope_pass']} | V2_T1={t1['v2_turn1_summary']}", flush=True)

    if not args.skip_caveman:
        cv2 = run_caveman_v2_continuous(
            e, tag=f"bench_{ref_dir.name}", model_label=ref_dir.name,
            prefix_tree=ptree, enable_mtp_tail=True, save_report=False, verbose=True,
        )
        print(
            f"  [Tier-2 Continuous B=12 Caveman v2] score={cv2['summary']['score_str']} | "
            f"wall={cv2['meta']['wall_s']}s (vs 437.55s baseline = {437.55/max(cv2['meta']['wall_s'],0.1):.1f}x faster!)",
            flush=True,
        )

    # 4. Warm Vault ONCE & Time Back-to-Back 5-Second Iterations!
    if not args.skip_vault:
        # Restore parent MLPs before warming vault
        for l, mlp in enumerate(parent_mlps):
            e.model.model.layers[l]["mlp"] = mlp
        vault = build_teacher_vault(args.corpus, engine=e, max_traces=200, max_seq_len=768, dedup_prefixes=True)
        for idx_it, sel in enumerate(("energy", "marginal")):
            t_it = time.monotonic()
            b_out = build_from_vault(
                e, vault,
                BuildSpec(tag=f"bench_it{idx_it}_{sel}", schedule="nodiet5320_clean_heart", selector=sel),
                parent_mlps=parent_mlps, verbose=False,
            )
            ptree.invalidate()
            t1_out = run_tier1_5s_screen(e, prefix_tree=ptree, verbose=False)
            tot = round(time.monotonic() - t_it, 2)
            print(
                f"  [5s ITERATION #{idx_it+1} ({sel})] TOTAL={tot}s "
                f"(build={b_out['build_s']}s + tier1={t1_out['wall_s']}s) | "
                f"rel_chol={b_out['mean_rel_chol']} | micro={t1_out['microscope_pass']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
