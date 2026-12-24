#!/usr/bin/env python3
"""Apple M5 Metal Speed, Memory & Determinism Benchmark for Resident MLX Quant-4 Engine."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from compiled_4d_mlx import CompiledBatched4DCore, make_random_4d_weights
from qwen4_q4_engine import DEFAULT_MODEL_DIR, Qwen4Q4ResidentEngine, active_metal_gb, peak_rss_gb


def _swap_used_mb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        # e.g. "total = 2048.00M  used = 312.50M  free = 1735.50M  (encrypted)"
        for part in out.split("  "):
            if part.strip().startswith("used"):
                val = part.split("=")[1].strip()
                return float(val[:-1]) * (1024.0 if val.endswith("G") else 1.0)
    except Exception:
        pass
    return -1.0


def main() -> None:
    swap_before = _swap_used_mb()
    eng = Qwen4Q4ResidentEngine(DEFAULT_MODEL_DIR, ple_mode="ple_3gram")

    # 1. Exact Batch Parity & Determinism Check (batch=4 heterogeneous lengths vs batch=1!)
    prompts = [
        "Trace this Python code and reply with only True or False:\np = True\nq = False\np = not p\nprint(p)",
        "Switch A is ON. Flip Switch A. Is Switch A ON? Reply Yes or No.",
        "Trace this Python code and reply with only True or False:\np = True\nq = False\np = not p\nq = p\np = q if p else False\nprint(p)",
        "What is 17 + 25? Reply with only the number.",
    ]
    seqs = [eng.encode_prompt(p, reasoning_effort="off") for p in prompts]

    t0 = time.perf_counter()
    res_b = eng.forward_logits_batched(seqs, batch_size=4, record_last_h=True, checkpoint_layer=17)
    t_b4 = time.perf_counter() - t0

    # Repeat exact same batch -> verify det_err == 0.0!
    res_b2 = eng.forward_logits_batched(seqs, batch_size=4, record_last_h=False)
    det_err = float(np.max(np.abs(res_b["logits"] - res_b2["logits"])))

    # Compare item 0 and item 1 run individually (batch=1) -> verify zero padding bleed!
    r0 = eng.forward_logits_batched([seqs[0]], batch_size=1)["logits"][0]
    r1 = eng.forward_logits_batched([seqs[1]], batch_size=1)["logits"][0]
    pad_diff_0 = float(np.max(np.abs(res_b["logits"][0] - r0)))
    pad_diff_1 = float(np.max(np.abs(res_b["logits"][1] - r1)))

    # 2. Verify Prefix-Layer Checkpoint Parity (L00..17 skipped -> L18..39 exact match!)
    ckpts = [res_b["ckpt_states"][i] for i in range(4)]
    t0 = time.perf_counter()
    lg_ckpt = eng.run_from_checkpoint_batched(ckpts, start_layer=18, deltas_per_job=[{}, {}, {}, {}], batch_size=4)
    t_ckpt = time.perf_counter() - t0
    ckpt_diff = float(np.max(np.abs(res_b["logits"] - lg_ckpt)))

    # 3. Batched Prefill Throughput (32 prompts in one shot!)
    seqs_32 = (seqs * 8)[:32]
    t0 = time.perf_counter()
    _ = eng.forward_logits_batched(seqs_32, batch_size=32, record_last_h=True)
    t_b32 = time.perf_counter() - t0

    # 4. Live Native `<think>` Decode Speed (single + batch=4!)
    think_prompt = (
        "Trace this Python code step by step and end with True or False:\n"
        "p = True\nq = False\np = not p\nq = p\np = not p\np = q if p else False\nprint(p)"
    )
    seq_th = eng.encode_prompt(think_prompt, reasoning_effort="low")
    g1 = eng.generate_batched([seq_th], max_new_tokens=96, batch_size=1)[0]
    g4 = eng.generate_batched([seq_th] * 4, max_new_tokens=96, batch_size=4)

    # 5. Compiled Batched 4D MLX Engine Speed (256 prompts x 64 tokens x 40 layers!)
    core4d = CompiledBatched4DCore(make_random_4d_weights(R=40, k=4, M=64))
    ms_4d_256 = core4d.benchmark_ms(B=256, T=64, n_iters=20)

    swap_after = _swap_used_mb()
    report = {
        "model_dir": str(DEFAULT_MODEL_DIR),
        "model_size_gib": eng.manifest["total_size_gib"],
        "load_s": eng.load_s,
        "det_err": det_err,
        "pad_bleed_diff_seq0": round(pad_diff_0, 5),
        "pad_bleed_diff_seq1": round(pad_diff_1, 5),
        "ckpt_L18_diff": round(ckpt_diff, 5),
        "prefill_4_s": round(t_b4, 3),
        "prefill_32_s": round(t_b32, 3),
        "ckpt_L18_4_s": round(t_ckpt, 3),
        "decode_b1_tok_per_s": g1["batch_tok_per_s"],
        "decode_b1_n_gen": g1["n_gen"],
        "decode_b1_stop": g1["stop_reason"],
        "decode_b4_agg_tok_per_s": g4[0]["batch_tok_per_s"],
        "compiled_4d_256x64x40L_ms": ms_4d_256,
        "peak_rss_gb": peak_rss_gb(),
        "active_metal_gb": active_metal_gb(),
        "swap_before_mb": round(swap_before, 1),
        "swap_after_mb": round(swap_after, 1),
        "sample_think_output": g1["text"][:400],
    }
    print(json.dumps(report, indent=2), flush=True)
    out_p = THIS_DIR / "out" / "bench_speedup_m5.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
