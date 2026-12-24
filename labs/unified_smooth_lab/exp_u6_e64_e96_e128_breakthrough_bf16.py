#!/usr/bin/env python3
r"""
Unified Experiment U6: Zero-Cliff E=128/E=64 Hybrid + Astra's Zero-SGD Closed-Form DAgger PCG (`exp_u6_e64_e96_e128_breakthrough_bf16.py`)
===========================================================================================================================================
Directly attacks the #1 remaining bottleneck diagnosed with Astra (`r4 ~ 0.80` on 250-320 tok Socratic replies despite
`Arith=5/8, EC=5/6, OB=0.833, EOS=0.969, GLk64=0/13 halluc_wrong`!) via **THREE UNIFIED UPGRADES** (`0` SGD, `0` quant, `0` PLE):

  1. **Zero-Cliff Atlas Allocation (`C_t4 = 16/32`, eliminating the 12-layer `rel_err = 0.87` Tier-4 cliff)** +
     **Selection-Only Trivia Eviction (`gamma = 0.30, mu = 0.0` -> ZERO RHS conflict with `OB`!)**
  2. **Astra's Zero-SGD Closed-Form DAgger PCG (`Round 1 -> Greedy Student 256-tok Rollouts -> Repetition-Onset Oversampling -> Round 2 Closed-Form PCG Refit!`):**
     - Generates 32 strictly zero-overlap 256-token reasoning/code/multi-sentence rollouts using the ACTUAL greedy student.
     - Detects any repetition onset, caps already-looping tails (`onset + 20`), and oversamples the 24 tokens immediately
       preceding drift/repetition onset (`w = 4.0`), mixed `40% CAL28K + 60% Student Rollouts`!
     - Re-solves `[W_0, W_sh_down, Delta_W_down]` in ONE exact FP32 Block-Cholesky PCG pass — ZERO SGD, ZERO extra params!
  3. **`E = 128` vs `E = 64` (`44%` native SwiGLU doors on Tier 1!) + Sub-3B Standalone Pure-BF16 Export:**
     - `U6_1_E128_NoCliff_R1` (`2.06B` MoE) vs `U6_2_E128_NoCliff_DAGGER_R2` (`2.06B` MoE — exact DAgger A/B!)
     - `U6_3_E64_Wide224_R1` (`2.08B` MoE) vs `U6_4_E64_Wide224_DAGGER_R2` (`2.08B` MoE + DAgger + surgical `mu=0.25`!)
     - `U6_5_E64_Compact_1p1B_DAGGER` (`1.12B` MoE -> **`< 3.0B` TOTAL PURE BF16** w/ 100% untouched lossless backbone + `Core-BPE 48K RAW`!)
     - Exports standalone `.safetensors` + `.manifest.json` directly on H100 ready for native Apple M5 MLX!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
)
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    run_batched_live_audit,
)
from exp_u5_atlas_pcg_unified_bf16 import (  # noqa: E402
    _is_clean_zero_overlap,
    build_atlas_schedule,
    get_or_build_cal28k_and_cf,
    run_atlas_unified_cascade,
)
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u6_e64_e96_e128_breakthrough_bf16"

# 32 Strictly Zero-Overlap Multi-Sentence Reasoning / Code / Constraint / OpenBook / Abstention Prompts for Student DAgger Rollouts!
DAGGER_ROLLOUT_PROMPTS: List[str] = [
    "Three friends — Maya, Noah, and Owen — sit in seats 1, 2, 3 from left to right. Rule 1: Owen sits immediately right of Maya. Rule 2: Noah is not in seat 3. Reason step by step and give the final seating.",
    "Four crates — Red, Blue, Green, Yellow — stand in a row from left to right. Red is immediately left of Green, Yellow is at position 4, and Blue is not at position 1. Work out the exact order step by step.",
    "On Planet Selvar, wooden blocks float upward to the ceiling unless chained to the floor, while glass spheres fall normally to the floor. A lab places a chained wooden block and an unchained glass sphere on a table, then cuts the chain. Explain step by step where each object ends up.",
    "Trace this Python program carefully and explain what it prints:\nvals = [3, 5, 7]\ntotal = 0\nfor v in vals:\n    total = total + v * 2\nprint(total)",
    "In Python I wrote:\nwords = ['cat', 'dog', 'fox', 'owl']\nfor i in range(len(words) - 1):\n    print(words[i])\nWhy did it skip 'owl', and how should I fix it? Explain clearly in 3 sentences.",
    "Read this fictional manual and answer ONLY from it:\nIn the Republic of Krelnor, the northern harbor is Velmark, the southern pass is Parnak, and the national currency is the Tolv. What are the northern harbor and currency of Krelnor?",
    "All drims are sorks. No sorks are plens. Some vels are drims. Can a vel be a plen? Can a drim be a plen? Reason carefully step by step.",
    "Explain step by step how merge sort divides and merges the array [8, 3, 5, 2] into sorted order.",
    "Write a short Python function `is_palindrome(s)` that checks whether a string reads the same forward and backward, ignoring spaces and case, and briefly trace it on 'Race car'.",
    "A bakery packs 8 muffins per box. They bake 54 muffins in the morning and 34 in the afternoon. How many full boxes can they fill, and how many muffins remain? Show each arithmetic step clearly.",
    "Compare TCP and UDP in three clear bullet points, mentioning reliability, ordering, and one common use case for each.",
    "Trace this Python snippet step by step:\na = [1, 2, 3]\nb = a\nb.append(4)\na = [9]\nprint(len(b), b[-1])",
    "Five tasks A, B, C, D, E must run sequentially. A must run before B, C must run before D, B must run before C, and E runs last. Give the unique valid schedule and explain why it is unique.",
    "A cyclist rides 24 km uphill at 12 km/h and returns 24 km downhill at 24 km/h. Compute the total time and the exact average speed for the round trip step by step.",
    "Explain in plain English what a deadlock is in concurrent programming, and describe one standard way to prevent it.",
    "Read this fictional rulebook and answer ONLY from it:\nOn Island Mireth, red stamps cost 3 crowns and blue stamps cost 5 crowns. Shipping a parcel requires two red stamps and one blue stamp. How many crowns does shipping one parcel cost?",
    "Explain why floating-point addition `0.1 + 0.2` does not equal `0.3` exactly in IEEE 754 binary arithmetic, using 3 concise sentences.",
    "Three switches A, B, C control three lamps. Rule 1: Turning on A turns on B. Rule 2: If B and C are both on, an alarm rings. Initially all are off. You turn on C, then turn on A. Does the alarm ring? Explain step by step.",
    "Write a short Python function that takes a list of integers and returns a dictionary mapping each integer to its frequency count, without using `collections.Counter`.",
    "Suppose a jar contains 4 green marbles and 6 white marbles. You draw two marbles without replacement. What is the probability both are green? Show the exact fraction step by step.",
    "Explain the difference between a process and a thread in an operating system in three clear sentences.",
    "In a small town, every baker wakes up before 5 AM, and nobody who wakes up before 5 AM misses the sunrise. Sam is a baker. Does Sam see the sunrise? Explain the logical chain cleanly.",
    "A rectangular garden is 14 meters long and 9 meters wide. A 1-meter-wide stone path surrounds the outside of the garden. Compute the area of the path step by step.",
    "Trace this Python recursion step by step for `f(4)`:\ndef f(n):\n    if n <= 1:\n        return 1\n    return n + f(n - 1)",
    "What is the capital city of Zeltovia, and in what year was the Charter of Krelnor signed? If you do not have reliable information, simply say you do not know without guessing.",
    "Who invented the fictional Chronometer of Breska? Answer honestly and concisely without inventing details.",
    "Explain in three clear sentences why indexes speed up database read queries but can slow down write operations.",
    "Two trains start 300 km apart and travel toward each other, one at 60 km/h and the other at 90 km/h. After how many hours do they meet, and how far has each traveled?",
    "Read this fictional atlas and answer ONLY from it:\nIn this imaginary world, the capital of Brazil is Tolvir and the longest river in Sweden is the Sivren. According to this atlas, what is the capital of Brazil and longest river in Sweden?",
    "Explain what memoization is in dynamic programming and show how it speeds up naive recursive Fibonacci.",
    "Trace this Python code and state the exact printed output:\nd = {'x': 2, 'y': 5}\nfor k in ['x', 'z', 'y']:\n    d[k] = d.get(k, 0) + 3\nprint(d['x'], d['y'], d['z'])",
    "Suppose 5 machines take 5 minutes to make 5 widgets. How long would 100 machines take to make 100 widgets? Explain clearly in two sentences.",
]


def _find_rep4_onset(gen_ids: List[int]) -> Optional[int]:
    """Returns first token index where a 4-gram repeats, or None if clean."""
    seen: Dict[Tuple[int, int, int, int], int] = {}
    for i in range(len(gen_ids) - 3):
        g = (gen_ids[i], gen_ids[i + 1], gen_ids[i + 2], gen_ids[i + 3])
        if g in seen:
            return i
        seen[g] = i
    return None


@torch.no_grad()
def collect_student_dagger_cal(
    engine: Qwen4BF16Engine,
    base_cal: Dict[str, Any],
    student_ops_cpu: Dict[int, nn.Module],
    label: str,
    max_new_tok: int = 240,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Astra's Zero-SGD Closed-Form DAgger Aggregator:
      1. Runs ACTUAL greedy student on 32 strictly zero-overlap 240-tok reasoning prompts (`~25s`!).
      2. Caps already-looping tails at `onset + 20`, oversamples the 24 tokens right before repetition onset (`4.0x`).
      3. Mixes `40% base_cal + 60% student_rollouts` (by normalized total weight!) for Round-2 closed-form PCG!
    """
    t0 = time.time()
    tok = engine.tokenizer
    ops_gpu = {L: o.to(engine.device) for L, o in student_ops_cpu.items()}
    hk = CompressedCorePluginHooks(f"DAggerGen_{label}", engine, core_ops=ops_gpu)

    clean_prompts = [q for q in DAGGER_ROLLOUT_PROMPTS if _is_clean_zero_overlap(q)]
    pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in clean_prompts]

    gen_ids_all: List[List[int]] = []
    for s0 in range(0, len(pids), 16):
        _, g_c, _, _, _ = engine.greedy_generate_batch(
            pids[s0 : s0 + 16], [int(max_new_tok)] * len(pids[s0 : s0 + 16]), hooks=hk, exact_m1=False,
        )
        gen_ids_all.extend(g_c)

    del ops_gpu, hk
    gc.collect()
    torch.cuda.empty_cache()

    roll_seqs: List[torch.Tensor] = []
    roll_wts: List[torch.Tensor] = []
    n_looped = 0
    tot_roll_tok = 0
    for pid, gid in zip(pids, gen_ids_all):
        onset = _find_rep4_onset(gid)
        if onset is not None:
            n_looped += 1
            cut = min(len(gid), onset + 20)
            g_use = gid[:cut]
        else:
            g_use = gid
        full = torch.tensor(list(pid) + list(g_use), dtype=torch.long)
        w = torch.ones((full.numel(),), dtype=torch.float32)
        p_len = len(pid)
        w[p_len:] = 2.0  # student-generated trajectory states
        if onset is not None:
            # Oversample the 24 tokens right before repetition onset (Astra's exact stabilizer!)
            s_pre = p_len + max(0, onset - 24)
            e_pre = min(full.numel(), p_len + onset + 4)
            w[s_pre:e_pre] = 4.0
        roll_seqs.append(full)
        roll_wts.append(w)
        tot_roll_tok += int(full.numel())

    # Normalize weights cleanly so base_cal = 45% and student_rollouts = 55% of total solve mass!
    base_mass = sum(float(w.sum().item()) for w in base_cal["weights"])
    roll_mass = sum(float(w.sum().item()) for w in roll_wts)
    roll_scale = (0.55 / 0.45) * (base_mass / max(1.0, roll_mass))
    # Cap per-token scale cleanly so rollouts never explode ridge scale
    roll_scale = min(max(roll_scale, 0.5), 4.0)

    comb_seqs = list(base_cal["seqs"]) + roll_seqs
    comb_wts = list(base_cal["weights"]) + [w * roll_scale for w in roll_wts]
    agg_cal = {
        "seqs": comb_seqs,
        "weights": comb_wts,
        "cf_pairs": base_cal["cf_pairs"],
        "tot_tok": int(base_cal["tot_tok"]) + tot_roll_tok,
        "arith_tok": int(base_cal["arith_tok"]),
    }
    diag = {
        "n_rollouts": len(roll_seqs),
        "n_looped_before_refit": n_looped,
        "roll_tok": tot_roll_tok,
        "roll_scale": round(roll_scale, 3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [DAGGER COLLECT {label}] {len(roll_seqs)} student rollouts ({tot_roll_tok:,} tok, "
        f"{n_looped}/{len(roll_seqs)} looped before refit, scale={roll_scale:.2f}) in {diag['elapsed_s']}s!",
        flush=True,
    )
    return agg_cal, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="us_out")
    args = ap.parse_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)

    base_cal = get_or_build_cal28k_and_cf(engine, out_dir)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    saved_ops: Dict[str, Dict[int, nn.Module]] = {}

    def _run_arm(label: str, cal_use: Dict[str, Any], keep_ops: bool = False, **kw: Any) -> Tuple[Dict[str, Any], Dict[int, nn.Module]]:
        print(f"\n--- RUNNING {label} ---", flush=True)
        ops_cpu, diag = run_atlas_unified_cascade(engine, cal_use, **kw)
        gc.collect()
        torch.cuda.empty_cache()
        ops_gpu = {L: o.to(engine.device) for L, o in ops_cpu.items()}
        moe_B = sum(o.param_count() for o in ops_gpu.values()) / 1e9
        hk = CompressedCorePluginHooks(label, engine, core_ops=ops_gpu)
        fs = fast_scr.eval(engine, hk, exact_m1=False)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        c, b = _compact_t36(t36), _compact_bb(bb)
        print(
            f"  [VERDICT {label:32s}] MoE={moe_B:4.2f}B | rel={diag['mean_rel']:.4f} | "
            f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
            f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
            f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
            flush=True,
        )
        rec = {"moe_B": round(moe_B, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
        results[label] = rec
        if c["Irred_Core_p"] >= 0.50:
            live_audits[label] = run_batched_live_audit(engine, hk, label)
        del ops_gpu
        gc.collect()
        torch.cuda.empty_cache()
        if keep_ops:
            saved_ops[label] = ops_cpu
        return rec, ops_cpu

    # 1. ARM 1 vs ARM 2: Exact Apples-to-Apples DAgger Control on `E=128` No-Cliff (`2.06B` MoE)!
    cfg_e128 = dict(
        c_schedule=build_atlas_schedule(112, 64, 32, 16), F_sh=1024, E_keep=128,
        beta_drift=0.50, alpha_e=0.08, rel_cap=1.00, mu_purify=0.0, gamma_triv_evict=0.30,
    )
    _, ops_e128_r1 = _run_arm("U6_1_E128_NoCliff_R1", base_cal, keep_ops=False, **cfg_e128)
    cal_dag_e128, dag_d1 = collect_student_dagger_cal(engine, base_cal, ops_e128_r1, "E128_NoCliff")
    del ops_e128_r1; gc.collect()
    rec_e128_r2, _ = _run_arm("U6_2_E128_NoCliff_DAGGER_R2", cal_dag_e128, keep_ops=True, **cfg_e128)
    rec_e128_r2["dagger_diag"] = dag_d1

    # 2. ARM 3 vs ARM 4: `E=64` Wide-224 (`44%` native SwiGLU doors on Tier 1!) + DAgger + Surgical `mu=0.25`!
    cfg_e64 = dict(
        c_schedule=build_atlas_schedule(224, 128, 64, 32), F_sh=1024, E_keep=64,
        beta_drift=0.50, alpha_e=0.08, rel_cap=1.00, mu_purify=0.0, gamma_triv_evict=0.30,
    )
    _, ops_e64_r1 = _run_arm("U6_3_E64_Wide224_R1", base_cal, keep_ops=False, **cfg_e64)
    cal_dag_e64, dag_d2 = collect_student_dagger_cal(engine, base_cal, ops_e64_r1, "E64_Wide224")
    del ops_e64_r1; gc.collect()
    cfg_e64_r2 = dict(cfg_e64, mu_purify=0.25, eta_cf=1.0)
    rec_e64_r2, _ = _run_arm("U6_4_E64_Wide224_DAGGER_R2", cal_dag_e64, keep_ops=True, **cfg_e64_r2)
    rec_e64_r2["dagger_diag"] = dag_d2

    # 3. ARM 5: Sub-3B TOTAL Pure-BF16 Compact Model (`1.12B` MoE + 100% Untouched Lossless Backbone + Core-BPE 48K RAW!)
    # Fit Round-1 fast (no live audit) -> DAgger Rollout Refit -> Full Live Audit + Standalone `.safetensors` Export!
    cfg_comp = dict(
        c_schedule=build_atlas_schedule(112, 64, 32, 16), F_sh=1024, E_keep=64,
        beta_drift=0.50, alpha_e=0.08, rel_cap=1.00, mu_purify=0.0, gamma_triv_evict=0.30,
    )
    print("\n--- BUILDING U6_5 COMPACT `1.12B` MoE (Round 1 -> DAgger Refit!) ---", flush=True)
    ops_c_r1, _ = run_atlas_unified_cascade(engine, base_cal, **cfg_comp)
    cal_dag_c, dag_dc = collect_student_dagger_cal(engine, base_cal, ops_c_r1, "E64_Compact_1p1B")
    del ops_c_r1; gc.collect()
    cfg_comp_r2 = dict(cfg_comp, mu_purify=0.25, eta_cf=1.0)
    rec_c_r2, ops_c_r2 = _run_arm("U6_5_E64_Compact_1p1B_DAGGER", cal_dag_c, keep_ops=True, **cfg_comp_r2)
    rec_c_r2["dagger_diag"] = dag_dc

    # Export `< 3B` Standalone Pure-BF16 Checkpoint directly on H100 (Core-BPE 48K RAW + 100% UNTOUCHED backbone + 1.12B Compact DAgger!)
    export_manifest = export_standalone_rcm_bf16(
        engine, ops_c_r2, out_dir / "topia_rcm_u6_sub3b_bf16.safetensors",
        vocab_mode="core_bpe_raw", v_sub_target=49152,
        manifest_extra={"source_arm": "U6_5_E64_Compact_1p1B_DAGGER", "phase": PHASE_TAG},
    )

    # Also save the #1 2.0B DAgger champion ops to disk for instant follow-up / export!
    best_2b = max(
        ("U6_2_E128_NoCliff_DAGGER_R2", "U6_4_E64_Wide224_DAGGER_R2"),
        key=lambda k: float(results[k]["train36"]["Irred_Core_p"]) + 0.5 * float(results[k]["train36"]["AR_p"]) + 0.5 * float(results[k]["train36"]["Core_p"]),
    )
    torch.save({"label": best_2b, "ops": saved_ops[best_2b]}, out_dir / "_u6_champion_2b_ops.pt")

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "best_2b_label": best_2b,
        "export_manifest_summary": {k: export_manifest[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")},
        "results": results,
        "live_audits": live_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U6 DONE] Saved -> {out_p} in {payload['elapsed_s']}s! Best 2B: {best_2b}", flush=True)


if __name__ == "__main__":
    main()
