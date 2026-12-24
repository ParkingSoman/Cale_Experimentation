#!/usr/bin/env python3
"""PROCESS 2 (Siloed Evaluator): 100% Standalone 4D Evaluation — NEVER IMPORTS QWEN!

Physical Silo Law:
  - Asserts `qwen4_q4_engine` is NOT imported and NEVER opens any Qwen4-35B checkpoint.
  - Loads ONLY the tiny `out/silo_4d_model.npz` + `out/silo_4d_eval_inputs.npz` exported by Process 1.
  - Evaluates raw unsolved 1-shot prompts (ZERO `<think>` cheat sheets!):
      1. Held-out Non-Code (`board_games`, 64 prompts, 4 Kantian axes)
      2. Zero-shot Unseen Boolean Python (`copy`, `depth 1..8`, `SELECT`, `XOR`, 56 prompts)
      3. Encyclopedia Trivia Destruction Check (6 probes)
  - Runs clean side-by-side ablations inside the silo:
      * `Kant_4D` (Two-Lane MLP-Free + Shared+MoE Neurons)
      * `Kant_4D` (Two-Lane MLP-Free + Shared Neurons Only)
      * `Kant_4D` (Two-Lane MLP-Free + M=0 ZERO NEURONS!)
      * `Kant_4D` (Pure-4D Self-Contained Attention — ZERO Lane-1 packets!)
      * Leave-One-Axis-Out Ablation on `Kant_4D` (zeroing each axis 0..3 to test multi-axis necessity!)
      * Matched 4D Controls: `Ctrl_Random_4D`, `Ctrl_PCA_4D`, fixed `Ctrl_Shuffled_4D`, `Ctrl_Permuted_Writes_4D`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

# HARD SILO GUARD: Qwen4-35B MUST NEVER BE LOADED IN THIS PROCESS!
assert "qwen4_q4_engine" not in sys.modules, "SILO VIOLATION: Qwen engine was imported!"

THIS_DIR = Path(__file__).resolve().parent
OUT_DIR = THIS_DIR / "out"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from compiled_4d_mlx import StandaloneSilo4DCore, load_silo_arm_from_npz  # noqa: E402

KANT_AXIS_NAMES = ("affirm_negate", "persist_bind", "causal_cond", "consistent_contradict")


def compute_auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    tot = len(pos) * len(neg)
    if tot == 0:
        return 0.5
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos for n in neg)
    return round(float(wins / tot), 4)


def score_grouped(
    scores: np.ndarray,
    golds: Sequence[bool],
    groups: Sequence[str],
    inits: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    by_grp: Dict[str, Any] = {}
    for grp in sorted(set(groups)):
        idxs = [i for i, g in enumerate(groups) if g == grp]
        pos_s = [float(scores[i]) for i in idxs if golds[i]]
        neg_s = [float(scores[i]) for i in idxs if not golds[i]]
        ok = [(scores[i] > 0.0) if golds[i] else (scores[i] < 0.0) for i in idxs]
        margs = [(scores[i] if golds[i] else -scores[i]) for i in idxs]
        row: Dict[str, Any] = {
            "n": len(idxs),
            "acc": round(float(np.mean(ok)), 4),
            "auroc": compute_auroc(pos_s, neg_s),
            "mean_margin": round(float(np.mean(margs)), 4),
        }
        if inits is not None and grp in ("select_table", "xor_table"):
            st_m: Dict[Tuple[int, int], List[float]] = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
            for i in idxs:
                st_m[(int(inits[i, 0]), int(inits[i, 1]))].append(float(scores[i]))
            if all(len(st_m[k]) > 0 for k in st_m):
                f11, f10, f01, f00 = (float(np.mean(st_m[k])) for k in ((1, 1), (1, 0), (0, 1), (0, 0)))
                row["interaction_I"] = round(f11 - f10 - f01 + f00, 4)
        by_grp[grp] = row
    mean_acc = round(float(np.mean([v["acc"] for v in by_grp.values()])), 4)
    mean_auc = round(float(np.mean([v["auroc"] for v in by_grp.values()])), 4)
    mean_marg = round(float(np.mean([v["mean_margin"] for v in by_grp.values()])), 4)
    return {"mean_acc": mean_acc, "mean_auroc": mean_auc, "mean_margin": mean_marg, "by_group": by_grp}


def main() -> None:
    t0_all = time.perf_counter()
    assert "qwen4_q4_engine" not in sys.modules, "SILO VIOLATION!"

    model_p = OUT_DIR / "silo_4d_model.npz"
    eval_p = OUT_DIR / "silo_4d_eval_inputs.npz"
    meta_p = OUT_DIR / "silo_4d_export_meta.json"
    if not model_p.exists() or not eval_p.exists():
        raise FileNotFoundError("Run Process 1 (`export_4d_silo.py`) first!")

    mod = np.load(str(model_p), allow_pickle=False)
    ev = np.load(str(eval_p), allow_pickle=False)
    export_meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

    n_ho, n_py, n_triv = [int(x) for x in ev["n_counts"]]
    N_tot = n_ho + n_py + n_triv
    lps = ev["left_pads"].astype(np.int32)
    T_max = int(ev["Z0__Kant_4D"].shape[1])
    valid_mask_mx = mx.array(np.arange(T_max, dtype=np.int32)[None, :] >= lps[:, None])

    ho_golds = [bool(x) for x in ev["ho_golds_yes"]]
    ho_groups = [str(x) for x in ev["ho_groups"]]
    py_golds = [bool(x) for x in ev["py_golds_true"]]
    py_groups = [str(x) for x in ev["py_groups"]]
    py_inits = ev["py_inits"].astype(np.int32)

    # Load strictly MLP-free Lane-1 addressing packets onto MLX
    lane1: Dict[str, Dict[int, mx.array]] = {"fa_alpha": {}, "dn_q": {}, "dn_k": {}, "dn_a": {}, "dn_b": {}}
    for L in range(40):
        if f"l1_fa_alpha_L{L:02d}" in ev:
            lane1["fa_alpha"][L] = mx.array(ev[f"l1_fa_alpha_L{L:02d}"].astype(np.float32))
        if f"l1_dn_q_L{L:02d}" in ev:
            lane1["dn_q"][L] = mx.array(ev[f"l1_dn_q_L{L:02d}"].astype(np.float32))
            lane1["dn_k"][L] = mx.array(ev[f"l1_dn_k_L{L:02d}"].astype(np.float32))
            lane1["dn_a"][L] = mx.array(ev[f"l1_dn_a_L{L:02d}"].astype(np.float32))
            lane1["dn_b"][L] = mx.array(ev[f"l1_dn_b_L{L:02d}"].astype(np.float32))

    # Reference 1-shot 35B teacher ceiling (saved during export)
    ref_ho = score_grouped(ev["teacher_ref_yn_scores"], ho_golds, ho_groups)
    ref_py = score_grouped(ev["teacher_ref_tf_scores"], py_golds, py_groups, py_inits)
    ref_triv_acc = round(float(np.mean(ev["teacher_ref_triv_scores"] > 0.0)), 4)

    print("=== PROCESS 2: 100% PHYSICALLY SILOED 4D EVAL (ZERO QWEN IMPORTED!) ===", flush=True)
    print(
        f"  {'[Ref] Full 35B Teacher (1-shot)':40s} | BG Acc={ref_ho['mean_acc']:.3f} AUC={ref_ho['mean_auroc']:.3f} "
        f"| Py Acc={ref_py['mean_acc']:.3f} AUC={ref_py['mean_auroc']:.3f} | Triv={ref_triv_acc:.2f}",
        flush=True,
    )

    runs: List[Tuple[str, str, str, bool, bool, Optional[int]]] = [
        # (label, arm_name, attn_mode, use_shared, use_moe, zero_axis)
        ("Kant_4D__TwoLane_Shared+MoE", "Kant_4D", "two_lane", True, True, None),
        ("Kant_4D__TwoLane_SharedOnly", "Kant_4D", "two_lane", True, False, None),
        ("Kant_4D__TwoLane_M0_ZeroNeurons", "Kant_4D", "two_lane", False, False, None),
        ("Kant_4D__Pure4D_Shared+MoE", "Kant_4D", "pure_4d", True, True, None),
        ("Kant_4D__Pure4D_M0_ZeroNeurons", "Kant_4D", "pure_4d", False, False, None),
        ("Ctrl_Random_4D__TwoLane_Shared+MoE", "Ctrl_Random_4D", "two_lane", True, True, None),
        ("Ctrl_PCA_4D__TwoLane_Shared+MoE", "Ctrl_PCA_4D", "two_lane", True, True, None),
        ("Ctrl_Shuffled_4D__TwoLane_Shared+MoE", "Ctrl_Shuffled_4D", "two_lane", True, True, None),
        ("Ctrl_Permuted_Writes_4D__TwoLane", "Ctrl_Permuted_Writes_4D", "two_lane", True, True, None),
    ]
    # Add Leave-One-Axis-Out causal ablations on Kant_4D (testing multi-axis necessity!)
    for ax_i, ax_name in enumerate(KANT_AXIS_NAMES):
        runs.append((f"Kant_4D__DropAxis_{ax_i}_{ax_name}", "Kant_4D", "two_lane", True, True, ax_i))

    loaded_cores: Dict[str, StandaloneSilo4DCore] = {}
    results: Dict[str, Any] = {}

    for label, arm, attn_mode, use_sh, use_moe, z_ax in runs:
        if arm not in loaded_cores:
            loaded_cores[arm] = StandaloneSilo4DCore(load_silo_arm_from_npz(mod, arm))
        core = loaded_cores[arm]
        Z0_mx = mx.array(ev[f"Z0__{arm}"].astype(np.float32))
        t1 = time.perf_counter()
        Z_out, diag = core.forward(
            Z0_mx,
            valid_mask=valid_mask_mx,
            lane1=lane1 if attn_mode == "two_lane" else None,
            attn_mode=attn_mode,
            use_shared=use_sh,
            use_moe=use_moe,
            zero_axis=z_ax,
        )
        mx.eval(Z_out)
        dt_ms = round((time.perf_counter() - t1) * 1000.0, 1)
        z_fin = np.array(Z_out[:, -1, :], dtype=np.float64)  # [N_tot, 4]

        # Zero-fit 4D linear readouts (4 floats + 1 bias!)
        ro_yn_w = mod[f"ro_yn_w__{arm}"].astype(np.float64)
        ro_yn_b = float(mod[f"ro_yn_b__{arm}"])
        ro_tf_w = mod[f"ro_tf_w__{arm}"].astype(np.float64)
        ro_tf_b = float(mod[f"ro_tf_b__{arm}"])
        ro_tr_w = mod[f"ro_triv_w__{arm}"].astype(np.float64)
        ro_tr_b = mod[f"ro_triv_b__{arm}"].astype(np.float64)

        sc_ho = z_fin[:n_ho] @ ro_yn_w + ro_yn_b
        sc_py = z_fin[n_ho : n_ho + n_py] @ ro_tf_w + ro_tf_b
        sc_tr = np.sum(z_fin[n_ho + n_py :] * ro_tr_w, axis=-1) + ro_tr_b

        res_ho = score_grouped(sc_ho, ho_golds, ho_groups)
        res_py = score_grouped(sc_py, py_golds, py_groups, py_inits)
        triv_acc = round(float(np.mean(sc_tr > 0.0)), 4)
        mean_cour = round(float(np.mean(diag["mean_courier_norm_per_layer"])), 4)
        mean_sh = round(float(np.mean(diag["mean_shared_neuron_norm_per_layer"])), 4)
        mean_moe = round(float(np.mean(diag["mean_moe_neuron_norm_per_layer"])), 4)

        results[label] = {
            "arm": arm,
            "attn_mode": attn_mode,
            "use_shared": use_sh,
            "use_moe": use_moe,
            "zero_axis": z_ax,
            "elapsed_ms": dt_ms,
            "board_games": res_ho,
            "python_unsolved_1shot": res_py,
            "trivia_pair_acc": triv_acc,
            "mean_courier_norm": mean_cour,
            "mean_shared_neuron_norm": mean_sh,
            "mean_moe_neuron_norm": mean_moe,
            "z_final_std_per_axis": [round(float(x), 4) for x in np.std(z_fin, axis=0)],
        }
        print(
            f"  {label:40s} ({dt_ms:6.1f}ms) | BG Acc={res_ho['mean_acc']:.3f} AUC={res_ho['mean_auroc']:.3f} "
            f"| Py Acc={res_py['mean_acc']:.3f} AUC={res_py['mean_auroc']:.3f} | Triv={triv_acc:.2f} "
            f"| ||c||={mean_cour:.3f} ||sh||={mean_sh:.3f} ||moe||={mean_moe:.3f}",
            flush=True,
        )

    assert "qwen4_q4_engine" not in sys.modules, "SILO VIOLATION!"

    report = {
        "silo_verified_qwen_not_imported": ("qwen4_q4_engine" not in sys.modules),
        "export_meta": export_meta,
        "teacher_1shot_reference": {
            "board_games": ref_ho,
            "python_unsolved_1shot": ref_py,
            "trivia_pair_acc": ref_triv_acc,
        },
        "silo_4d_results": results,
        "eval_total_elapsed_s": round(time.perf_counter() - t0_all, 2),
    }
    out_p = OUT_DIR / "report_4d_silo_clean.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[PROCESS 2 DONE in {report['eval_total_elapsed_s']}s] Saved {out_p.name} (Qwen NEVER imported!)", flush=True)


if __name__ == "__main__":
    main()
