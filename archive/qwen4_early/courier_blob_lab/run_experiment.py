#!/usr/bin/env python3
"""Runner for the 3-Direction 'Reasoning Blob + Attention Courier' Litmus Test.

Usage:
  # 100% sandboxed synthetic smoke verification (<2s):
  python run_experiment.py --smoke

  # Local Apple M5 pure-BF16 runs ($0 Colab credits):
  python run_experiment.py --stage qualify,steer
  python run_experiment.py --stage blob
  python run_experiment.py --stage all
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from adapter import InterventionSpec, MlxCourierAdapter, ToyCourierModel
from basis import (
    audit_attention_alignment,
    build_jacobian_pullback_bases,
    build_matched_control_bases,
    build_steering_bases,
    collect_discover_traces,
    extract_steering_vectors,
    orthonormalize_cols,
    unit_vec,
)
from tasks import ALL_FACULTIES, PRIMARY_FACULTIES, TaskItem, build_benchmark, grade_yes_no_output

OUT_DIR = Path(__file__).resolve().parent / "out"


def _log_softmax_pair(logits: np.ndarray, gold_id: int, foil_id: int) -> Tuple[float, float]:
    """Returns (gold_minus_foil_margin_nats, p_gold_vs_pair)."""
    g = float(logits[gold_id])
    f = float(logits[foil_id])
    margin = g - f
    m = max(g, f)
    p = float(np.exp(g - m) / (np.exp(g - m) + np.exp(f - m)))
    return margin, p


def eval_items(
    adapter: Any,
    items: Sequence[TaskItem],
    iv: Optional[InterventionSpec] = None,
    run_greedy: bool = True,
    max_new_tokens: int = 12,
) -> Dict[str, Any]:
    """Evaluates items with exact logit margin AND (optionally) full live greedy rollouts."""
    yes_id = adapter.token_id_for_word("Yes")
    no_id = adapter.token_id_for_word("No")
    id_map = {"Yes": yes_id, "No": no_id}

    per_fac: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    for it in items:
        pids = adapter.encode_prompt(it.prompt)
        tr = adapter.forward_trace(pids, iv=iv)
        margin, p_gold = _log_softmax_pair(tr.logits_last, id_map[it.gold], id_map[it.foil])
        logit_ok = margin > 0.0

        greedy_txt = ""
        greedy_ok = logit_ok
        rep4 = 0.0
        if run_greedy:
            greedy_txt, _, rep4 = adapter.generate_greedy_text(pids, iv=iv, max_new_tokens=max_new_tokens)
            greedy_ok = grade_yes_no_output(greedy_txt, it.gold, it.foil) and (rep4 < 0.15)

        rec = {
            "id": it.item_id,
            "faculty": it.faculty,
            "template": it.template_tag,
            "gold": it.gold,
            "margin": round(margin, 4),
            "p_gold": round(p_gold, 4),
            "logit_ok": bool(logit_ok),
            "greedy_ok": bool(greedy_ok),
            "rep4": round(rep4, 4),
            "greedy_text": greedy_txt[:80],
        }
        rows.append(rec)

    for f in ALL_FACULTIES:
        sub = [r for r in rows if r["faculty"] == f]
        if not sub:
            continue
        per_fac[f] = {
            "n": len(sub),
            "logit_acc": round(float(np.mean([r["logit_ok"] for r in sub])), 4),
            "greedy_acc": round(float(np.mean([r["greedy_ok"] for r in sub])), 4),
            "mean_margin": round(float(np.mean([r["margin"] for r in sub])), 4),
            "max_rep4": round(float(max(r["rep4"] for r in sub)), 4),
        }

    prim_sub = [r for r in rows if r["faculty"] in PRIMARY_FACULTIES]
    epi_sub = [r for r in rows if r["faculty"] == "epistemic"]
    summary = {
        "primary3_logit_acc": round(float(np.mean([r["logit_ok"] for r in prim_sub])), 4) if prim_sub else 0.0,
        "primary3_greedy_acc": round(float(np.mean([r["greedy_ok"] for r in prim_sub])), 4) if prim_sub else 0.0,
        "primary3_margin": round(float(np.mean([r["margin"] for r in prim_sub])), 4) if prim_sub else 0.0,
        "epistemic_logit_acc": round(float(np.mean([r["logit_ok"] for r in epi_sub])), 4) if epi_sub else 0.0,
        "epistemic_greedy_acc": round(float(np.mean([r["greedy_ok"] for r in epi_sub])), 4) if epi_sub else 0.0,
        "epistemic_margin": round(float(np.mean([r["margin"] for r in epi_sub])), 4) if epi_sub else 0.0,
        "per_faculty": per_fac,
        "sample_outputs": {
            f: [
                {"id": r["id"], "gold": r["gold"], "ok": r["greedy_ok"], "margin": r["margin"], "text": r["greedy_text"]}
                for r in rows
                if r["faculty"] == f
            ][:4]
            for f in ALL_FACULTIES
        },
    }
    return summary


def run_conservation_and_vjp_checks(adapter: Any, sample_item: TaskItem) -> Dict[str, Any]:
    """Verifies exact det==0.0, exact k=D conservation, and exact VJP vs finite-difference parity."""
    pids = adapter.encode_prompt(sample_item.prompt)
    tr1 = adapter.forward_trace(pids)
    tr2 = adapter.forward_trace(pids)
    det_err = float(np.max(np.abs(tr1.logits_last - tr2.logits_last)))

    # Conservation: full-rank identity Q = I on mlp_write_blob must match baseline
    eye_map = {L: np.eye(adapter.D, dtype=np.float64) for L in range(adapter.R)}
    tr_cons = adapter.forward_trace(pids, iv=InterventionSpec(mode="mlp_write_blob", bases=eye_map))
    cons_err = float(np.max(np.abs(tr1.logits_last - tr_cons.logits_last)))

    # Jacobian VJP spot check against central finite differences on 1 random unit direction at layer L_probe
    target_L = min(adapter.R - 1, max(1, adapter.R // 2))
    probe_L = max(0, target_L - 1)
    rng = np.random.default_rng(99)
    v_t = unit_vec(rng.standard_normal(adapter.D))
    d_probe = unit_vec(rng.standard_normal(adapter.D))
    pb = adapter.jacobian_pullback_last_pos(pids, target_layer=target_L, v_target=v_t)
    vjp_dd = float(np.dot(pb[probe_L], d_probe))

    eps = 1e-2 if isinstance(adapter, MlxCourierAdapter) else 1e-5
    tr_p = adapter.forward_trace(
        pids,
        iv=InterventionSpec(
            mode="steer_mlp_write",
            steer_vecs={probe_L: d_probe},
            alpha=eps,
            layers=[probe_L],
            last_pos_only=True,
        ),
    )
    tr_m = adapter.forward_trace(
        pids,
        iv=InterventionSpec(
            mode="steer_mlp_write",
            steer_vecs={probe_L: d_probe},
            alpha=-eps,
            layers=[probe_L],
            last_pos_only=True,
        ),
    )
    fd_dd = float(np.dot(v_t, tr_p.h_mean[target_L] - tr_m.h_mean[target_L]) / (2.0 * eps))
    rel_err = abs(vjp_dd - fd_dd) / max(1e-6, abs(fd_dd), abs(vjp_dd))
    return {
        "det_err": det_err,
        "conservation_kD_max_logit_err": round(cons_err, 6),
        "vjp_target_layer": target_L,
        "vjp_probe_layer": probe_L,
        "vjp_directional_deriv": round(vjp_dd, 6),
        "fd_directional_deriv": round(fd_dd, 6),
        "vjp_vs_fd_rel_err": round(rel_err, 5),
    }


def run_stage1_steering(
    adapter: Any,
    heldout: Sequence[TaskItem],
    traces: Dict[str, Any],
    s_info: Dict[str, Any],
    alphas: Sequence[float] = (-2.0, -1.0, 0.0, 1.0, 2.0),
) -> Dict[str, Any]:
    """Tests single-vector causal activation steering extrapolation & specificity on heldout prompts."""
    R, D = adapter.R, adapter.D
    rng = np.random.default_rng(2026)
    results: Dict[str, Any] = {}

    # Steer a 3-layer band centered on each faculty's discover-selected peak layer (strictly chosen on discover!)
    for f in ALL_FACULTIES:
        peak = int(s_info["peak_layers"][f])
        band = sorted(set(max(0, min(R - 1, L)) for L in (peak - 1, peak, peak + 1)))
        # Scale by per-layer sigma / len(band) so alpha=1.0 is ~1 RMS MLP step across the band
        v_raw = {L: s_info["vecs"][f][L] * (traces["sigma_mlp"][L] / len(band)) for L in band}
        v_rand = {L: unit_vec(rng.standard_normal(D)) * (traces["sigma_mlp"][L] / len(band)) for L in band}

        f_items = [it for it in heldout if it.faculty == f]
        other_items = [it for it in heldout if it.faculty != f][: len(f_items)]

        sweep: Dict[str, Any] = {"peak_layer": peak, "band": band, "target": {}, "cross_faculty": {}, "random_ctrl": {}}
        for a in alphas:
            ak = f"{a:+.1f}"
            if a == 0.0:
                t_res = eval_items(adapter, f_items, iv=None, run_greedy=False)
                o_res = eval_items(adapter, other_items, iv=None, run_greedy=False)
                r_res = t_res
            else:
                iv_f = InterventionSpec(mode="steer_mlp_write", steer_vecs=v_raw, alpha=a, layers=band, last_pos_only=True)
                iv_r = InterventionSpec(mode="steer_mlp_write", steer_vecs=v_rand, alpha=a, layers=band, last_pos_only=True)
                t_res = eval_items(adapter, f_items, iv=iv_f, run_greedy=False)
                o_res = eval_items(adapter, other_items, iv=iv_f, run_greedy=False)
                r_res = eval_items(adapter, f_items, iv=iv_r, run_greedy=False)

            t_m = t_res["per_faculty"][f]
            o_margins = [v["mean_margin"] for v in o_res["per_faculty"].values()]
            o_accs = [v["logit_acc"] for v in o_res["per_faculty"].values()]
            r_m = r_res["per_faculty"][f]
            sweep["target"][ak] = {"acc": t_m["logit_acc"], "margin": t_m["mean_margin"]}
            sweep["cross_faculty"][ak] = {"acc": round(float(np.mean(o_accs)), 4), "margin": round(float(np.mean(o_margins)), 4)}
            sweep["random_ctrl"][ak] = {"acc": r_m["logit_acc"], "margin": r_m["mean_margin"]}

        # Causal steering spread = margin(+2) - margin(-2) (or max - min)
        sweep["causal_margin_spread"] = round(
            sweep["target"][f"{alphas[-1]:+.1f}"]["margin"] - sweep["target"][f"{alphas[0]:+.1f}"]["margin"], 4
        )
        sweep["random_margin_spread"] = round(
            sweep["random_ctrl"][f"{alphas[-1]:+.1f}"]["margin"] - sweep["random_ctrl"][f"{alphas[0]:+.1f}"]["margin"], 4
        )
        results[f] = sweep
    return results


def run_stage3_blob_factorial(
    adapter: Any,
    discover: Sequence[TaskItem],
    heldout: Sequence[TaskItem],
    traces: Dict[str, Any],
    s_info: Dict[str, Any],
    s_info_in: Dict[str, Any],
    run_greedy: bool = True,
) -> Dict[str, Any]:
    """Runs the full Courier + 3D Reasoning Blob factorial, 3D -> 4D unlock, and dimension ladder."""
    mu_out = traces["mu_out"]
    mu_in = traces["mu_in"]
    mu_h = traces["mu_h"]

    # Build primary 1D, 3D, and 4D (+Epistemic unlock) bases (both CAA-mean and label-free SVD1!)
    b1 = build_steering_bases(s_info, ("deduction",))
    b3 = build_steering_bases(s_info, PRIMARY_FACULTIES)
    b4 = build_steering_bases(s_info, ALL_FACULTIES)
    b3_svd = build_steering_bases(s_info, PRIMARY_FACULTIES, vec_key="svd_vecs")
    b4_svd = build_steering_bases(s_info, ALL_FACULTIES, vec_key="svd_vecs")
    b3_in = build_steering_bases(s_info_in, PRIMARY_FACULTIES)
    b4_in = build_steering_bases(s_info_in, ALL_FACULTIES)

    # Exact Jacobian pullback bases (3D and 4D)
    n_pb = 2 if isinstance(adapter, MlxCourierAdapter) else 4
    Q_jac_3, jac3_meta = build_jacobian_pullback_bases(adapter, discover, s_info, PRIMARY_FACULTIES, n_prompts_per_faculty=n_pb)
    Q_jac_4, jac4_meta = build_jacobian_pullback_bases(
        adapter, discover, s_info, ALL_FACULTIES, target_layer=jac3_meta["target_layer"], n_prompts_per_faculty=n_pb
    )

    # Matched rank-3 and rank-4 controls (strictly from discover!)
    ctrl3 = build_matched_control_bases(traces, k=3, field="m_out", seed=123, faculties=PRIMARY_FACULTIES)
    ctrl3_s2 = build_matched_control_bases(traces, k=3, field="m_out", seed=456, faculties=PRIMARY_FACULTIES)
    ctrl4 = build_matched_control_bases(traces, k=4, field="m_out", seed=789, faculties=ALL_FACULTIES)

    # Stage 2 Attention-in-Space alignment audit on heldout prompts!
    attn_audit_3 = audit_attention_alignment(adapter, heldout, b3["per_layer"], ctrl3["random"])
    attn_audit_jac3 = audit_attention_alignment(adapter, heldout, Q_jac_3, ctrl3["random"])

    arms: List[Tuple[str, Optional[InterventionSpec]]] = [
        ("00_Baseline_Full", None),
        ("01_GlobalResidual_3D_Steer", InterventionSpec(mode="global_residual", bases=b3["per_layer"], mu_h=mu_h)),
        ("02_CourierOnly_k0_NeutralAnchor", InterventionSpec(mode="courier_only", mu_out=mu_out)),
        ("02b_CourierOnly_k0_ZeroMLP", InterventionSpec(mode="courier_only", mu_out=None)),
        ("03_Courier_1D_Deduction", InterventionSpec(mode="mlp_write_blob", bases=b1["per_layer"], mu_out=mu_out)),
        ("04_Courier_3D_Steer_PerLayer", InterventionSpec(mode="mlp_write_blob", bases=b3["per_layer"], mu_out=mu_out)),
        ("04a_Courier_3D_ContrastiveSVD1", InterventionSpec(mode="mlp_write_blob", bases=b3_svd["per_layer"], mu_out=mu_out)),
        ("04b_Courier_3D_Steer_ZeroAnchor", InterventionSpec(mode="mlp_write_blob", bases=b3["per_layer"], mu_out=None)),
        ("05_Courier_3D_JacobianPullback", InterventionSpec(mode="mlp_write_blob", bases=Q_jac_3, mu_out=mu_out)),
        ("06_Courier_3D_GlobalShared", InterventionSpec(mode="mlp_write_blob", bases=b3["global"], mu_out=mu_out)),
        ("07_Ctrl_3D_Random_s1", InterventionSpec(mode="mlp_write_blob", bases=ctrl3["random"], mu_out=mu_out)),
        ("07b_Ctrl_3D_Random_s2", InterventionSpec(mode="mlp_write_blob", bases=ctrl3_s2["random"], mu_out=mu_out)),
        ("08_Ctrl_3D_PCA", InterventionSpec(mode="mlp_write_blob", bases=ctrl3["pca"], mu_out=mu_out)),
        ("09_Ctrl_3D_Reversed", InterventionSpec(mode="mlp_write_blob", bases=ctrl3["reversed"], mu_out=mu_out)),
        ("10_Unlock_4D_Steer_PlusEpistemic", InterventionSpec(mode="mlp_write_blob", bases=b4["per_layer"], mu_out=mu_out)),
        ("10a_Unlock_4D_ContrastiveSVD1", InterventionSpec(mode="mlp_write_blob", bases=b4_svd["per_layer"], mu_out=mu_out)),
        ("11_Unlock_4D_Jacobian_PlusEpistemic", InterventionSpec(mode="mlp_write_blob", bases=Q_jac_4, mu_out=mu_out)),
        ("12_Ctrl_4D_Random", InterventionSpec(mode="mlp_write_blob", bases=ctrl4["random"], mu_out=mu_out)),
        ("13_Ctrl_4D_PCA", InterventionSpec(mode="mlp_write_blob", bases=ctrl4["pca"], mu_out=mu_out)),
        ("14_MLP_IO_3D_Steer", InterventionSpec(mode="mlp_io_blob", bases=b3["per_layer"], in_bases=b3_in["per_layer"], mu_out=mu_out, mu_in=mu_in)),
        ("15_MLP_IO_4D_Steer", InterventionSpec(mode="mlp_io_blob", bases=b4["per_layer"], in_bases=b4_in["per_layer"], mu_out=mu_out, mu_in=mu_in)),
    ]

    # Dimension ladder using steering-seeded + discover-PCA completion (k = 8, 16, 32, 64 where k < D)
    ladder_ks = [k for k in (8, 16, 32, 64, 128) if k < adapter.D]
    for k in ladder_ks:
        c_k = build_matched_control_bases(traces, k=k, field="m_out", seed=1000 + k, faculties=ALL_FACULTIES)
        # Seed top-4 with steering basis, complete orthogonal complement up to k with discover PCA!
        seeded_k: Dict[int, np.ndarray] = {}
        for L in range(adapter.R):
            Q4 = b4["per_layer"][L]
            Qp = c_k["pca"][L]
            cols = [Q4[:, i] for i in range(Q4.shape[1])] + [Qp[:, j] for j in range(Qp.shape[1])]
            seeded_k[L] = orthonormalize_cols(cols)[:, :k]
        arms.append((f"16_Ladder_k{k:03d}_SteerSeeded", InterventionSpec(mode="mlp_write_blob", bases=seeded_k, mu_out=mu_out)))
        arms.append((f"16_Ladder_k{k:03d}_PCA_Only", InterventionSpec(mode="mlp_write_blob", bases=c_k["pca"], mu_out=mu_out)))

    arm_results: Dict[str, Any] = {}
    for name, iv in arms:
        t0 = time.perf_counter()
        # Run greedy on all key conceptual arms; keep ladder fast with logit+greedy on small suites
        do_greedy = run_greedy and (not name.startswith("16_Ladder_") or name.endswith("k016_SteerSeeded") or name.endswith("k064_SteerSeeded"))
        res = eval_items(adapter, heldout, iv=iv, run_greedy=do_greedy)
        res["elapsed_s"] = round(time.perf_counter() - t0, 2)
        arm_results[name] = res
        pf = res["per_faculty"]
        print(
            f"  [{name:36s}] P3_acc={res['primary3_greedy_acc' if do_greedy else 'primary3_logit_acc']:.3f} "
            f"(m={res['primary3_margin']:+.2f}) | "
            f"Ded={pf['deduction']['mean_margin']:+.2f} Ind={pf['induction']['mean_margin']:+.2f} "
            f"Con={pf['contradiction']['mean_margin']:+.2f} | "
            f"Epi_acc={res['epistemic_greedy_acc' if do_greedy else 'epistemic_logit_acc']:.3f} "
            f"(m={res['epistemic_margin']:+.2f}) [{res['elapsed_s']:.1f}s]",
            flush=True,
        )

    return {
        "jacobian_3d_meta": jac3_meta,
        "jacobian_4d_meta": jac4_meta,
        "attention_alignment_3d_steer": attn_audit_3,
        "attention_alignment_3d_jacobian": attn_audit_jac3,
        "arms": arm_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="3-Direction Courier + Reasoning Blob Litmus Test")
    ap.add_argument("--smoke", action="store_true", help="Run fast sandboxed pure-NumPy ToyCourierModel smoke test")
    ap.add_argument("--stage", type=str, default="all", help="Comma-separated stages: qualify,steer,blob,all")
    ap.add_argument("--ckpt", type=str, default="", help="Optional path to local MLX RCM .safetensors checkpoint")
    ap.add_argument("--n_per_faculty", type=int, default=8, help="Items per faculty per split (default 8)")
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    t_start = time.perf_counter()
    stages = set(s.strip().lower() for s in args.stage.split(",") if s.strip())
    if "all" in stages or args.smoke:
        stages = {"qualify", "steer", "blob"}

    bench = build_benchmark(n_per_faculty=args.n_per_faculty)
    discover, heldout = bench["discover"], bench["heldout"]

    if args.smoke:
        print("[COURIER_BLOB SMOKE] Running pure-NumPy ToyCourierModel (100% sandboxed)...", flush=True)
        adapter: Any = ToyCourierModel(n_layers=4, d_model=24, d_mlp=48, seed=7)
        tag = "smoke_toy"
    else:
        ckpt_p = Path(args.ckpt) if args.ckpt else MlxCourierAdapter.DEFAULT_CKPT
        print(f"[COURIER_BLOB M5] Loading {ckpt_p.name} natively on Apple M5 MLX ($0 Colab credits)...", flush=True)
        adapter = MlxCourierAdapter(ckpt_p)
        tag = ckpt_p.stem

    report: Dict[str, Any] = {
        "tag": tag,
        "n_layers": adapter.R,
        "d_model": adapter.D,
        "n_per_faculty": args.n_per_faculty,
        "stages": sorted(stages),
    }

    # Always run conservation + exact Jacobian VJP check first!
    checks = run_conservation_and_vjp_checks(adapter, discover[0])
    report["invariants"] = checks
    print(
        f"[INVARIANTS] det={checks['det_err']:.2e} | k=D conservation={checks['conservation_kD_max_logit_err']:.2e} | "
        f"VJP({checks['vjp_target_layer']}->{checks['vjp_probe_layer']})={checks['vjp_directional_deriv']:+.5f} "
        f"vs FD={checks['fd_directional_deriv']:+.5f} (rel_err={checks['vjp_vs_fd_rel_err']:.4f})",
        flush=True,
    )

    if "qualify" in stages:
        print("\n=== STAGE 0: BASELINE QUALIFICATION ON HELDOUT (4 FACULTIES) ===", flush=True)
        q_res = eval_items(adapter, heldout, iv=None, run_greedy=True)
        report["stage0_qualify"] = q_res
        for f, stats in q_res["per_faculty"].items():
            print(
                f"  {f:14s}: greedy_acc={stats['greedy_acc']:.3f} | logit_acc={stats['logit_acc']:.3f} | "
                f"margin={stats['mean_margin']:+.3f} nats | max_rep4={stats['max_rep4']:.3f}",
                flush=True,
            )

    traces = None
    s_info = None
    s_info_in = None
    if "steer" in stages or "blob" in stages:
        print("\n=== COLLECTING DISCOVER TRACES (ZERO HELDOUT OVERLAP) ===", flush=True)
        t_c = time.perf_counter()
        traces = collect_discover_traces(adapter, discover)
        s_info = extract_steering_vectors(traces, ALL_FACULTIES, field="m_out")
        s_info_in = extract_steering_vectors(traces, ALL_FACULTIES, field="m_in")
        report["discovery"] = {
            "elapsed_s": round(time.perf_counter() - t_c, 2),
            "peak_layers": s_info["peak_layers"],
            "peak_split_half_stability": {
                f: s_info["stability"][f][s_info["peak_layers"][f]] for f in ALL_FACULTIES
            },
            "gram_mid_layer": s_info["gram_mid_layer"],
        }
        print(
            f"  Collected {len(discover)*2 + 8} discover/neutral traces in {report['discovery']['elapsed_s']}s | "
            f"peak_layers={s_info['peak_layers']} | split_half_cos={report['discovery']['peak_split_half_stability']}",
            flush=True,
        )

    if "steer" in stages:
        assert traces is not None and s_info is not None
        print("\n=== STAGE 1: SINGLE-VECTOR CAUSAL STEERING EXTRAPOLATION (HELDOUT) ===", flush=True)
        st_res = run_stage1_steering(adapter, heldout, traces, s_info)
        report["stage1_steering"] = st_res
        for f, sw in st_res.items():
            print(
                f"  {f:14s} (band={sw['band']}): "
                f"target[-2 -> +2] margin={sw['target']['-2.0']['margin']:+.2f} -> {sw['target']['+2.0']['margin']:+.2f} "
                f"(spread={sw['causal_margin_spread']:+.2f}) | "
                f"rand_spread={sw['random_margin_spread']:+.2f} | "
                f"cross[-2 -> +2]={sw['cross_faculty']['-2.0']['margin']:+.2f} -> {sw['cross_faculty']['+2.0']['margin']:+.2f}",
                flush=True,
            )

    if "blob" in stages:
        assert traces is not None and s_info is not None and s_info_in is not None
        print("\n=== STAGE 2 & 3: ATTENTION ALIGNMENT, JACOBIAN PULLBACK, 3D BLOB & 4D UNLOCK ===", flush=True)
        bl_res = run_stage3_blob_factorial(adapter, discover, heldout, traces, s_info, s_info_in, run_greedy=True)
        report["stage3_blob"] = bl_res
        aa = bl_res["attention_alignment_3d_steer"]
        print(
            f"\n[ATTENTION-IN-SPACE AUDIT (k={aa['k']}/{aa['D']}, iso={aa['expected_isotropic_frac']*100:.3f}%)] "
            f"Attn_in_Q3={aa['mean_attn_in_Q']*100:.3f}% ({aa['attn_enrichment_over_rand']}x rand) | "
            f"MLP_in_Q3={aa['mean_mlp_in_Q']*100:.3f}% ({aa['mlp_enrichment_over_rand']}x rand)",
            flush=True,
        )

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out) if args.out else (OUT_DIR / f"report_{tag}_{'_'.join(sorted(stages))}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved full report -> {out_p} ({report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
