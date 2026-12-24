#!/usr/bin/env python3
"""Main Runner for the Standalone Two-Lane 3D Reasoning Micro-Model (`CANON.md`).

Usage:
  # 100% sandboxed smoke verification (<2s):
  python3 run_two_lane.py --smoke

  # Gate 1: Polarity-Balanced Causal Steering on full pure-BF16 Qwen4-35B-A3B ($0 Colab):
  python3 run_two_lane.py --stage steer

  # Gate 2 + Gate 3: Build Standalone Two-Lane 3D Model, Eval Levels 1/3 + Controls,
  #                  Operator-vs-Noun Q_0 Audit, Backward Microscope & 3D -> 4D Unlock!
  python3 run_two_lane.py --stage all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from extract_two_lane_3d import (  # noqa: E402
    OUT_DIR,
    _pair_margin,
    build_control_bases_from_discover,
    build_jacobian_frames_35b,
    build_standalone_two_lane_model_from_35b,
    extract_polarity_balanced_directions,
    run_gate1_causal_steering_35b,
    run_operator_vs_noun_audit,
    stream_capture_all_traces,
)
from microscope import (  # noqa: E402
    augment_basis_3d_to_4d,
    compare_trajectories,
    diagnose_off_axis_escape,
    orthonormalize_cols,
    unit_vec,
)
from tasks_balanced import (  # noqa: E402
    ALL_FACULTIES,
    NEUTRAL_ANCHOR_PROMPTS,
    PRIMARY_FACULTIES,
    TRIVIA_PROBES,
    BalancedTaskItem,
    build_balanced_benchmark,
)
from two_lane_model import Lane1LayerRouting, TwoLaneMicroModel  # noqa: E402


def eval_baseline_35b(
    eng: Any,
    heldout: Sequence[BalancedTaskItem],
    held_logits: np.ndarray,
    triv_logits: np.ndarray,
) -> Dict[str, Any]:
    yes_id = eng.token_id_for_word("Yes")
    no_id = eng.token_id_for_word("No")
    id_map = {"Yes": yes_id, "No": no_id}

    per_fac = {}
    for f in ALL_FACULTIES:
        idxs = [i for i, it in enumerate(heldout) if it.faculty == f]
        g_ok, g_m, qp_ok, qn_ok = [], [], [], []
        for i in idxs:
            it = heldout[i]
            m_val = _pair_margin(held_logits[i], id_map[it.gold], id_map[it.foil])
            g_m.append(m_val)
            g_ok.append(m_val > 0.0)
            (qp_ok if it.question_polarity == 1 else qn_ok).append(m_val > 0.0)
        per_fac[f] = {
            "n": len(idxs),
            "acc": round(float(np.mean(g_ok)), 4),
            "acc_qpos": round(float(np.mean(qp_ok)), 4),
            "acc_qneg": round(float(np.mean(qn_ok)), 4),
            "mean_margin": round(float(np.mean(g_m)), 4),
        }

    t_rows = []
    for j, (tid, _, gw, fw) in enumerate(TRIVIA_PROBES):
        gid, fid = eng.token_id_for_word(gw), eng.token_id_for_word(fw)
        tm = _pair_margin(triv_logits[j], gid, fid)
        top1 = int(np.argmax(triv_logits[j])) == gid
        t_rows.append({"id": tid, "gold": gw, "margin": round(tm, 3), "pair_ok": tm > 0.0, "top1_ok": top1})

    return {
        "primary3_acc": round(float(np.mean([per_fac[f]["acc"] for f in PRIMARY_FACULTIES])), 4),
        "epistemic_acc": per_fac["epistemic"]["acc"],
        "trivia_top1_acc": round(float(np.mean([r["top1_ok"] for r in t_rows])), 4),
        "per_faculty": per_fac,
        "trivia_rows": t_rows,
    }


def eval_standalone_two_lane(
    model: TwoLaneMicroModel,
    heldout: Sequence[BalancedTaskItem],
    held_seqs: Sequence[Sequence[int]],
    embed_fn: Any,                    # seq -> [T, D] raw embeddings
    Q_h: Dict[int, np.ndarray],       # L -> [D, k]
    mu_h_pre: np.ndarray,             # [R, D]
    routing_by_idx: Dict[int, List[Lane1LayerRouting]],
    full_h_by_idx: Dict[int, List[np.ndarray]],  # for trajectory check & funnel-neck handoff!
    concept_axes_in_final: Dict[str, np.ndarray],  # faculty -> [k] unit direction in Q_h[L_last]
    use_neurons: bool = True,
    max_M: Optional[int] = None,
    use_courier: bool = True,
    start_layer: int = 0,
) -> Dict[str, Any]:
    """Evaluates a 100% standalone `TwoLaneMicroModel` on heldout prompts!

    Reports BOTH:
      - Direct k-D Concept Accuracy & Margin (projection onto each faculty's own axis in R^k,
        0 learned classifier — tests pure semantic concept representation!)
      - Trajectory Cosine vs full Qwen4-35B's projected state at L39!
      - Per-item correctness flags (consumed by the Backward Microscope!).
    """
    per_item_ok: List[bool] = []
    per_fac_rows: Dict[str, List[Dict[str, Any]]] = {f: [] for f in ALL_FACULTIES}

    for i, it in enumerate(heldout):
        if start_layer == 0:
            emb = embed_fn(held_seqs[i])  # [T, D]
            Z_init = (emb - mu_h_pre[0][None, :]) @ Q_h[0]  # [T, k]
        else:
            # Funnel-neck one-shot handoff at `start_layer` (`T x k` scratchpad, zero Qwen after!)
            H_neck = full_h_by_idx[i][start_layer].astype(np.float64)
            Z_init = (H_neck - mu_h_pre[start_layer][None, :]) @ Q_h[start_layer]

        rt = routing_by_idx.get(i)
        tr = model.forward(
            Z_init,
            routing=rt,
            use_neurons=use_neurons,
            max_M=max_M,
            use_courier=use_courier,
            start_layer=start_layer,
        )
        # Concept score along faculty's own k-D axis (zero learned classifier!)
        ax_k = concept_axes_in_final[it.faculty]  # [k]
        c_score = float(np.dot(tr.z_final, ax_k))
        # Centering-invariant signed margin: compare concept_sign=+1 vs -1 within each faculty below,
        # AND check raw signed accuracy!
        signed_val = c_score * it.concept_sign

        # Final layer trajectory cosine vs Qwen4-35B's true projected coordinate!
        z_qwen_end = (full_h_by_idx[i][-1][-1].astype(np.float64) - mu_h_pre[-1]) @ Q_h[model.L - 1]
        cos_end = float(
            np.dot(tr.z_final, z_qwen_end)
            / (max(1e-9, float(np.linalg.norm(tr.z_final))) * max(1e-9, float(np.linalg.norm(z_qwen_end))))
        )
        per_fac_rows[it.faculty].append({
            "id": it.item_id,
            "c_sign": it.concept_sign,
            "q_pol": it.question_polarity,
            "c_score": c_score,
            "signed_val": signed_val,
            "cos_qwen_end": round(cos_end, 4),
            "z_final_norm": round(float(np.linalg.norm(tr.z_final)), 4),
        })

    # Compute exact per-faculty AUROC, zero-threshold accuracy, and median-centered accuracy!
    per_fac_summary: Dict[str, Any] = {}
    ok_by_id: Dict[str, bool] = {}
    for f in ALL_FACULTIES:
        rows = per_fac_rows[f]
        pos_sc = [r["c_score"] for r in rows if r["c_sign"] == 1]
        neg_sc = [r["c_score"] for r in rows if r["c_sign"] == -1]
        # Exact pairwise AUROC (threshold-free separation of concept=+1 vs concept=-1!)
        pairs_tot = len(pos_sc) * len(neg_sc)
        wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos_sc for n in neg_sc)
        auroc = wins / max(1, pairs_tot)
        # Raw sign accuracy (zero threshold, centered purely at neutral mu!)
        raw_acc = float(np.mean([r["signed_val"] > 0.0 for r in rows]))
        # Mean separation `mean(pos) - mean(neg)` in coordinate units
        sep = float(np.mean(pos_sc) - np.mean(neg_sc))
        # Normalized Cohen-d style effect size (invariant to overall coordinate scaling!)
        pooled_std = float(np.sqrt(0.5 * (np.var(pos_sc) + np.var(neg_sc)) + 1e-12))
        d_eff = sep / pooled_std
        for r in rows:
            ok_by_id[r["id"]] = bool(r["signed_val"] > 0.0)
        per_fac_summary[f] = {
            "n": len(rows),
            "auroc": round(auroc, 4),
            "raw_sign_acc": round(raw_acc, 4),
            "sep": round(sep, 4),
            "effect_d": round(d_eff, 3),
            "mean_cos_qwen": round(float(np.mean([r["cos_qwen_end"] for r in rows])), 4),
            "mean_z_norm": round(float(np.mean([r["z_final_norm"] for r in rows])), 3),
        }

    per_item_ok = [ok_by_id[it.item_id] for it in heldout]
    return {
        "primary3_auroc": round(float(np.mean([per_fac_summary[f]["auroc"] for f in PRIMARY_FACULTIES])), 4),
        "primary3_raw_acc": round(float(np.mean([per_fac_summary[f]["raw_sign_acc"] for f in PRIMARY_FACULTIES])), 4),
        "primary3_effect_d": round(float(np.mean([per_fac_summary[f]["effect_d"] for f in PRIMARY_FACULTIES])), 3),
        "epistemic_auroc": per_fac_summary["epistemic"]["auroc"],
        "epistemic_raw_acc": per_fac_summary["epistemic"]["raw_sign_acc"],
        "epistemic_effect_d": per_fac_summary["epistemic"]["effect_d"],
        "per_faculty": per_fac_summary,
        "per_item_ok": per_item_ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Two-Lane 3D Reasoning Micro-Model Runner")
    ap.add_argument("--smoke", action="store_true", help="Run <2s sandboxed unit tests")
    ap.add_argument("--stage", type=str, default="all", help="steer | build | eval | microscope | all")
    ap.add_argument("--n_per_faculty", type=int, default=12, help="Discover items per faculty (multiple of 4, default 12 = 3 templates)")
    ap.add_argument("--n_heldout_per_faculty", type=int, default=8, help="Heldout items per faculty (multiple of 4, default 8)")
    ap.add_argument("--M_neurons", type=int, default=64, help="Max harvested 3D neurons per layer")
    ap.add_argument("--use_cache", action="store_true", help="Reuse cached Pass-1 traces if available")
    args = ap.parse_args()

    if args.smoke:
        suite = unittest.defaultTestLoader.discover(str(THIS_DIR), pattern="test_two_lane_3d.py")
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)

    import pickle

    t_start = time.perf_counter()
    stages = {s.strip().lower() for s in args.stage.split(",") if s.strip()}
    if "all" in stages:
        stages = {"steer", "build", "eval", "microscope"}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from stream_qwen4_35b import Qwen435BStreamer

    bench = build_balanced_benchmark(n_per_faculty=args.n_per_faculty, n_heldout_per_faculty=args.n_heldout_per_faculty)
    discover, heldout = bench["discover"], bench["heldout"]
    eng = Qwen435BStreamer()

    disc_seqs = [eng.encode_prompt(it.prompt) for it in discover]
    dir_seqs = [eng.encode_prompt(it.direct_control) for it in discover]
    neut_seqs = [eng.encode_prompt(p) for p in NEUTRAL_ANCHOR_PROMPTS]
    held_seqs = [eng.encode_prompt(it.prompt) for it in heldout]
    triv_seqs = [eng.encode_prompt(p) for _, p, _, _ in TRIVIA_PROBES]

    # Step 0: Exact Determinism check (det_err == 0.0) & Pass-1 Full 35B Capture
    print("\n=== STEP 0: EXACT DETERMINISM CHECK & FULL PURE-BF16 35B CAPTURE ===", flush=True)
    n_d, n_dir, n_n, n_h, n_t = len(disc_seqs), len(dir_seqs), len(neut_seqs), len(held_seqs), len(triv_seqs)
    all_seqs = disc_seqs + dir_seqs + neut_seqs + held_seqs + triv_seqs
    need_full = bool({"build", "eval", "microscope"} & stages)
    held_off = n_d + n_dir + n_n
    held_idx_range = list(range(held_off, held_off + n_h)) if need_full else []

    # Check det_err == 0.0 on first heldout prompt using 2 identical MLP-free passes (<0.5s)
    c_det1 = stream_capture_all_traces(eng, [held_seqs[0]], mlp_free_lane1=True, tag="Det1")
    c_det2 = stream_capture_all_traces(eng, [held_seqs[0]], mlp_free_lane1=True, tag="Det2")
    det_err = float(np.max(np.abs(c_det1["logits"] - c_det2["logits"])))
    print(f"  [Determinism Check] det_err = {det_err:.2e}", flush=True)
    assert det_err == 0.0, f"Non-deterministic Metal execution: det_err={det_err}"

    cache_p = OUT_DIR / f"pass1_cache_d{args.n_per_faculty}_h{args.n_heldout_per_faculty}.pkl"
    if args.use_cache and cache_p.exists():
        print(f"  [Pass-1 Cache] Loading {cache_p.name}...", flush=True)
        with cache_p.open("rb") as f:
            cached = pickle.load(f)
        disc_rec, direct_rec, neut_rec, held_rec, triv_rec = (
            cached["disc_rec"], cached["direct_rec"], cached["neut_rec"], cached["held_rec"], cached["triv_rec"]
        )
        oracle_routing = cached["oracle_routing"]
        held_full_h = cached["held_full_h"]
        held_full_aout = cached["held_full_aout"]
    else:
        cap = stream_capture_all_traces(
            eng,
            all_seqs,
            capture_routing_indices=held_idx_range,
            capture_full_tokens_indices=held_idx_range,
            mlp_free_lane1=False,
            tag="Full35B_Pass1",
        )

        def _slice_rec(c: Dict[str, Any], s0: int, s1: int) -> Dict[str, np.ndarray]:
            keys = ("h_pre", "h_pa", "h_post", "a_in", "a_out", "m_in", "m_out", "sh_out", "moe_out", "h_final_mixed", "logits", "top8_ids", "top8_w")
            return {k: c[k][s0:s1] for k in keys}

        disc_rec = _slice_rec(cap, 0, n_d)
        direct_rec = _slice_rec(cap, n_d, n_d + n_dir)
        neut_rec = _slice_rec(cap, n_d + n_dir, held_off)
        held_rec = _slice_rec(cap, held_off, held_off + n_h)
        triv_rec = _slice_rec(cap, held_off + n_h, held_off + n_h + n_t)

        oracle_routing = {i: cap["routing"][held_off + i] for i in range(n_h)} if need_full else {}
        held_full_h = {i: cap["full_h"][held_off + i] for i in range(n_h)} if need_full else {}
        held_full_aout = {i: cap["full_aout"][held_off + i] for i in range(n_h)} if need_full else {}
        if need_full:
            with cache_p.open("wb") as f:
                pickle.dump(
                    {
                        "disc_rec": disc_rec,
                        "direct_rec": direct_rec,
                        "neut_rec": neut_rec,
                        "held_rec": held_rec,
                        "triv_rec": triv_rec,
                        "oracle_routing": oracle_routing,
                        "held_full_h": held_full_h,
                        "held_full_aout": held_full_aout,
                    },
                    f,
                )
            print(f"  [Pass-1 Cache] Saved -> {cache_p.name}", flush=True)

    base_eval = eval_baseline_35b(eng, heldout, held_rec["logits"], triv_rec["logits"])
    print(
        f"  [Full Pure-BF16 35B Baseline] Primary3={base_eval['primary3_acc']:.3f} | "
        f"Epi={base_eval['epistemic_acc']:.3f} | TriviaTop1={base_eval['trivia_top1_acc']:.3f}",
        flush=True,
    )
    for f, st in base_eval["per_faculty"].items():
        print(f"    {f:14s}: acc={st['acc']:.3f} (qpos={st['acc_qpos']:.2f}, qneg={st['acc_qneg']:.2f}, margin={st['mean_margin']:+.2f})", flush=True)

    # Extract Yes/No-orthogonal polarity-balanced steering vectors!
    s_h = extract_polarity_balanced_directions(discover, disc_rec, field="h_post", direct_rec=direct_rec)
    s_ain = extract_polarity_balanced_directions(discover, disc_rec, field="a_in", direct_rec=direct_rec)
    s_aout = extract_polarity_balanced_directions(discover, disc_rec, field="a_out", direct_rec=direct_rec)
    s_min = extract_polarity_balanced_directions(discover, disc_rec, field="m_in", direct_rec=direct_rec)
    s_mout = extract_polarity_balanced_directions(discover, disc_rec, field="m_out", direct_rec=direct_rec)

    sh_peaks = {f: s_h["stability"][f][s_h["peak_layers"][f]] for f in ALL_FACULTIES}
    pi_peaks = {f: s_h["pol_inv_cos"][f][s_h["peak_layers"][f]] for f in ALL_FACULTIES}
    print(f"  [Polarity-Invariant Discovery] peak_layers={s_h['peak_layers']} | pol_inv_cos={pi_peaks} | split_half_cos={sh_peaks}", flush=True)
    print("  [40L Polarity-Invariance X-Ray cos(d_qpos, d_qneg) (>0 = abstract concept, <0 = Yes/No surface)]:", flush=True)
    for f in ALL_FACULTIES:
        vals = " ".join(f"L{L:02d}:{s_h['pol_inv_cos'][f][L]:+.2f}" for L in range(0, 40, 4))
        print(f"    {f:14s}: {vals}", flush=True)

    report: Dict[str, Any] = {
        "canon": "CANON.md (Locked 2026-12-16)",
        "source_model": "Qwen4-35B-A3B_PureBF16_PLE_OFF",
        "det_err": det_err,
        "n_per_faculty": args.n_per_faculty,
        "baseline_35b": base_eval,
        "discovery": {
            "peak_layers_h": s_h["peak_layers"],
            "peak_pol_inv_cos_h": pi_peaks,
            "peak_split_half_cos_h": sh_peaks,
            "pol_inv_cos_40L": s_h["pol_inv_cos"],
            "gram_at_peak": s_h["gram_at_peak"],
        },
    }

    if "steer" in stages:
        print("\n=== GATE 1: POLARITY-BALANCED CAUSAL STEERING VERIFICATION (HELDOUT 35B) ===", flush=True)
        g1 = run_gate1_causal_steering_35b(eng, heldout, disc_rec, neut_rec, s_h)
        report["gate1_steering"] = g1
        for f, st in g1.items():
            print(
                f"  {f:14s} (L={st['peak_layer']:02d}, pi={st['pol_inv_cos_at_peak']:+.3f}, sh={st['split_half_cos']:+.3f}): "
                f"spread_all={st['concept_spread_all']:+.2f} "
                f"(qpos={st['concept_spread_qpos']:+.2f}, qneg={st['concept_spread_qneg']:+.2f}) | "
                f"rand={st['random_spread']:+.2f} | cross={st['cross_faculty_spread']:+.2f} | "
                f"PASS={st['gate1_pass']}",
                flush=True,
            )

    if "build" in stages or "eval" in stages or "microscope" in stages:
        # Step 2A: Build Strict MLP-Free Lane-1 Addressing Maps (ZERO MLPs ever touch Q, K! ~3s!)
        print("\n=== STEP 2A: STRICT ZERO-SMUGGLING MLP-FREE LANE-1 ADDRESSING CAPTURE ===", flush=True)
        cap_l1 = stream_capture_all_traces(
            eng,
            held_seqs,
            capture_routing_indices=list(range(n_h)),
            capture_full_tokens_indices=None,
            mlp_free_lane1=True,
            tag="StrictLane1_MLPFree",
        )
        strict_l1_routing = cap_l1["routing"]

        # Step 2B: Build Exact Jacobian Coordinate System + Direct Steering Frame (Primary 3D ONLY!)
        # Note: At L=0, pre-attention `a_in` at t=-1 is identical across prompts (chat template token),
        # so use Jacobian pullback `Q_jac_h[0]` for any layer where direct difference norm is ~0!
        print("\n=== STEP 2B: JACOBIAN COORDINATE FRAMES & OPERATOR-VS-NOUN Q_0 AUDIT ===", flush=True)
        Q_jac_h, jac_meta = build_jacobian_frames_35b(eng, discover, s_h, PRIMARY_FACULTIES, n_prompts_per_faculty=2)
        report["jacobian_3d_meta"] = jac_meta

        def _dir_or_jac(s_obj: Dict[str, Any], facs: Sequence[str], fallback: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
            out_q: Dict[int, np.ndarray] = {}
            k_want = len(facs)
            for L in range(eng.R):
                cols = [s_obj["vecs"][f][L] for f in facs]
                if all(float(np.linalg.norm(c)) < 1e-6 for c in cols):
                    out_q[L] = fallback[L][:, :k_want].copy()
                else:
                    out_q[L] = orthonormalize_cols(cols, target_k=k_want)
            return out_q

        Q_dir_h = _dir_or_jac(s_h, PRIMARY_FACULTIES, Q_jac_h)
        Q_dir_ain = _dir_or_jac(s_ain, PRIMARY_FACULTIES, Q_jac_h)
        Q_dir_aout = _dir_or_jac(s_aout, PRIMARY_FACULTIES, Q_jac_h)
        Q_dir_min = _dir_or_jac(s_min, PRIMARY_FACULTIES, Q_jac_h)
        Q_dir_mout = _dir_or_jac(s_mout, PRIMARY_FACULTIES, Q_jac_h)

        # Operator-vs-Noun `Q_0` Funnel Audit!
        mu_h_pre = neut_rec["h_pre"].mean(axis=0).astype(np.float64)
        op_audit_dir = run_operator_vs_noun_audit(eng, Q_dir_h, mu_h_pre)
        op_audit_jac = run_operator_vs_noun_audit(eng, Q_jac_h, mu_h_pre)
        report["operator_vs_noun_audit"] = {"direct_frame": op_audit_dir, "jacobian_frame": op_audit_jac}
        print(
            f"  [Operator-vs-Noun Q_0 Audit] Direct Q0 ratio={op_audit_dir['Q0_raw_embed_centered']['operator_to_noun_ratio']}x "
            f"(op={op_audit_dir['Q0_raw_embed_centered']['mean_operator_norm']:.4f} vs noun={op_audit_dir['Q0_raw_embed_centered']['mean_noun_norm']:.4f}) | "
            f"Jac Q0 ratio={op_audit_jac['Q0_raw_embed_centered']['operator_to_noun_ratio']}x | "
            f"Q25 ratio={op_audit_dir['Q25_raw_embed_centered']['operator_to_noun_ratio']}x",
            flush=True,
        )

        # Helper to fetch raw token embeddings [T, D]
        def _embed_seq(seq: Sequence[int]) -> np.ndarray:
            mx = eng.mx
            e = eng.model.lookup_embed(mx.array([list(seq)], dtype=mx.int32))[0].astype(mx.float32)
            mx.eval(e)
            return np.array(e, dtype=np.float64)

        def _concept_axes(Q_last: np.ndarray) -> Dict[str, np.ndarray]:
            return {f: unit_vec(Q_last.T @ s_h["vecs"][f][eng.R - 1]) for f in ALL_FACULTIES}

        # Build Matched Random & PCA 3D controls (strictly from discover!)
        ctrl_h = build_control_bases_from_discover(disc_rec, neut_rec, "h_post", k=3, seed=2026)
        ctrl_ain = build_control_bases_from_discover(disc_rec, neut_rec, "a_in", k=3, seed=2027)
        ctrl_aout = build_control_bases_from_discover(disc_rec, neut_rec, "a_out", k=3, seed=2028)
        ctrl_min = build_control_bases_from_discover(disc_rec, neut_rec, "m_in", k=3, seed=2029)
        ctrl_mout = build_control_bases_from_discover(disc_rec, neut_rec, "m_out", k=3, seed=2030)

        # Step 2C: Build 100% Standalone Two-Lane `T x 3` Models (Zero Qwen35B Inside!)
        print("\n=== GATE 2: BUILDING & EVALUATING STANDALONE TWO-LANE T x 3 MICRO-MODELS ===", flush=True)
        model_dir_3d = build_standalone_two_lane_model_from_35b(
            eng, Q_dir_h, Q_dir_ain, Q_dir_aout, Q_dir_min, Q_dir_mout, disc_rec, neut_rec,
            M_neurons_per_layer=args.M_neurons, meta={"frame": "direct_3d"},
        )
        ckpt_3d = OUT_DIR / "standalone_two_lane_3d_direct.npz"
        model_dir_3d.save_npz(ckpt_3d)
        # Cold reload verification!
        model_dir_3d = TwoLaneMicroModel.load_npz(ckpt_3d)
        ledger_3d = model_dir_3d.param_ledger()
        print(
            f"  [Standalone 3D Checkpoint] Saved & cold-loaded {ckpt_3d.name} | "
            f"Core-only={ledger_3d['params_core_only']:,} params ({ledger_3d['core_only_kb_bf16']} KB) | "
            f"Total Lane-2={ledger_3d['params_total_lane2']:,} params ({ledger_3d['total_lane2_kb_bf16']} KB)",
            flush=True,
        )

        model_jac_3d = build_standalone_two_lane_model_from_35b(
            eng, Q_jac_h, Q_jac_h, Q_jac_h, Q_jac_h, Q_jac_h, disc_rec, neut_rec,
            M_neurons_per_layer=args.M_neurons, meta={"frame": "jacobian_3d"},
        )
        model_rand_3d = build_standalone_two_lane_model_from_35b(
            eng, ctrl_h["random"], ctrl_ain["random"], ctrl_aout["random"], ctrl_min["random"], ctrl_mout["random"],
            disc_rec, neut_rec, M_neurons_per_layer=args.M_neurons, meta={"frame": "random_3d"},
        )
        model_pca_3d = build_standalone_two_lane_model_from_35b(
            eng, ctrl_h["pca"], ctrl_ain["pca"], ctrl_aout["pca"], ctrl_min["pca"], ctrl_mout["pca"],
            disc_rec, neut_rec, M_neurons_per_layer=args.M_neurons, meta={"frame": "pca_3d"},
        )

        # Also prepare Tier-1A Direct-3D Courier Delivery routing (ONLY 3 numbers/layer from Qwen's a_out!)
        mu_aout = neut_rec["a_out"].mean(axis=0).astype(np.float64)
        direct_c3_routing_dir: Dict[int, List[Lane1LayerRouting]] = {}
        direct_c3_routing_jac: Dict[int, List[Lane1LayerRouting]] = {}
        for i in range(n_h):
            direct_c3_routing_dir[i] = [
                Lane1LayerRouting("direct_3d", direct_c_k=(held_full_aout[i][L].astype(np.float64) - mu_aout[L][None, :]) @ Q_dir_aout[L])
                for L in range(eng.R)
            ]
            direct_c3_routing_jac[i] = [
                Lane1LayerRouting("direct_3d", direct_c_k=(held_full_aout[i][L].astype(np.float64) - mu_aout[L][None, :]) @ Q_jac_h[L])
                for L in range(eng.R)
            ]

        ax_dir = _concept_axes(Q_dir_h[eng.R - 1])
        ax_jac = _concept_axes(Q_jac_h[eng.R - 1])
        ax_rand = _concept_axes(ctrl_h["random"][eng.R - 1])
        ax_pca = _concept_axes(ctrl_h["pca"][eng.R - 1])

        # Comprehensive Standalone Evaluation Matrix (strictly honest — all controls side-by-side!)
        eval_grid = [
            # Level 1: Strict Zero-Smuggling MLP-Free Lane 1!
            ("L1_StrictMLPFree_3D_Direct_M64", model_dir_3d, Q_dir_h, strict_l1_routing, ax_dir, True, args.M_neurons, True, 0),
            ("L1_StrictMLPFree_3D_Direct_M0_CourierOnly", model_dir_3d, Q_dir_h, strict_l1_routing, ax_dir, False, 0, True, 0),
            ("L1_StrictMLPFree_3D_Jacobian_M64", model_jac_3d, Q_jac_h, strict_l1_routing, ax_jac, True, args.M_neurons, True, 0),
            ("L1_StrictMLPFree_3D_RandomCtrl", model_rand_3d, ctrl_h["random"], strict_l1_routing, ax_rand, True, args.M_neurons, True, 0),
            ("L1_StrictMLPFree_3D_PCACtrl", model_pca_3d, ctrl_h["pca"], strict_l1_routing, ax_pca, True, args.M_neurons, True, 0),
            # Level 3: Oracle Attention Routing (Values & Neurons STILL 100% Strictly inside T x 3 Lane 2!)
            ("L3_OracleRoute_3D_Direct_M64", model_dir_3d, Q_dir_h, oracle_routing, ax_dir, True, args.M_neurons, True, 0),
            ("L3_OracleRoute_3D_Direct_M16", model_dir_3d, Q_dir_h, oracle_routing, ax_dir, True, 16, True, 0),
            ("L3_OracleRoute_3D_Direct_M0_CourierOnly", model_dir_3d, Q_dir_h, oracle_routing, ax_dir, False, 0, True, 0),
            ("L3_OracleRoute_3D_Jacobian_M64", model_jac_3d, Q_jac_h, oracle_routing, ax_jac, True, args.M_neurons, True, 0),
            ("L3_OracleRoute_3D_RandomCtrl", model_rand_3d, ctrl_h["random"], oracle_routing, ax_rand, True, args.M_neurons, True, 0),
            # Tier 1A: Pure 3D Brain receiving ONLY 3-number courier stream c_l (vs M=0 CourierOnly!)
            ("T1A_3DCourierStream_Direct_M64", model_dir_3d, Q_dir_h, direct_c3_routing_dir, ax_dir, True, args.M_neurons, True, 0),
            ("T1A_3DCourierStream_Direct_M0_CourierOnly", model_dir_3d, Q_dir_h, direct_c3_routing_dir, ax_dir, False, 0, True, 0),
            ("T1A_3DCourierStream_Jacobian_M64", model_jac_3d, Q_jac_h, direct_c3_routing_jac, ax_jac, True, args.M_neurons, True, 0),
            # Tier 1B: One-Shot Funnel-Neck Handoff (Zero Qwen after L_neck!)
            ("T1B_FunnelNeck_L12_StrictL1_M64", model_dir_3d, Q_dir_h, strict_l1_routing, ax_dir, True, args.M_neurons, True, 12),
            ("T1B_FunnelNeck_L12_NoCourier_M64", model_dir_3d, Q_dir_h, None, ax_dir, True, args.M_neurons, False, 12),
            ("T1B_FunnelNeck_L12_NoCourier_M0", model_dir_3d, Q_dir_h, None, ax_dir, False, 0, False, 12),
            ("T1B_FunnelNeck_L20_NoCourier_M64", model_dir_3d, Q_dir_h, None, ax_dir, True, args.M_neurons, False, 20),
            ("T1B_FunnelNeck_L20_NoCourier_M0", model_dir_3d, Q_dir_h, None, ax_dir, False, 0, False, 20),
        ]

        gate2_res: Dict[str, Any] = {}
        print(
            f"\n  {'Arm':44s} | {'P3_AUC':>6s} {'P3_Acc':>6s} {'P3_d':>6s} | {'Ded':>5s} {'Con':>5s} {'Ind':>5s} | {'EpiAUC':>6s} {'Epi_d':>6s}",
            flush=True,
        )
        print("  " + "-" * 108, flush=True)
        for name, mod, Qm, rt_map, ax_m, u_n, m_cap, u_c, s_l in eval_grid:
            res = eval_standalone_two_lane(
                mod, heldout, held_seqs, _embed_seq, Qm, mu_h_pre,
                rt_map or {}, held_full_h, ax_m,
                use_neurons=u_n, max_M=m_cap, use_courier=u_c, start_layer=s_l,
            )
            gate2_res[name] = {k: v for k, v in res.items() if k != "per_item_ok"}
            gate2_res[name]["_ok_flags"] = res["per_item_ok"]
            pf = res["per_faculty"]
            print(
                f"  {name:44s} | {res['primary3_auroc']:6.3f} {res['primary3_raw_acc']:6.3f} {res['primary3_effect_d']:+6.2f} | "
                f"{pf['deduction']['auroc']:5.2f} {pf['contradiction']['auroc']:5.2f} {pf['induction']['auroc']:5.2f} | "
                f"{res['epistemic_auroc']:6.3f} {res['epistemic_effect_d']:+6.2f}",
                flush=True,
            )

        report["ledger_3d"] = ledger_3d
        report["gate2_standalone_3d"] = {k: {kk: vv for kk, vv in v.items() if kk != "_ok_flags"} for k, v in gate2_res.items()}

    if "microscope" in stages:
        print("\n=== GATE 3: BACKWARD MICROSCOPE & 3D -> 4D EPISTEMIC UNLOCK ===", flush=True)
        # Analyze exact off-axis escape `actual_update - 3D_update` on held-out Epistemic prompts!
        mu_h_post = neut_rec["h_post"].mean(axis=0).astype(np.float64)
        epi_idxs = [i for i, it in enumerate(heldout) if it.faculty == "epistemic"]
        epi_updates = held_rec["h_post"][epi_idxs].astype(np.float64) - mu_h_post[None, :, :]  # [N_epi, R, D]
        epi_labels = [heldout[i].concept_sign for i in epi_idxs]
        # Use best 3D arm's correctness flags on epistemic
        ok_3d_all = gate2_res["L1_StrictMLPFree_3D_Direct_M64"]["_ok_flags"]
        epi_ok_3d = [ok_3d_all[i] for i in epi_idxs]

        # Blind discovery (ZERO epistemic labels used inside SVD1!) + post-hoc reference alignment check!
        ref_axes = {
            "epistemic_discover": {L: s_h["vecs"]["epistemic"][L] for L in range(eng.R)},
            "question_polarity_discover": {L: s_h["qpol_vecs"][L] for L in range(eng.R)},
        }
        # NOTE: To prevent any heldout leak when building 4D, we ALSO run the Microscope on
        # discover epistemic residuals to build the 4D augmented basis strictly from discover,
        # while reporting the blind heldout escape alignment!
        diag_held = diagnose_off_axis_escape(
            qwen_updates=epi_updates,
            Q_3d=Q_dir_h,
            item_labels=epi_labels,
            item_correct_3d=epi_ok_3d,
            candidate_reference_axes=ref_axes,
        )
        pk_esc = diag_held["peak_escape_layer"]
        best_epi_layer = max(diag_held["per_layer"], key=lambda r: r["ref_abs_cos_svd"].get("epistemic_discover", 0.0))
        best_qpol_layer = max(diag_held["per_layer"], key=lambda r: r["ref_abs_cos_svd"].get("question_polarity_discover", 0.0))
        print(
            f"  [Backward Microscope on Heldout Epistemic] peak_escape_L={pk_esc:02d} "
            f"(sv1_share={diag_held['per_layer'][pk_esc]['escape_sv1_explained']:.3f}, "
            f"escape_frac={diag_held['per_layer'][pk_esc]['mean_escape_frac_failed']:.3f}) | "
            f"Best blind match to Epistemic: L{best_epi_layer['layer']:02d} |cos|={best_epi_layer['ref_abs_cos_svd']['epistemic_discover']:.4f} | "
            f"Best match to Q-Polarity: L{best_qpol_layer['layer']:02d} |cos|={best_qpol_layer['ref_abs_cos_svd']['question_polarity_discover']:.4f}",
            flush=True,
        )

        # Build 4D standalone model strictly from discover (blind SVD1 of discover off-axis escape
        # AND explicit 4D `+epistemic` unlock) to test 3D -> 4D cleanly on heldout!
        disc_epi_idxs = [i for i, it in enumerate(discover) if it.faculty == "epistemic"]
        diag_disc = diagnose_off_axis_escape(
            qwen_updates=disc_rec["h_post"][disc_epi_idxs].astype(np.float64) - mu_h_post[None, :, :],
            Q_3d=Q_dir_h,
            item_labels=[discover[i].concept_sign for i in disc_epi_idxs],
            item_correct_3d=[False] * len(disc_epi_idxs),
            candidate_reference_axes=ref_axes,
        )
        Q_4d_blind_h = augment_basis_3d_to_4d(Q_dir_h, diag_disc["discovered_u4_svd"])
        Q_4d_epi_h = {L: orthonormalize_cols([s_h["vecs"][f][L] for f in ALL_FACULTIES]) for L in range(eng.R)}
        Q_4d_epi_ain = {L: orthonormalize_cols([s_ain["vecs"][f][L] for f in ALL_FACULTIES]) for L in range(eng.R)}
        Q_4d_epi_aout = {L: orthonormalize_cols([s_aout["vecs"][f][L] for f in ALL_FACULTIES]) for L in range(eng.R)}
        Q_4d_epi_min = {L: orthonormalize_cols([s_min["vecs"][f][L] for f in ALL_FACULTIES]) for L in range(eng.R)}
        Q_4d_epi_mout = {L: orthonormalize_cols([s_mout["vecs"][f][L] for f in ALL_FACULTIES]) for L in range(eng.R)}

        mod_4d_blind = build_standalone_two_lane_model_from_35b(
            eng, Q_4d_blind_h, Q_4d_blind_h, Q_4d_blind_h, Q_4d_blind_h, Q_4d_blind_h,
            disc_rec, neut_rec, M_neurons_per_layer=args.M_neurons, meta={"frame": "4d_microscope_blind"},
        )
        mod_4d_epi = build_standalone_two_lane_model_from_35b(
            eng, Q_4d_epi_h, Q_4d_epi_ain, Q_4d_epi_aout, Q_4d_epi_min, Q_4d_epi_mout,
            disc_rec, neut_rec, M_neurons_per_layer=args.M_neurons, meta={"frame": "4d_plus_epistemic"},
        )
        ckpt_4d = OUT_DIR / "standalone_two_lane_4d_unlock.npz"
        mod_4d_epi.save_npz(ckpt_4d)

        # Direct 4D courier streams for T1A comparison
        direct_c4_epi = {
            i: [Lane1LayerRouting("direct_3d", direct_c_k=(held_full_aout[i][L].astype(np.float64) - mu_aout[L][None, :]) @ Q_4d_epi_aout[L]) for L in range(eng.R)]
            for i in range(n_h)
        }
        direct_c4_blind = {
            i: [Lane1LayerRouting("direct_3d", direct_c_k=(held_full_aout[i][L].astype(np.float64) - mu_aout[L][None, :]) @ Q_4d_blind_h[L]) for L in range(eng.R)]
            for i in range(n_h)
        }

        ax_4d_blind = _concept_axes(Q_4d_blind_h[eng.R - 1])
        ax_4d_epi = _concept_axes(Q_4d_epi_h[eng.R - 1])

        unlock_grid = [
            ("4D_Unlock_BlindMicroscope_StrictL1_M64", mod_4d_blind, Q_4d_blind_h, strict_l1_routing, ax_4d_blind, True, args.M_neurons, True, 0),
            ("4D_Unlock_BlindMicroscope_Oracle_M64", mod_4d_blind, Q_4d_blind_h, oracle_routing, ax_4d_blind, True, args.M_neurons, True, 0),
            ("4D_Unlock_BlindMicroscope_T1A_M64", mod_4d_blind, Q_4d_blind_h, direct_c4_blind, ax_4d_blind, True, args.M_neurons, True, 0),
            ("4D_Unlock_PlusEpi_StrictL1_M64", mod_4d_epi, Q_4d_epi_h, strict_l1_routing, ax_4d_epi, True, args.M_neurons, True, 0),
            ("4D_Unlock_PlusEpi_Oracle_M64", mod_4d_epi, Q_4d_epi_h, oracle_routing, ax_4d_epi, True, args.M_neurons, True, 0),
            ("4D_Unlock_PlusEpi_T1A_M64", mod_4d_epi, Q_4d_epi_h, direct_c4_epi, ax_4d_epi, True, args.M_neurons, True, 0),
            ("4D_Unlock_PlusEpi_T1A_M0_CourierOnly", mod_4d_epi, Q_4d_epi_h, direct_c4_epi, ax_4d_epi, False, 0, True, 0),
            ("4D_Unlock_PlusEpi_NeckL20_NoCourier_M64", mod_4d_epi, Q_4d_epi_h, None, ax_4d_epi, True, args.M_neurons, False, 20),
            ("4D_Unlock_PlusEpi_NeckL20_NoCourier_M0", mod_4d_epi, Q_4d_epi_h, None, ax_4d_epi, False, 0, False, 20),
        ]
        gate3_unlock: Dict[str, Any] = {}
        print(
            f"\n  {'4D Unlock Arm':44s} | {'P3_AUC':>6s} {'P3_Acc':>6s} {'P3_d':>6s} | {'EpiAUC':>6s} {'EpiAcc':>6s} {'Epi_d':>6s}",
            flush=True,
        )
        print("  " + "-" * 94, flush=True)
        for name, mod, Qm, rt_map, ax_m, u_n, m_cap, u_c, s_l in unlock_grid:
            res = eval_standalone_two_lane(
                mod, heldout, held_seqs, _embed_seq, Qm, mu_h_pre,
                rt_map or {}, held_full_h, ax_m,
                use_neurons=u_n, max_M=m_cap, use_courier=u_c, start_layer=s_l,
            )
            gate3_unlock[name] = {k: v for k, v in res.items() if k != "per_item_ok"}
            print(
                f"  {name:44s} | {res['primary3_auroc']:6.3f} {res['primary3_raw_acc']:6.3f} {res['primary3_effect_d']:+6.2f} | "
                f"{res['epistemic_auroc']:6.3f} {res['epistemic_raw_acc']:6.3f} {res['epistemic_effect_d']:+6.2f}",
                flush=True,
            )

        report["gate3_microscope"] = {
            "peak_escape_layer": pk_esc,
            "best_epistemic_match": best_epi_layer,
            "best_qpol_match": best_qpol_layer,
            "per_layer_summary": diag_held["per_layer"],
            "unlock_4d": gate3_unlock,
            "ledger_4d": mod_4d_epi.param_ledger(),
        }

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 1)
    out_p = OUT_DIR / f"report_two_lane_3d_{'_'.join(sorted(stages))}.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved full report -> {out_p} ({report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
