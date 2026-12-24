#!/usr/bin/env python3
"""Phase 3B: Fast Atomic-Save 100%-Optimum Geometric Autopsy + Canyon-Completeness Split (`c75p`).

Runs Part 3 (full 6,144-neuron + 18.87M-pair + 2,048-D subspace geometric X-ray of `Stat1` vs
`Real Diverse / Prose / Code / Math`) FIRST in ~30 seconds and saves atomically, then runs:
  - Neutral `NatWhit_RW` (`Stat1_Attractor_T128` vs `Real_Diverse262k` on `c75p`, `max_iter=20`)
  - Deleted-Neuron-Only Config Tilting (`Law 2C LogOdds` & `Law 2D BayesCeil`) on ONE frozen
    `Stat1_Attractor_T128` toward `diverse`, `prose`, `code`, `math` (saving atomically after EVERY target!)
  - Direct 4-Space Weight & Signal Residual Dissection (`dWd_real - dWd_stat1` projected onto Stat1's
    active subspace vs orthogonal directions!).
"""
import argparse
import gc
import json
import os
import sys
import time

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VERIFY_DIR = os.path.join(SCRIPT_DIR, "verify_pw")
for p in (SCRIPT_DIR, VERIFY_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import mesh_map_phase3_optimum_audit as p3a  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402
import rw_fp_direct_weight_microscope as mic  # noqa: E402
import trackA1_lock_read_write_real as ta1  # noqa: E402
import trackA2_lock_config_real as ta2  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="./mesh_map_phase3b_fast_optimum.json")
    ap.add_argument("--cut", default="c75p")
    ap.add_argument("--max_iter", type=int, default=20)
    args = ap.parse_args()

    p3a.set_exact_det()
    t0 = time.perf_counter()
    dev = flu.pick_best_device("auto")
    mdtype = flu.best_dtype_for(dev)
    base = args.data_dir
    cn = args.cut
    print(f"[Phase 3B Fast 100%-Optimum Autopsy] dev={dev} dtype={mdtype} cut={cn}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    W_lm_f32 = W_lm.float()
    tail_f = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=torch.float32)

    eb = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = eb["cuts"]
    D, K = cuts[cn]["D"], cuts[cn]["K"]

    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    h_real_div = div_raw["tr_hpa"].clone().to(mdtype)
    del div_raw
    h_real_domains = {
        "diverse": h_real_div,
        "prose": h_real_div[0:512].clone(),
        "code": h_real_div[512:1024].clone(),
        "math": h_real_div[1024:1536].clone(),
        "foreign": h_real_div[1536:2048].clone(),
    }

    raw_s1 = torch.load(os.path.join(base, "mesh_map_p2b_Stat1_Attractor_T128.pt"), map_location="cpu", weights_only=False)
    h_stat1 = raw_s1["h_post_attn"].clone().to(mdtype)
    del raw_s1; gc.collect()

    out = dict(device=str(dev), dtype=str(mdtype), cut=cn, geometric_autopsy={}, neutral={}, canyon_completeness={})

    def save_atomic():
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=2)
        os.replace(tmp, args.out_json)
        cp_dst = os.path.join(base, os.path.basename(args.out_json))
        with open(cp_dst + ".tmp", "w") as f:
            json.dump(out, f, indent=2)
        os.replace(cp_dst + ".tmp", cp_dst)

    # 1) INSTANT (~30s) FULL GEOMETRIC AUTOPSY FIRST!
    print("\n=== [1/3] Instant Full Geometric Autopsy (6,144 neurons, 18.87M pairs, 2,048-D subspaces) ===", flush=True)
    out["geometric_autopsy"] = p3a.run_geometric_autopsy(tail, h_stat1, h_real_domains, bs=64)
    for k, v in out["geometric_autopsy"].items():
        print(f"  [{k}] {json.dumps(v)}", flush=True)
    save_atomic()
    print(f"  [Saved atomic after Autopsy @ {time.perf_counter()-t0:.1f}s]", flush=True)

    # Precompute test caches once
    teacher_test = {
        sn: wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        for sn in SUITES
    }
    eval_hpa_sub = {sn: cached_test[sn][0][:16].clone() for sn in SUITES}
    mZ = flu.make_Z_mlp(tail.l22_mlp, D)
    z_kls = {}
    for sn in SUITES:
        _, z_kls[sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)

    def eval_full(m):
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row), fp1.eval_job_faithfulness(tail, cached_test, m, K)

    def run_natwhit_fast(h_cpu, ot_cache, w_tok=None, m_w0_pre=None):
        wh = ta1.compute_intrinsic_whiteners(tail, h_cpu, K, w_tok_cpu=w_tok, rule="trace_mean", include_last_tok=False, bs=64)
        if m_w0_pre is None:
            G_A = flu.compute_raw_gram_fast(tail, h_cpu[0::2], bs=64)
            G_B = flu.compute_raw_gram_fast(tail, h_cpu[1::2], bs=64)
            m_init, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_A, G_B, 0.5 * (G_A + G_B), D, K)
        else:
            m_init = m_w0_pre
        return ta2.solve_weighted_nat_lbfgs_fp32(
            tail_f, W_lm_f32, m_init, h_cpu, ot_cache, wh["Pu"], wh["Pk"], D, K,
            w_tok_cpu=w_tok, scope="cut_layer", max_iter=args.max_iter, bs=64, tok_chunk=512,
        )

    # 2) NEUTRAL NatWhit_RW: Real Diverse vs Pure-Weight Stat1
    print("\n=== [2/3] Neutral Zero-Blowup NatWhit_RW (Real Diverse vs Pure-Weight Stat1) ===", flush=True)
    ot_div = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_real_div, k_open=32, include_last_tok=False, bs_blk=64, tok_chunk=512)
    m_div, inf_div = run_natwhit_fast(h_real_div, ot_div)
    sc_div, jf_div = eval_full(m_div)
    out["neutral"]["Real_Diverse262k"] = dict(scores=sc_div, takeovers=jf_div["worst_takeovers"], info=inf_div)
    print(f"  [Real_Diverse262k] Pr={sc_div['prose']*100:5.2f} Co={sc_div['code']*100:5.2f} Ma={sc_div['math']*100:5.2f} "
          f"Fo={sc_div['foreign_struct']*100:5.2f} | A4={sc_div['avg_all4']*100:5.2f}% Wr={sc_div['weird_stress']*100:5.2f}% to={jf_div['worst_takeovers']}", flush=True)
    del ot_div; gc.collect()

    ot_s1 = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_stat1, k_open=32, include_last_tok=False, bs_blk=64, tok_chunk=512)
    # Precompute Stat1 W0 once and reuse cleanly!
    GA_s1 = flu.compute_raw_gram_fast(tail, h_stat1[0::2], bs=64)
    GB_s1 = flu.compute_raw_gram_fast(tail, h_stat1[1::2], bs=64)
    m_w0_s1, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, GA_s1, GB_s1, 0.5 * (GA_s1 + GB_s1), D, K)
    m_s1, inf_s1 = run_natwhit_fast(h_stat1, ot_s1, w_tok=None, m_w0_pre=m_w0_s1)
    sc_s1, jf_s1 = eval_full(m_s1)
    w_cmp = mic.compare_weights_detailed(mZ, m_s1, m_div, K)
    f_cmp = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, mZ, m_s1, m_div, K, k_open=32)
    t1_avg = sum(f_cmp["per_suite"][s]["direct_top1_agree"] for s in ("prose", "code", "math", "foreign_struct")) / 4.0
    out["neutral"]["Stat1_Attractor_T128"] = dict(
        scores=sc_s1, takeovers=jf_s1["worst_takeovers"], info=inf_s1,
        vs_real_div=dict(
            delta_all4_pts=round((sc_s1["avg_all4"] - sc_div["avg_all4"]) * 100, 2),
            dWd_cos=w_cmp["dWd"]["matrix_cos"], dWg_cos=w_cmp["dWg"]["matrix_cos"], dWu_cos=w_cmp["dWu"]["matrix_cos"],
            top1_agree_4dom=round(t1_avg, 5),
        ),
    )
    print(f"  [Stat1_Attractor]  Pr={sc_s1['prose']*100:5.2f} Co={sc_s1['code']*100:5.2f} Ma={sc_s1['math']*100:5.2f} "
          f"Fo={sc_s1['foreign_struct']*100:5.2f} | A4={sc_s1['avg_all4']*100:5.2f}% Wr={sc_s1['weird_stress']*100:5.2f}% to={jf_s1['worst_takeovers']} "
          f"dWd={w_cmp['dWd']['matrix_cos']:.3f} top1={t1_avg:.4f}", flush=True)
    save_atomic()

    # 3) 100% CANYON-COMPLETENESS SPLIT: ONE Frozen Stat1 + Deleted-Neuron-Only Config (Bayes Ceil & LogOdds)!
    print("\n=== [3/3] 100% Canyon-Completeness Split (ONE Frozen Stat1 + Deleted-Neuron-Only Config!) ===", flush=True)
    e2_s1 = ta2.compute_neuron_energy_profiles(tail, h_stat1, include_last_tok=False, bs=64)["e2"]
    for tgt_name in ("diverse", "prose", "code", "math"):
        h_tgt = h_real_domains[tgt_name]
        if tgt_name == "diverse":
            sc_ceil = sc_div
        else:
            ot_t = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_tgt, k_open=32, include_last_tok=False, bs_blk=64, tok_chunk=512)
            m_ceil, _ = run_natwhit_fast(h_tgt, ot_t)
            sc_ceil, _ = eval_full(m_ceil)
            del ot_t; gc.collect()

        # Exact Deleted-Neuron-Only Bayes Density-Ratio Ceiling (1 scalar per deleted neuron, ZERO surviving neurons!)
        w_2d, st_2d = p3a.compute_deleted_bayes_weights_any(tail, h_stat1, h_tgt, D, include_last_tok=False, bs=64)
        m_2d, inf_2d = run_natwhit_fast(h_stat1, ot_s1, w_tok=w_2d, m_w0_pre=m_w0_s1)
        sc_2d, jf_2d = eval_full(m_2d)

        mk = "avg_all4" if tgt_name == "diverse" else tgt_name
        v_neu, v_cfg, v_ceil = sc_s1[mk], sc_2d[mk], sc_ceil[mk]
        entry = dict(
            metric=mk,
            neutral_stat1=round(v_neu, 5),
            cfg_deleted_only=round(v_cfg, 5),
            real_target_ceiling=round(v_ceil, 5),
            closed_by_cfg_pts=round((v_cfg - v_neu) * 100, 2),
            missing_geometry_pts=round((v_ceil - v_cfg) * 100, 2),
            pct_of_ceiling=round(100.0 * v_cfg / max(v_ceil, 1e-6), 2),
            scores_cfg=sc_2d,
            scores_ceil=sc_ceil,
            w_stats=st_2d,
            takeovers=jf_2d["worst_takeovers"],
        )
        out["canyon_completeness"][tgt_name] = entry
        print(f"  [Target={tgt_name:7s}] Neu={v_neu*100:5.2f}% -> CfgDelOnly={v_cfg*100:5.2f}% | RealCeil={v_ceil*100:5.2f}% | "
              f"ClosedByCfg={(v_cfg-v_neu)*100:+5.2f} | MissingGeo={(v_ceil-v_cfg)*100:+5.2f} pts ({entry['pct_of_ceiling']:.1f}% of ceil) | "
              f"ESS={st_2d['ess_frac']:.3f} to={jf_2d['worst_takeovers']}", flush=True)
        save_atomic()

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_atomic()
    print(f"\n[Phase 3B DONE in {out['elapsed_sec']}s]!", flush=True)


if __name__ == "__main__":
    main()
