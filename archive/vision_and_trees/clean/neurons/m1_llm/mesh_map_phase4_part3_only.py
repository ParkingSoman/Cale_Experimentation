#!/usr/bin/env python3
"""Phase 4 Part-3 Fast Parallel Runner on Already-Saved `atlas32_sel_<cut>_<target>.pt` Tensors!

Reads the precomputed `atlas32_sel_<cut>_<target>.pt` pure-weight tensors (selected strictly by
deleted neurons D ONLY from the 2.10M-token 32-Canyon Atlas!) and runs clean locked-bf16 `Track A1`
`NatWhit_RW` (`max_iter=20`) head-to-head against exact Real Target Ceilings across all 4 spaces!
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
import mesh_map_phase1_xray as p1x  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402
import rw_fp_direct_weight_microscope as mic  # noqa: E402
import trackA1_lock_read_write_real as ta1  # noqa: E402
import trackA2_lock_config_real as ta2  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--cut", default="c75p")
    ap.add_argument("--targets", default="diverse,prose,code,math")
    ap.add_argument("--max_iter", type=int, default=20)
    ap.add_argument("--out_json", default="./mesh_map_p4_part3.json")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    t0 = time.perf_counter()
    dev = flu.pick_best_device("auto")
    mdtype = p1x.safe_best_dtype(dev)
    base = args.data_dir
    cn = args.cut
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    print(f"[Phase 4 Part-3 Parallel Runner] cut={cn} targets={targets} dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    W_lm_f32 = W_lm.float()
    tail_f = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=torch.float32)

    eb = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = eb["cuts"]
    D, K = cuts[cn]["D"], cuts[cn]["K"]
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

    def solve_natwhit(h_cpu):
        ot = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_cpu, k_open=32, include_last_tok=False, bs_blk=64, tok_chunk=512)
        wh = ta1.compute_intrinsic_whiteners(tail, h_cpu, K, rule="trace_mean", include_last_tok=False, bs=64)
        GA = flu.compute_raw_gram_fast(tail, h_cpu[0::2], bs=64)
        GB = flu.compute_raw_gram_fast(tail, h_cpu[1::2], bs=64)
        m_w0, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, GA, GB, 0.5 * (GA + GB), D, K)
        m_out, inf = ta2.solve_weighted_nat_lbfgs_fp32(
            tail_f, W_lm_f32, m_w0, h_cpu, ot, wh["Pu"], wh["Pk"], D, K,
            w_tok_cpu=None, scope="cut_layer", max_iter=args.max_iter, bs=64, tok_chunk=512,
        )
        del ot
        return m_out, inf

    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    h_real_div = div_raw["tr_hpa"].clone().to(mdtype)
    del div_raw
    h_real_domains = {
        "diverse": h_real_div,
        "prose": h_real_div[0:512].clone(),
        "code": h_real_div[512:1024].clone(),
        "math": h_real_div[1024:1536].clone(),
    }

    out = dict(cut=cn, device=str(dev), dtype=str(mdtype), results={})

    def save_atomic():
        for dst in (args.out_json, os.path.join(base, os.path.basename(args.out_json))):
            with open(dst + ".tmp", "w") as f:
                json.dump(out, f, indent=2)
            os.replace(dst + ".tmp", dst)

    for tgt in targets:
        sel_p = os.path.join(base, f"atlas32_sel_{cn}_{tgt}.pt")
        h_sel = torch.load(sel_p, map_location="cpu", weights_only=False)
        m_cfg, inf_cfg = solve_natwhit(h_sel)
        sc_cfg, jf_cfg = eval_full(m_cfg)
        del h_sel; gc.collect()

        m_ceil, _ = solve_natwhit(h_real_domains[tgt])
        sc_ceil, jf_ceil = eval_full(m_ceil)

        w_cmp = mic.compare_weights_detailed(mZ, m_cfg, m_ceil, K)
        f_cmp = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, mZ, m_cfg, m_ceil, K, k_open=32)
        mk = "avg_all4" if tgt == "diverse" else tgt
        t1 = (sum(f_cmp["per_suite"][s]["direct_top1_agree"] for s in ("prose", "code", "math", "foreign_struct")) / 4.0
              if tgt == "diverse" else f_cmp["per_suite"][tgt]["direct_top1_agree"])

        v_cfg, v_ceil = sc_cfg[mk], sc_ceil[mk]
        pct = round(100.0 * v_cfg / max(v_ceil, 1e-6), 2)
        out["results"][tgt] = dict(
            metric=mk,
            atlas_del_only_cfg=round(v_cfg, 5),
            real_target_ceiling=round(v_ceil, 5),
            remaining_gap_pts=round((v_ceil - v_cfg) * 100, 2),
            pct_of_real_ceiling=pct,
            dWd_cos_vs_ceil=w_cmp["dWd"]["matrix_cos"],
            dWg_cos_vs_ceil=w_cmp["dWg"]["matrix_cos"],
            dWu_cos_vs_ceil=w_cmp["dWu"]["matrix_cos"],
            top1_agree_vs_ceil=round(t1, 5),
            takeovers_cfg=jf_cfg["worst_takeovers"],
            takeovers_ceil=jf_ceil["worst_takeovers"],
            scores_cfg=sc_cfg,
            scores_ceil=sc_ceil,
        )
        print(f"  [{cn} | {tgt:7s}] Atlas+DelCfg={v_cfg*100:5.2f}% | RealCeil={v_ceil*100:5.2f}% | "
              f"Gap={(v_ceil-v_cfg)*100:+5.2f} pts ({pct:5.1f}% of ceil!) | "
              f"dWd={w_cmp['dWd']['matrix_cos']:.3f} top1={t1:.4f} to={jf_cfg['worst_takeovers']} | "
              f"A4={sc_cfg['avg_all4']*100:5.2f}% Wr={sc_cfg['weird_stress']*100:5.2f}%", flush=True)
        save_atomic()

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_atomic()
    print(f"\n[DONE in {out['elapsed_sec']}s]!", flush=True)


if __name__ == "__main__":
    main()
