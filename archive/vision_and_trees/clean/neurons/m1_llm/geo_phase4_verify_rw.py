#!/usr/bin/env python3
"""Phase 4: Direct Head-to-Head Verdict — Zero-Rollout Pure-Weight Geometry + Pullback Fisher
Natural-Metric Read+Write (`NatWhitened_RW` & `ExactGN_RW`) vs. `sharp24` & 400-Step Diverse Training!

Plugs our saved zero-rollout geometric manifolds (`geo_phase2_states.pt` & `geo_phase3_states.pt` —
ZERO external text, ZERO autoregressive rollouts, ZERO temperatures, ZERO hand-picked constants!)
straight into our exact zero-constant Pullback Fisher Natural-Metric Read+Write law (`rw_fp4`) and
grades EVERY build across ALL FOUR SPACES on `c2p`, `c37p`, `c75p`:
  1. Exact 248,320-word 5-suite recovery (`prose / code / math / foreign_struct / weird_stress`)
  2. Direct weight-edit alignment (`dWg / dWu / dWd` raw cosine + per-neuron Spearman) vs 400-step Train
  3. Direct live intermediate signal alignment (`dg / du / daK / dhfin / dz_open`) + job faithfulness & takeovers
  4. Direct word-for-word output parity (`KL(p_train || p_calc)` & Top-1 match) + split-half creep!
"""
import argparse
import copy
import gc
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fast_lab_utils as flu  # noqa: E402
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402
import rw_fp_direct_weight_microscope as mic  # noqa: E402
import rw_fp4_exact_law_verify as fp4  # noqa: E402

SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def compute_split_grams(tail: flu.Qwen35Layer22Tail, h_pa_cpu: torch.Tensor, bs: int = 128):
    """Exact float64 even/odd split sibling Gram matrices (excluding pos 0 if T>1)."""
    dev = tail.l22_mlp.gate_proj.weight.device
    mdtype = tail.l22_mlp.gate_proj.weight.dtype
    M = tail.l22_mlp.gate_proj.out_features
    GA = torch.zeros((M, M), dtype=torch.float64, device=dev)
    GB = torch.zeros((M, M), dtype=torch.float64, device=dev)
    nA, nB = 0, 0
    N = h_pa_cpu.shape[0]
    for st in range(0, N, bs):
        hb = h_pa_cpu[st:st + bs].to(device=dev, dtype=mdtype)
        if hb.ndim == 3 and hb.shape[1] > 1:
            hb = hb[:, 1:, :]
        is_a = (torch.arange(st, st + hb.shape[0], device=dev) % 2 == 0)
        u = tail.l22_post_attn_ln(hb)
        a = (torch.nn.functional.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).float()
        if a.ndim == 3:
            aA = a[is_a].reshape(-1, M)
            aB = a[~is_a].reshape(-1, M)
        else:
            aA = a[is_a]
            aB = a[~is_a]
        if len(aA) > 0:
            GA.add_((aA.T @ aA).double()); nA += len(aA)
        if len(aB) > 0:
            GB.add_((aB.T @ aB).double()); nB += len(aB)
    GA = (0.5 * (GA + GA.T) / max(nA, 1)).float()
    GB = (0.5 * (GB + GB.T) / max(nB, 1)).float()
    return GA, GB, 0.5 * (GA + GB)


def run_verify(args):
    set_exact_det()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_native_bf16 = (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported())
    mdtype = torch.bfloat16 if has_native_bf16 else torch.float16
    base = args.data_dir
    ckpt_dir = os.path.join(base, "rw_fp_ckpts")
    cuts_run = [c.strip() for c in args.cuts.split(",") if c.strip()]
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    print(f"[Geo Phase 4 — Zero-Rollout Geometry + Pullback Fisher RW] cuts={cuts_run} sources={sources} dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    eval_hpa_sub = {sn: cached_test[sn][0][:32] for sn in SUITES}

    # Exact teacher KL cache + 0.0 identity check
    teacher_test, id_kls = {}, {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    # Load requested zero-rollout state packs
    p2_pack = torch.load(args.p2_states, map_location="cpu", weights_only=False) if os.path.exists(args.p2_states) else {}
    p3_pack = torch.load(args.p3_states, map_location="cpu", weights_only=False) if os.path.exists(args.p3_states) else {}
    state_map = {}
    if "h_pa_2C_T8" in p2_pack:
        state_map["P2_DictPush_T8"] = p2_pack["h_pa_2C_T8"]
    if "h_pa_2B_T8" in p2_pack:
        state_map["P2_ContFlow_T8"] = p2_pack["h_pa_2B_T8"]
    if "h_pa_3A" in p3_pack:
        state_map["P3_MaxMI_Cont"] = p3_pack["h_pa_3A"]
    if "h_pa_3B" in p3_pack:
        state_map["P3_MaxMI_Dict"] = p3_pack["h_pa_3B"]
    if "h_pa_3C" in p3_pack:
        state_map["P3_Picard_Soft"] = p3_pack["h_pa_3C"]
    if "h_pa_3D" in p3_pack:
        state_map["P3_SelfConsist_MI"] = p3_pack["h_pa_3D"]

    all_results = dict(device=str(dev), dtype=str(mdtype), identity_kls=id_kls, cuts={})

    for cn in cuts_run:
        D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
        m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
        z_kls = {}
        for sn in SUITES:
            _, z_kls[sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)

        m_tr_wo = fp1.load_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_Train_WO_Div262k.pt"), tail.l22_mlp, D)
        m_tr_rw = fp1.load_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_Train_RW_Div262k.pt"), tail.l22_mlp, D)

        def eval_rec(m: nn.Module) -> dict:
            assert flu.verify_deleted_zero(m, D) == 0.0
            row = {}
            for sn in SUITES:
                r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
                row[sn] = r["rec"]
            return flu.summarize_suite_scores(row)

        cut_res = dict(nD=len(D), nK=len(K), sources={})
        print(f"\n================ CUT {cn} (nD={len(D)}, nK={len(K)}) ================", flush=True)

        for src in sources:
            if src not in state_map:
                print(f"  [SKIP] {src} not found in saved states!", flush=True)
                continue
            h_pa = state_map[src].clone()  # (N, T, d) bf16
            N_s = h_pa.shape[0]
            idx_A = torch.arange(0, N_s, 2, dtype=torch.long)
            idx_B = torch.arange(1, N_s, 2, dtype=torch.long)

            GA, GB, GF = compute_split_grams(tail, h_pa, bs=128)
            m_w0, w0_info = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, GA, GB, GF, D, K)
            del GA, GB, GF

            wh = fp4.compute_zero_constant_whiteners(tail, h_pa, K, idx_A, idx_B, include_last_tok=True, bs=128)
            ot = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_pa, k_open=32, include_last_tok=True, bs_blk=128, tok_chunk=512)

            src_res = dict(n_seq=int(N_s), seq_len=int(h_pa.shape[1]), whitener=wh["stats"], methods={}, live_vs_train={})

            def _grade(tag: str, m_c: nn.Module, info: dict, m_ref: nn.Module):
                sc = eval_rec(m_c)
                jf = fp1.eval_job_faithfulness(tail, cached_test, m_c, K)
                wd = mic.compare_weights_detailed(tail.l22_mlp, m_c, m_ref, K)
                fs = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, tail.l22_mlp, m_c, m_ref, K, k_open=32)
                src_res["methods"][tag] = dict(scores=sc, job_faith=jf, info=info)
                src_res["live_vs_train"][tag] = dict(weights=wd, functional=fs)
                p = fs["pooled_all_suites"]
                ps = fs["per_suite"]
                t1 = float(np.mean([ps[s]["direct_top1_agree"] for s in ("prose", "code", "math", "foreign_struct")]))
                print(
                    f"  [{src:17s} | {tag:14s}] A4={sc['avg_all4']*100:5.2f}% A5={sc['avg_all5']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% | "
                    f"P={sc['prose']*100:5.2f}% C={sc['code']*100:5.2f}% M={sc['math']*100:5.2f}% F={sc['foreign_struct']*100:5.2f}% | "
                    f"faith={jf['worst_median']:.4f} to={jf['worst_takeovers']:3d} | "
                    f"dWd={wd['dWd']['matrix_cos']:.3f} dhfin={p['dhfin_shift']['cos']:.3f} dz={p['dz_open_shift']['cos']:.3f} top1={t1*100:.2f}%",
                    flush=True,
                )

            _grade("W0_Flat", m_w0, w0_info, m_tr_wo)
            m_wo, i_wo = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm_f32, m_w0, h_pa, ot, wh["Pu_F"], wh["Pk_F"], D, K, scope="write_only", max_iter=25, bs=128)
            _grade("NatWhit_WO25", m_wo, i_wo, m_tr_wo)
            del m_wo

            m_rw, i_rw = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm_f32, m_w0, h_pa, ot, wh["Pu_F"], wh["Pk_F"], D, K, scope="cut_layer", max_iter=25, bs=128)
            _grade("NatWhit_RW25", m_rw, i_rw, m_tr_rw)
            del m_rw

            m_gn, i_gn = fp4.solve_natural_gn_rw_fp32(tail_f, W_lm_f32, m_w0, h_pa, ot, wh["Pu_F"], wh["Pk_F"], D, K, n_outer=2, n_cg=10, bs=64)
            _grade("ExactGN_RW", m_gn, i_gn, m_tr_rw)
            del m_gn, m_w0, ot, wh, h_pa
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            cut_res["sources"][src] = src_res
            all_results["cuts"][cn] = cut_res
            flu.save_json_atomic(args.out_json, all_results)

    all_results["elapsed_sec"] = round(time.time() - t0, 2)
    flu.save_json_atomic(args.out_json, all_results)
    print(f"\n[Geo Phase 4 DONE in {all_results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--p2_states", default="/tmp/gpu_scratch/m1_llm/geo_phase2_states.pt")
    ap.add_argument("--p3_states", default="/tmp/gpu_scratch/m1_llm/geo_phase3_states.pt")
    ap.add_argument("--cuts", default="c2p,c37p,c75p")
    ap.add_argument("--sources", default="P2_DictPush_T8,P3_MaxMI_Cont,P3_MaxMI_Dict,P3_Picard_Soft,P3_SelfConsist_MI")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/geo_phase4_verify_rw.json")
    args = ap.parse_args()
    run_verify(args)


if __name__ == "__main__":
    main()
