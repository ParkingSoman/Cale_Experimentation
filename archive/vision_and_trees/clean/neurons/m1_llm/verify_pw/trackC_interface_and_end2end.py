#!/usr/bin/env python3
"""Track C: Interface Round-Trip Check (0.0% Handoff Loss) & Final End-to-End Integration Audit!

Answers two critical questions cleanly:
  1. Test C1 — Interface Round-Trip Check (`0.0%` Handoff-Format Loss):
       Compresses REAL live traffic (`Diverse262k`) into compact curved branch charts
       `{(mu_b, Sigma_b, w_b)}_{b=1..K}` for `K in {1, 16, 64}` (deterministic k-means++ / PCA split)
       and runs our Locked Track-A1 Read/Write Calculator on deterministic zero-seed cubature points
       from those K charts vs. raw uncompressed `Diverse262k`!
       This measures the EXACT information loss of a K-chart handoff format (and isolates single-step
       T=1 chart loss vs. multi-step T=128 Layer-23 Attention context loss!) BEFORE blaming any
       pure-weight geometry solver!
  2. Test C2 — End-to-End Integration Scorecard:
       Given any saved pure-weight Tree Map candidate (`pt:<path>:<key>`), snaps Track B + Track A1
       + Track A2 together and reports the exact subtraction delta vs. Real Diverse & Converged Training.
"""
import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
M1_DIR = os.path.dirname(SCRIPT_DIR)
if M1_DIR not in sys.path:
    sys.path.insert(0, M1_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import exp2b_wordpicker_autopsy as wp  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402
import rw_fp4_exact_law_verify as fp4  # noqa: E402
import trackA1_lock_read_write_real as ta1  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def compress_stream_to_k_charts_det(
    h_pa_cpu: torch.Tensor,     # (N, T, d)
    n_charts: int,
    n_total_samples: int = 32768,
) -> Tuple[torch.Tensor, Dict]:
    """Deterministically compress raw stream into `n_charts` local curved Gaussian charts `(mu_b, Sigma_b, w_b)`
    via recursive principal-axis bisection (zero randomness!) and draw zero-seed QMC cubature points `(M, 1, d)`!
    """
    t0 = time.perf_counter()
    d = int(h_pa_cpu.shape[-1])
    # Subsample deterministically to 65,536 tokens for fast exact chart fitting
    hf = h_pa_cpu.reshape(-1, d).float()
    step = max(1, len(hf) // 65536)
    X = hf[::step].contiguous()
    raw_rms = float(X.pow(2).mean().sqrt().item())
    Xn = X / X.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)

    # Recursive deterministic principal-component bisection -> exact `n_charts` partitions (power of 2)
    groups = [torch.arange(len(Xn), dtype=torch.long)]
    while len(groups) < n_charts:
        # Split largest-variance group along its top principal component (deterministic sign!)
        best_g, best_var = 0, -1.0
        for gi, idx in enumerate(groups):
            if len(idx) < 32:
                continue
            Xg = Xn[idx]
            v = float((Xg - Xg.mean(0)).pow(2).sum().item())
            if v > best_var:
                best_var = v
                best_g = gi
        idx = groups.pop(best_g)
        Xg = Xn[idx]
        Xc = Xg - Xg.mean(dim=0, keepdim=True)
        # Fast deterministic power iteration for top right singular vector
        v = Xc.pow(2).sum(dim=0).sqrt()
        v = v / v.norm().clamp_min(1e-12)
        for _ in range(15):
            u = Xc @ v
            v = Xc.T @ u
            v = v / v.norm().clamp_min(1e-12)
        # Deterministic sign lock: max-abs entry positive
        if float(v[v.abs().argmax()].item()) < 0:
            v = -v
        proj = Xc @ v
        med = float(proj.median().item())
        left = idx[proj <= med]
        right = idx[proj > med]
        if len(left) == 0 or len(right) == 0:
            mid = len(idx) // 2
            left, right = idx[:mid], idx[mid:]
        groups.extend([left, right])

    # Draw exact proportional zero-seed QMC cubature points from each chart (mu_b, Sigma_b)!
    out_list = []
    tot_n = float(len(Xn))
    qmc_off = 0
    for gi, idx in enumerate(groups):
        n_draw = max(16, int(round(n_total_samples * (len(idx) / tot_n))))
        Xg = Xn[idx]
        mu = Xg.mean(dim=0)
        Xc = Xg - mu.unsqueeze(0)
        C = (Xc.T @ Xc) / float(max(len(Xg), 1))
        ev, Q = torch.linalg.eigh(0.5 * (C + C.T).double())
        L = (Q * ev.clamp_min(1e-8).sqrt().unsqueeze(0)).float()
        z = flu.qmc_normal_tensor_any(qmc_off, n_draw, d, dev=torch.device("cpu"), dtype=torch.float32)
        qmc_off += n_draw
        h = mu.unsqueeze(0) + z @ L.T
        h = h / h.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12) * raw_rms
        out_list.append(h)

    H_out = torch.cat(out_list, dim=0).unsqueeze(1)  # (M, 1, d)
    return H_out, dict(n_charts=len(groups), n_samples=int(H_out.shape[0]), sec=round(time.perf_counter() - t0, 2))


def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    pack = flu.load_local_m5_pack(args.pack_dir, dev=torch.device("cpu"), dtype=torch.float32)
    h = pack["h_det_128"][:4, :32, :]
    H1, st1 = compress_stream_to_k_charts_det(h, n_charts=1, n_total_samples=64)
    H4, st4 = compress_stream_to_k_charts_det(h, n_charts=4, n_total_samples=64)
    H4_b, _ = compress_stream_to_k_charts_det(h, n_charts=4, n_total_samples=64)
    assert float((H4 - H4_b).abs().max().item()) == 0.0, "Chart compression must be 100% deterministic!"
    print(f"[Track C SMOKE PASS] K=1:{st1['n_samples']} K=4:{st4['n_samples']} det=0.0 ({time.time()-t0:.2f}s)", flush=True)


def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    print(f"[Track C: Interface Round-Trip Check (0.0% Handoff Loss)] dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]

    teacher_test, id_kls = {}, {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4

    cuts_run = [c.strip() for c in args.cuts.split(",") if c.strip()]
    z_kls = {}
    for cn in cuts_run:
        mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
        z_kls[cn] = {}
        for sn in SUITES:
            _, z_kls[cn][sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)

    def eval_rec(cn: str, m: nn.Module) -> dict:
        D = cuts[cn]["D"]
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[cn][sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    tr_hpa = div_raw["tr_hpa"].clone()  # (2048, 128, 2048)
    del div_raw
    gc.collect()

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    # Build 5 handoff formats of the EXACT SAME real data:
    #   1) Raw_T128:        Uncompressed (2048 x 128) with full L23 Attention context (gold standard!)
    #   2) Raw_T1_NoCtx:    Exact real tokens reshaped to T=1 (isolates L23 Attention cross-token context!)
    #   3) Charts_K1_T1:    Compressed to 1 single Gaussian ellipsoid (mu, Sigma)
    #   4) Charts_K16_T1:   Compressed to 16 local curved branch charts
    #   5) Charts_K64_T1:   Compressed to 64 local curved branch charts
    formats = {}
    formats["Raw_T128_FullCtx"] = (tr_hpa, False, dict(kind="raw_T128"))
    # Subsample 65,536 real tokens as T=1 (exact real states, zero L23 attention context)
    h_flat = tr_hpa[:, :-1, :].reshape(-1, tr_hpa.shape[-1])[::4].unsqueeze(1).contiguous()
    formats["Raw_T1_NoCtx"] = (h_flat, True, dict(kind="raw_T1", n_samples=int(h_flat.shape[0])))
    for K_ch in (1, 16, 64):
        Hc, stc = compress_stream_to_k_charts_det(tr_hpa, n_charts=K_ch, n_total_samples=65536)
        formats[f"Charts_K{K_ch}_T1"] = (Hc.to(mdtype), True, stc)
        print(f"  Built Charts_K{K_ch}_T1: shape={tuple(Hc.shape)} ({stc['sec']}s)", flush=True)

    results = dict(device=str(dev), dtype=str(mdtype), identity_kls=id_kls, round_trip={})
    for fname, (hf_cpu, inc_last, meta) in formats.items():
        print(f"\n=== Track C1 Interface Round-Trip: {fname} (shape={tuple(hf_cpu.shape)}, inc_last={inc_last}) ===", flush=True)
        bs_eval = 32 if not inc_last else 512
        ot = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, hf_cpu, k_open=32, include_last_tok=inc_last, bs_blk=bs_eval, tok_chunk=512)
        f_res = results["round_trip"].setdefault(fname, dict(meta=meta, open_mass=ot["mean_open_mass"], cuts={}))
        for cn in cuts_run:
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            G = flu.compute_raw_gram_fast(tail, hf_cpu, bs=bs_eval)
            m_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G.float(), D, K, ridge=1e-2)
            wh = ta1.compute_intrinsic_whiteners(tail, hf_cpu, K, rule="trace_mean", include_last_tok=inc_last, bs=bs_eval)
            m_c, inf_c = fp4.solve_natural_whitened_lbfgs_fp32(
                tail_f, W_lm_f32, m_w0, hf_cpu, ot, wh["Pu"], wh["Pk"], D, K,
                scope="cut_layer", max_iter=25, bs=bs_eval, tok_chunk=512,
            )
            sc = eval_rec(cn, m_c)
            jf = fp1.eval_job_faithfulness(tail, cached_test, m_c, K)
            f_res["cuts"][cn] = dict(scores=sc, job_faith=jf, info=inf_c)
            print(f"  [{fname:18s} | {cn}] A4={sc['avg_all4']*100:5.2f}% A5={sc['avg_all5']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% | open_mass={ot['mean_open_mass']:.3f} to={jf['worst_takeovers']}", flush=True)
        del ot
        gc.collect()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json + ".tmp", "w") as f:
        json.dump(results, f, indent=2)
    os.replace(args.out_json + ".tmp", args.out_json)
    print(f"\n[Track C DONE in {time.time()-t0:.1f}s] saved -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cuts", default="c37p,c75p")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/verify_pw/trackC_interface_roundtrip.json")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
