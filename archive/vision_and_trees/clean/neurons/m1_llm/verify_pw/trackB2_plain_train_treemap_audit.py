#!/usr/bin/env python3
"""Track B2: Neutral Plain-Training Tree Map Audit (ZERO Custom Read/Write Assumptions!).

Grades ANY Pure-Weight Tree Map candidate (or diagnostic control) completely independently of our
custom Read/Write Calculator by feeding the candidate map into PLAIN STANDARD UNCONSTRAINED TRAINING
(standard single-rung Muon on exact 248,320-word KL) and comparing head-to-head against exact same
plain standard training on REAL Diverse262k traffic!

Supports both built-in diagnostic controls AND any saved `.pt` candidate states from the parallel
pure-weight session (`geo_phase2_states.pt`, `geo_phase3_*`, `treemap_l22_sharp24_hpa.pt`, etc.):
  - `ctrl_real_diverse`:      Positive control (exact real 4-domain traffic -> 0.00 subtraction delta!)
  - `ctrl_flat_white_noise`:  Negative control 1 (isotropic white noise on highway)
  - `ctrl_single_ellipsoid`:  Negative control 2 (exact single Gaussian ellipsoid -> exposes 0.93 cosine trap!)
  - `ctrl_sharp24`:           Negative control 3 (0.99984 Half-A/Half-B rollout map -> exposes 24-word world!)
  - `pt:<path>:<key>`:        Any `.pt` tensor `(N, T, d)` or `(N, d)` from pure-weight geometry engines!

Grades EVERY candidate across `c37p` & `c75p` in ALL FOUR SPACES:
  (1) Exact locked-bf16 248,320-word 5-suite recovery
  (2) Word-for-word Top-1 agreement & direct KL vs PlainTrain(RealDiverse)
  (3) Direct weight-edit alignment & per-neuron mover rank vs PlainTrain(RealDiverse)
  (4) Live incoming-door signal alignment & kept-neuron takeovers!
"""
import argparse
import gc
import json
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

import exp2b_wordpicker_autopsy as wp  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402
import rw_fp_direct_weight_microscope as mic  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def load_candidate_states(
    spec: str,
    base: str,
    tr_real_hpa: torch.Tensor,
    mdtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """Load `(h_train, h_held, include_last_tok)` for a named control or `pt:<path>:<key>` candidate."""
    d = tr_real_hpa.shape[-1]
    if spec == "ctrl_real_diverse":
        return tr_real_hpa[:1920].clone(), tr_real_hpa[1920:].clone(), False

    if spec == "ctrl_flat_white_noise":
        # Pure deterministic zero-seed isotropic unit-RMS states (T=1, 65,536 states -> 512 x 128 blocks? Use N=2048, T=32? T=1 is exact!)
        z = flu.qmc_normal_tensor_any(11, 32768, d, dev=torch.device("cpu"), dtype=torch.float32)
        z = z / z.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        # Match real raw RMS scale so RMSNorm inputs are clean
        raw_rms = float(tr_real_hpa[:64].float().pow(2).mean().sqrt().item())
        h = (z * raw_rms).unsqueeze(1).to(mdtype)  # (32768, 1, d)
        return h[:30720], h[30720:32768], True

    if spec == "ctrl_single_ellipsoid":
        # Exact global (mu, Sigma) Gaussian ellipsoid of Real Diverse (the 0.930 cosine trap!)
        hf = tr_real_hpa[:512].reshape(-1, d).float()
        raw_rms = float(hf.pow(2).mean().sqrt().item())
        hn = hf / hf.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        mu = hn.mean(dim=0)
        hc = hn - mu.unsqueeze(0)
        C = (hc.T @ hc) / float(len(hc))
        ev, Q = torch.linalg.eigh(0.5 * (C + C.T).double())
        L = (Q * ev.clamp_min(1e-8).sqrt().unsqueeze(0)).float()
        z = flu.qmc_normal_tensor_any(13, 32768, d, dev=torch.device("cpu"), dtype=torch.float32)
        h = mu.unsqueeze(0) + z @ L.T
        h = (h / h.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12) * raw_rms).unsqueeze(1).to(mdtype)
        return h[:30720], h[30720:32768], True

    if spec == "ctrl_sharp24":
        p = os.path.join(base, "treemap_l22_sharp24_hpa.pt")
        if not os.path.exists(p):
            p = os.path.join(base, "draconian_treemap_l22_hpa.pt")
        raw = torch.load(p, map_location="cpu", weights_only=False)
        h = raw["h_post_attn"] if "h_post_attn" in raw else raw["h_pa"]
        # Subsample cleanly to ~8,192 sequences (196k tokens) for fast apples-to-apples plain training
        n_use = min(len(h), 8192)
        h_tr = h[:n_use - 256].clone().to(mdtype)
        h_hd = h[n_use - 256:n_use].clone().to(mdtype)
        del raw
        return h_tr, h_hd, False

    if spec.startswith("pt:"):
        parts = spec.split(":")
        path = parts[1]
        key = parts[2] if len(parts) > 2 else "h_post_attn"
        raw = torch.load(path, map_location="cpu", weights_only=False)
        h = raw[key] if isinstance(raw, dict) else raw
        if h.ndim == 2:
            h = h.unsqueeze(1)
        inc_last = (h.shape[1] == 1)
        n_hd = max(32, min(256, len(h) // 16))
        return h[:-n_hd].clone().to(mdtype), h[-n_hd:].clone().to(mdtype), inc_last

    raise ValueError(f"Unknown candidate spec: {spec}")


def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_real = pack["h_det_128"][:8, :16, :].to(dtype)
    h_tr, h_hd, inc = load_candidate_states("ctrl_flat_white_noise", ".", h_real, dtype)
    assert h_tr.ndim == 3 and inc is True
    D, K = pack["cuts"]["c37p"]["D"], pack["cuts"]["c37p"]["K"]
    d = tail.norm.weight.shape[0]
    torch.manual_seed(0)
    W_lm_dummy = (torch.randn((128, d), device=dev, dtype=dtype) * 0.05)
    tc_tr = wp.precompute_teacher_kl_for_hpa(tail, W_lm_dummy, h_tr[:16], include_last_tok=True, bs_blk=8, tok_chunk=64)
    tc_hd = wp.precompute_teacher_kl_for_hpa(tail, W_lm_dummy, h_hd[:8], include_last_tok=True, bs_blk=8, tok_chunk=64)
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
    m_out, inf = fp1.run_converged_muon(
        tail, W_lm_dummy, m_Z, h_tr[:16], tc_tr, h_hd[:8], tc_hd, D, K,
        scope="cut_layer", n_steps=4, bs=4, include_last_tok=True, fixed_lr=0.03,
    )
    assert flu.verify_deleted_zero(m_out, D) == 0.0
    print(f"[Track B2 SMOKE PASS] T=1 plain-training path ok (hd_kl={inf['held_kl']:.4f}, {time.time()-t0:.2f}s)", flush=True)


def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    ckpt_dir = os.path.join(base, "verify_pw_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"[Track B2: Plain-Training Tree Map Audit — ZERO Custom Read/Write!] dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]
    eval_hpa_sub = {sn: cached_test[sn][0][:32] for sn in SUITES}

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
    tr_real_hpa = div_raw["tr_hpa"].clone()
    del div_raw
    gc.collect()

    cand_list = [s.strip() for s in args.candidates.split(",") if s.strip()]
    if "ctrl_real_diverse" not in cand_list:
        cand_list = ["ctrl_real_diverse"] + cand_list

    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    else:
        results = dict(device=str(dev), dtype=str(mdtype), identity_kls=id_kls, candidates={})

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    ref_models = {}
    for spec in cand_list:
        cname = spec.replace("/", "_").replace(":", "_")
        print(f"\n=== Track B2 Candidate: {spec} ===", flush=True)
        h_tr, h_hd, inc_last = load_candidate_states(spec, base, tr_real_hpa, mdtype)
        T = int(h_tr.shape[1])
        # Match ~1,024 tokens per Muon step regardless of sequence length T!
        bs_step = max(8, min(512, 1024 // max(T if inc_last else (T - 1), 1)))
        bs_blk = max(16, min(256, 2048 // max(T, 1)))
        tc_tr = wp.precompute_teacher_kl_for_hpa(tail, W_lm, h_tr, include_last_tok=inc_last, bs_blk=bs_blk, tok_chunk=512)
        tc_hd = wp.precompute_teacher_kl_for_hpa(tail, W_lm, h_hd, include_last_tok=inc_last, bs_blk=bs_blk, tok_chunk=512)

        c_entry = results["candidates"].setdefault(spec, dict(shape=list(h_tr.shape), include_last_tok=inc_last, cuts={}))
        for cn in cuts_run:
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            ck_p = os.path.join(ckpt_dir, f"b2_{cname}_{cn}.pt")
            if args.resume and cn in c_entry["cuts"] and os.path.exists(ck_p):
                m_out = fp1.load_mlp_ckpt(ck_p, tail.l22_mlp, D)
            else:
                # Start strictly from Raw Z (ZERO custom calculator warm-start — 100% pure plain training!)
                m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
                m_out, inf = fp1.run_converged_muon(
                    tail, W_lm, m_Z, h_tr, tc_tr, h_hd, tc_hd, D, K,
                    scope="cut_layer", n_steps=args.n_steps, bs=bs_step, include_last_tok=inc_last,
                )
                fp1.save_mlp_ckpt(ck_p, m_out, inf)
                sc = eval_rec(cn, m_out)
                jf = fp1.eval_job_faithfulness(tail, cached_test, m_out, K)
                row = dict(scores=sc, job_faith=jf, info=inf)
                if spec != "ctrl_real_diverse" and cn in ref_models:
                    m_ref = ref_models[cn]
                    row["vs_real_plain_train"] = dict(
                        delta_all4=round(sc["avg_all4"] - results["candidates"]["ctrl_real_diverse"]["cuts"][cn]["scores"]["avg_all4"], 5),
                        delta_all5=round(sc["avg_all5"] - results["candidates"]["ctrl_real_diverse"]["cuts"][cn]["scores"]["avg_all5"], 5),
                        weights=mic.compare_weights_detailed(m_Z, m_out, m_ref, K),
                        functional=mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, m_Z, m_out, m_ref, K, k_open=32),
                    )
                c_entry["cuts"][cn] = row
                save_atomic()
            if spec == "ctrl_real_diverse":
                ref_models[cn] = m_out
            sc = c_entry["cuts"][cn]["scores"]
            jf = c_entry["cuts"][cn]["job_faith"]
            dlt = c_entry["cuts"][cn].get("vs_real_plain_train", {}).get("delta_all4", 0.0)
            print(f"  [{spec:24s} | {cn}] A4={sc['avg_all4']*100:5.2f}% A5={sc['avg_all5']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% | "
                  f"delta_vs_Real={dlt*100:+6.2f} pts | to={jf['worst_takeovers']}", flush=True)
        del h_tr, h_hd, tc_tr, tc_hd
        gc.collect()

    results["elapsed_sec"] = round(time.time() - t0, 2)
    save_atomic()
    print(f"\n[Track B2 DONE in {results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cuts", default="c37p,c75p")
    ap.add_argument("--n_steps", type=int, default=400)
    ap.add_argument("--candidates", default="ctrl_real_diverse,ctrl_flat_white_noise,ctrl_single_ellipsoid,ctrl_sharp24")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/verify_pw/trackB2_plain_train_audit.json")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
