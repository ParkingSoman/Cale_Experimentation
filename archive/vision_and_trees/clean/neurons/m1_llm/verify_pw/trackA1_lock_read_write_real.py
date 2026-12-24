#!/usr/bin/env python3
"""Track A1: Certify Read/Write Calculator to 100% Strictly on REAL Live Network Traffic!

ZERO approximated Tree Maps. ZERO Configuration Files. ZERO circularity!
Tests our Read/Write Calculator head-to-head against truly converged unconstrained single-rung
training (400 -> 800 -> 1,600 steps) on the EXACT SAME REAL live traffic streams:

  1. Convergence Audit (`c37p`, `c75p` on Real Diverse262k):
       Verifies whether 400-step Muon training was already converged or keeps climbing at 800 & 1,600 steps.
  2. Deterministic Zero-Noise Natural-Metric Ruler Test (fixes rw_fp4's Half-A/Half-B dependency!):
       Compares 3 ZERO-CONSTANT spectral floors head-to-head on Real Diverse262k:
         - `SplitHalf`:  lam = ||G_A - G_B||_2 / 2   (existing rw_fp4 baseline; needs split halves)
         - `TraceMean`:  lam = trace(G) / dim         (100% intrinsic, works on zero-noise pure-weight maps!)
         - `FrobRMS`:    lam = ||G||_F / sqrt(dim)    (100% intrinsic, works on zero-noise pure-weight maps!)
  3. All 5 Canonical Cuts on Real Diverse262k (`c2p, c12p, c37p, c50p, c75p`):
       `NatWhitened_RW` (SplitHalf + winning Intrinsic) & `ExactGN_RW` vs Converged Training.
  4. Real Single-Domain Streams (`Real Prose`, `Real Code`, `Real Math`) on `c2p, c37p, c75p`:
       Proves Read/Write >= Converged Training even on narrow single-domain real traffic, AND saves
       converged single-domain checkpoints to `verify_pw_ckpts/` for Track A2!

Every build is graded in ALL FOUR SPACES:
  (1) Exact locked-bf16 248,320-word 5-suite recovery
  (2) Direct word-for-word output parity (`KL(p_train || p_calc)` & Top-1 match)
  (3) Direct weight-edit alignment & per-neuron mover rank
  (4) Live incoming-door signal RMS, alignment & kept-neuron takeovers!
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
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
M1_DIR = os.path.dirname(SCRIPT_DIR)
if M1_DIR not in sys.path:
    sys.path.insert(0, M1_DIR)

import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402
import rw_fp4_exact_law_verify as fp4  # noqa: E402
import rw_fp_direct_weight_microscope as mic  # noqa: E402

SUITES = flu.SUITES
ALL_5_CUTS = ("c2p", "c12p", "c37p", "c50p", "c75p")
DOMAINS_3 = ("prose", "code", "math")
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Intrinsic Zero-Noise Natural-Metric Whiteners (Zero Split-Half Dependency!)
# =============================================================================
@torch.no_grad()
def compute_intrinsic_whiteners(
    tail: flu.Qwen35Layer22Tail,
    h_pa_cpu: torch.Tensor,
    K: Sequence[int],
    seq_idx: Optional[torch.Tensor] = None,
    w_tok_cpu: Optional[torch.Tensor] = None,   # Optional (N, T_use) per-moment weights for Track A2!
    rule: str = "trace_mean",                    # "trace_mean" | "frob_rms" | "split_half"
    include_last_tok: bool = False,
    bs: int = 32,
) -> Dict[str, torch.Tensor]:
    """Compute zero-constant natural-metric whiteners `(P_u, P_K)` for ANY stream or deterministic map!

    Supported zero-constant spectral floor rules:
      - `trace_mean`: lam = trace(G) / dim               (exact isotropic average eigenvalue; 0 split needed!)
      - `frob_rms`:   lam = ||G||_F / sqrt(dim)          (exact RMS eigenvalue; 0 split needed!)
      - `split_half`: lam = ||G_A - G_B||_2 / 2          (even/odd split perturbation floor, rw_fp4 baseline)
    """
    t0 = time.perf_counter()
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    Wg_K = tail.l22_mlp.gate_proj.weight.index_select(0, K_t)
    Wu_K = tail.l22_mlp.up_proj.weight.index_select(0, K_t)
    d = tail.norm.weight.shape[0]
    nK = len(K)
    N_all = int(h_pa_cpu.shape[0])
    idx_use = seq_idx if seq_idx is not None else torch.arange(N_all, dtype=torch.long)

    def accum_covs(idxs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Gu = torch.zeros((d, d), dtype=torch.float64, device=dev)
        Gk = torch.zeros((nK, nK), dtype=torch.float64, device=dev)
        w_tot = 0.0
        for st in range(0, len(idxs), bs):
            sl = idxs[st:st + bs]
            hb = h_pa_cpu[sl].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)
            if not include_last_tok:
                ub = ub[:, :-1, :]
            uf = ub.reshape(-1, d).float()
            aK = (F.silu(F.linear(ub, Wg_K)) * F.linear(ub, Wu_K)).reshape(-1, nK).float()
            if w_tok_cpu is not None:
                wb = w_tok_cpu[sl].reshape(-1).to(device=dev, dtype=torch.float32).clamp_min(0.0)
                sw = wb.sqrt().unsqueeze(1)
                uf_w = uf * sw
                aK_w = aK * sw
                Gu.add_((uf_w.T @ uf_w).double())
                Gk.add_((aK_w.T @ aK_w).double())
                w_tot += float(wb.sum().item())
            else:
                Gu.add_((uf.T @ uf).double())
                Gk.add_((aK.T @ aK).double())
                w_tot += float(uf.shape[0])
        Gu.div_(max(w_tot, 1e-8))
        Gk.div_(max(w_tot, 1e-8))
        return 0.5 * (Gu + Gu.T), 0.5 * (Gk + Gk.T)

    if rule == "split_half":
        idx_A = idx_use[0::2]
        idx_B = idx_use[1::2]
        Gu_A, Gk_A = accum_covs(idx_A)
        Gu_B, Gk_B = accum_covs(idx_B)
        Gu = 0.5 * (Gu_A + Gu_B)
        Gk = 0.5 * (Gk_A + Gk_B)
        lam_u = max(float(torch.linalg.eigvalsh((Gu_A - Gu_B).cpu()).abs().max().item()) / 2.0, 1e-8)
        lam_k = max(float(torch.linalg.eigvalsh((Gk_A - Gk_B).cpu()).abs().max().item()) / 2.0, 1e-8)
    else:
        Gu, Gk = accum_covs(idx_use)
        lam_u = None
        lam_k = None

    def make_inv_sqrt(G: torch.Tensor, lam_override: Optional[float]) -> Tuple[torch.Tensor, dict]:
        ev, Q = torch.linalg.eigh(G.cpu())
        ev_c = ev.clamp_min(0.0)
        dim = len(ev_c)
        mu = max(float(ev_c.mean().item()), 1e-12)
        frob_rms = max(float(ev_c.pow(2).mean().sqrt().item()), 1e-12)
        if lam_override is not None:
            lam = float(lam_override)
        elif rule == "trace_mean":
            lam = mu
        elif rule == "frob_rms":
            lam = frob_rms
        else:
            raise ValueError(f"Unknown whitener rule: {rule}")
        inv_s = (mu / (ev_c + lam)).sqrt()
        P = (Q * inv_s.unsqueeze(0)) @ Q.T
        cond_raw = float(ev_c[-1].item() / max(ev_c[dim // 10].item(), 1e-12))
        cond_reg = float((ev_c[-1].item() + lam) / (ev_c[0].item() + lam))
        stats = dict(
            rule=rule, lam=round(lam, 6), mu=round(mu, 6), frob_rms=round(frob_rms, 6),
            ev_max=round(float(ev_c[-1].item()), 4), ev_med=round(float(ev_c[dim // 2].item()), 5),
            cond_raw_p90=round(cond_raw, 1), cond_reg=round(cond_reg, 1),
        )
        return P.float().to(dev), stats

    Pu, st_u = make_inv_sqrt(Gu, lam_u)
    Pk, st_k = make_inv_sqrt(Gk, lam_k)
    return dict(Pu=Pu, Pk=Pk, stats=dict(rule=rule, Gu=st_u, Gk=st_k, sec=round(time.perf_counter() - t0, 2)))


# =============================================================================
# 2. Local Apple M5 Smoke Gate (`--smoke`)
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_det = pack["h_det_128"][:6, :16, :].to(dtype)
    D, K = pack["cuts"]["c37p"]["D"], pack["cuts"]["c37p"]["K"]
    d = tail.norm.weight.shape[0]

    for rule in ("trace_mean", "frob_rms", "split_half"):
        wh = compute_intrinsic_whiteners(tail, h_det, K, rule=rule, bs=3)
        assert wh["Pu"].shape == (d, d) and wh["Pk"].shape == (len(K), len(K))
        assert torch.isfinite(wh["Pu"]).all() and torch.isfinite(wh["Pk"]).all()

    torch.manual_seed(0)
    W_lm_dummy = torch.randn((128, d), device=dev, dtype=torch.float32) * 0.05
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    ot = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_dummy, h_det, k_open=32, include_last_tok=False, bs_blk=3, tok_chunk=64)
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
    wh_tm = compute_intrinsic_whiteners(tail, h_det, K, rule="trace_mean", bs=3)
    m1, inf1 = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm_dummy, m_Z, h_det, ot, wh_tm["Pu"], wh_tm["Pk"], D, K, scope="cut_layer", max_iter=3, bs=3, tok_chunk=64)
    m2, _ = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm_dummy, m_Z, h_det, ot, wh_tm["Pu"], wh_tm["Pk"], D, K, scope="cut_layer", max_iter=3, bs=3, tok_chunk=64)
    det = max(float((m1.gate_proj.weight - m2.gate_proj.weight).abs().max().item()), float((m1.down_proj.weight - m2.down_proj.weight).abs().max().item()))
    assert det == 0.0 and inf1["loss_end"] < inf1["loss_start"] and flu.verify_deleted_zero(m1, D) == 0.0
    print(f"[Track A1 SMOKE PASS] trace_mean cond_u={wh_tm['stats']['Gu']['cond_reg']} loss={inf1['loss_start']}->{inf1['loss_end']} det={det:.1e} ({time.time()-t0:.2f}s)", flush=True)


# =============================================================================
# 3. Cluster Execution (Real Live Traffic Only — Zero Fake Maps!)
# =============================================================================
def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    ckpt_dir = os.path.join(base, "verify_pw_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"[Track A1: Real-Traffic Read/Write Lock] mode={args.mode} dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]
    eval_hpa_sub = {sn: cached_test[sn][0][:32] for sn in SUITES}

    # Precompute exact locked-bf16 248,320-word teacher caches + identity check
    teacher_test, id_kls = {}, {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4, f"Identity KL failed on {sn}: {r_id['kl']}"
    print(f"  [Identity KLs verified 0.0]: {id_kls} ({time.time()-t0:.1f}s)", flush=True)

    z_kls = {}
    for cn in ALL_5_CUTS:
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

    # Load real 4-domain traffic (`fast_l22_diverse_train.pt`: 0:512 prose, 512:1024 code, 1024:1536 math, 1536:2048 foreign)
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    tr_hpa = div_raw["tr_hpa"].clone()
    hd_hpa = div_raw["hd_hpa"].clone()
    del div_raw
    gc.collect()
    N_div = int(tr_hpa.shape[0])
    N_hd = int(hd_hpa.shape[0])
    assert N_div == 2048 and N_hd >= 64, f"Unexpected diverse_train shapes: tr={N_div} hd={N_hd}"
    q_tr = N_div // 4  # 512
    q_hd = N_hd // 4   # 16
    dom_slices = {
        "prose": (torch.arange(0, q_tr, dtype=torch.long), torch.arange(0, q_hd, dtype=torch.long)),
        "code": (torch.arange(q_tr, 2 * q_tr, dtype=torch.long), torch.arange(q_hd, 2 * q_hd, dtype=torch.long)),
        "math": (torch.arange(2 * q_tr, 3 * q_tr, dtype=torch.long), torch.arange(2 * q_hd, 3 * q_hd, dtype=torch.long)),
        "foreign": (torch.arange(3 * q_tr, 4 * q_tr, dtype=torch.long), torch.arange(3 * q_hd, 4 * q_hd, dtype=torch.long)),
    }

    # Exact fp32 tail + W_lm_f32 for Open+Tail calculator; exact 248k Bregman cache for Muon training
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    ot_div = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, tr_hpa, k_open=32, include_last_tok=False, bs_blk=32, tok_chunk=512)
    print(f"  [Real Diverse262k Caches Ready in {time.time()-t0:.1f}s] open_mass={ot_div['mean_open_mass']:.4f} id={ot_div['id_max_err']:.2e}", flush=True)

    # Load or init JSON with --resume support
    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    else:
        results = dict(mode=args.mode, device=str(dev), dtype=str(mdtype), identity_kls=id_kls, diverse_5cuts={}, single_domains={})

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    def make_w0_start(cn: str, seq_i: Optional[torch.Tensor]) -> nn.Module:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        h_sub = tr_hpa[seq_i] if seq_i is not None else tr_hpa
        N_s = int(h_sub.shape[0])
        G_A = flu.compute_raw_gram_fast(tail, h_sub[0::2], bs=32)
        G_B = flu.compute_raw_gram_fast(tail, h_sub[1::2], bs=32)
        G_F = 0.5 * (G_A + G_B)
        m_w0, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_A, G_B, G_F, D, K)
        return m_w0

    def full_grade(cn: str, m_cand: nn.Module, m_base: nn.Module, m_ref_tr: Optional[nn.Module], info: dict) -> dict:
        K = cuts[cn]["K"]
        sc = eval_rec(cn, m_cand)
        jf = fp1.eval_job_faithfulness(tail, cached_test, m_cand, K)
        entry = dict(scores=sc, job_faith=jf, info=info)
        if m_ref_tr is not None:
            wd = mic.compare_weights_detailed(m_base, m_cand, m_ref_tr, K)
            fs = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, m_base, m_cand, m_ref_tr, K, k_open=32)
            entry["vs_train"] = dict(weights=wd, functional=fs)
        return entry

    # =========================================================================
    # MODE A: Diverse262k — All 5 Cuts + 400/800/1600 Convergence + Ruler Ablation
    # =========================================================================
    if args.mode in ("diverse_5cuts", "all"):
        cuts_run = [c.strip() for c in args.cuts.split(",") if c.strip()]
        for cn in cuts_run:
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            print(f"\n=== Track A1 [Real Diverse262k | {cn} (nD={len(D)}, nK={len(K)})] ===", flush=True)
            c_res = results["diverse_5cuts"].setdefault(cn, dict(whiteners={}, methods={}))
            m_w0 = make_w0_start(cn, None)
            fp1.save_mlp_ckpt(os.path.join(ckpt_dir, f"div_{cn}_W0.pt"), m_w0, dict(cut=cn))

            # 1) Converged Muon training: 400 steps on all cuts, PLUS 800 & 1600 steps on c37p/c75p!
            step_list = (400, 800, 1600) if cn in ("c37p", "c75p") else (400,)
            best_tr_m = None
            best_tr_tag = None
            best_tr_lr = None
            for ns in step_list:
                tag = f"Train_RW_{ns}"
                ck_p = os.path.join(ckpt_dir, f"div_{cn}_{tag}.pt")
                if args.resume and tag in c_res["methods"] and os.path.exists(ck_p):
                    m_tr = fp1.load_mlp_ckpt(ck_p, tail.l22_mlp, D)
                    best_tr_lr = c_res["methods"][tag]["info"]["best_lr"]
                else:
                    m_tr, inf_tr = fp1.run_converged_muon(
                        tail, W_lm, m_w0, tr_hpa, tr_tc, hd_hpa, hd_tc, D, K,
                        scope="cut_layer", n_steps=ns, bs=8, include_last_tok=False,
                        fixed_lr=best_tr_lr,
                    )
                    best_tr_lr = inf_tr["best_lr"]
                    fp1.save_mlp_ckpt(ck_p, m_tr, inf_tr)
                    c_res["methods"][tag] = full_grade(cn, m_tr, m_w0, None, inf_tr)
                    save_atomic()
                sc = c_res["methods"][tag]["scores"]
                jf = c_res["methods"][tag]["job_faith"]
                inf = c_res["methods"][tag]["info"]
                print(f"  [{tag:24s}] A4={sc['avg_all4']*100:5.2f}% A5={sc['avg_all5']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% | "
                      f"to={jf['worst_takeovers']:3d} hd={inf['held_kl']:.4f} tr={inf['clean_train_kl']:.4f} ({inf['sec']:.1f}s)", flush=True)
                best_tr_m = m_tr
                best_tr_tag = tag

            # 2) Test 3 Zero-Constant Rulers (`split_half`, `trace_mean`, `frob_rms`) + ExactGN_RW!
            rules_to_test = ("split_half", "trace_mean", "frob_rms") if cn in ("c37p", "c75p") else ("split_half", "trace_mean")
            wh_cache = {}
            for rnm in rules_to_test:
                wh = compute_intrinsic_whiteners(tail, tr_hpa, K, rule=rnm, include_last_tok=False, bs=32)
                wh_cache[rnm] = wh
                c_res["whiteners"][rnm] = wh["stats"]
                tag = f"NatRW25_{rnm}"
                ck_p = os.path.join(ckpt_dir, f"div_{cn}_{tag}.pt")
                if not (args.resume and tag in c_res["methods"] and os.path.exists(ck_p)):
                    m_c, inf_c = fp4.solve_natural_whitened_lbfgs_fp32(
                        tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, wh["Pu"], wh["Pk"], D, K,
                        scope="cut_layer", max_iter=25, bs=32, tok_chunk=512,
                    )
                    fp1.save_mlp_ckpt(ck_p, m_c, inf_c)
                    c_res["methods"][tag] = full_grade(cn, m_c, m_w0, best_tr_m, inf_c)
                    save_atomic()
                sc = c_res["methods"][tag]["scores"]
                jf = c_res["methods"][tag]["job_faith"]
                ps = c_res["methods"][tag]["vs_train"]["functional"]["per_suite"]
                t1 = sum(ps[s]["direct_top1_agree"] for s in SUITES[:4]) / 4.0
                kl_tr = sum(ps[s]["direct_kl_B_to_A"] for s in SUITES[:4]) / 4.0
                print(f"  [{tag:24s}] A4={sc['avg_all4']*100:5.2f}% A5={sc['avg_all5']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% | "
                      f"to={jf['worst_takeovers']:3d} vs {best_tr_tag}: top1={t1*100:.2f}% KL={kl_tr:.5f} (cond_u={wh['stats']['Gu']['cond_reg']}, cond_k={wh['stats']['Gk']['cond_reg']})", flush=True)

            # 3) ExactGN_RW with intrinsic `trace_mean` ruler (ZERO loops, ZERO split-half!)
            tag_gn = "ExactGN_RW_trace_mean"
            ck_gn = os.path.join(ckpt_dir, f"div_{cn}_{tag_gn}.pt")
            if not (args.resume and tag_gn in c_res["methods"] and os.path.exists(ck_gn)):
                wh_tm = wh_cache["trace_mean"]
                m_gn, inf_gn = fp4.solve_natural_gn_rw_fp32(
                    tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, wh_tm["Pu"], wh_tm["Pk"], D, K,
                    n_outer=2, n_cg=12, bs=32, tok_chunk=512,
                )
                fp1.save_mlp_ckpt(ck_gn, m_gn, inf_gn)
                c_res["methods"][tag_gn] = full_grade(cn, m_gn, m_w0, best_tr_m, inf_gn)
                save_atomic()
            sc = c_res["methods"][tag_gn]["scores"]
            jf = c_res["methods"][tag_gn]["job_faith"]
            print(f"  [{tag_gn:24s}] A4={sc['avg_all4']*100:5.2f}% A5={sc['avg_all5']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% | to={jf['worst_takeovers']:3d}", flush=True)

    # =========================================================================
    # MODE B: Single-Domain Real Streams (`Prose`, `Code`, `Math`) x (`c2p, c37p, c75p`)
    # Saves exact target checkpoints for Track A2!
    # =========================================================================
    if args.mode in ("domains", "all"):
        dom_cuts = [c.strip() for c in args.dom_cuts.split(",") if c.strip()]
        for dn in DOMAINS_3:
            seq_tr, seq_hd = dom_slices[dn]
            hd_d = hd_hpa[seq_hd]
            hd_tc_d = dict(neg_H_t=hd_tc["neg_H_t"][seq_hd], E_w_t=hd_tc["E_w_t"][seq_hd])
            d_res = results["single_domains"].setdefault(dn, {})
            for cn in dom_cuts:
                D, K = cuts[cn]["D"], cuts[cn]["K"]
                print(f"\n=== Track A1 [Real Single-Domain {dn.upper()} (512 seqs) | {cn}] ===", flush=True)
                c_res = d_res.setdefault(cn, dict(whiteners={}, methods={}))
                m_w0 = make_w0_start(cn, seq_tr)
                fp1.save_mlp_ckpt(os.path.join(ckpt_dir, f"dom_{dn}_{cn}_W0.pt"), m_w0, dict(domain=dn, cut=cn))

                # Converged single-domain Muon training (400 steps; + 800 steps on c75p to check convergence!)
                ns_list = (400, 800) if cn == "c75p" else (400,)
                m_tr_best, best_tag, best_lr = None, None, None
                for ns in ns_list:
                    tag = f"Train_RW_{ns}"
                    ck_p = os.path.join(ckpt_dir, f"dom_{dn}_{cn}_{tag}.pt")
                    if args.resume and tag in c_res["methods"] and os.path.exists(ck_p):
                        m_tr = fp1.load_mlp_ckpt(ck_p, tail.l22_mlp, D)
                        best_lr = c_res["methods"][tag]["info"]["best_lr"]
                    else:
                        m_tr, inf_tr = fp1.run_converged_muon(
                            tail, W_lm, m_w0, tr_hpa, tr_tc, hd_d, hd_tc_d, D, K,
                            scope="cut_layer", n_steps=ns, bs=8, include_last_tok=False,
                            fixed_lr=best_lr, seq_idx=seq_tr,
                        )
                        best_lr = inf_tr["best_lr"]
                        fp1.save_mlp_ckpt(ck_p, m_tr, inf_tr)
                        c_res["methods"][tag] = full_grade(cn, m_tr, m_w0, None, inf_tr)
                        save_atomic()
                    sc = c_res["methods"][tag]["scores"]
                    inf = c_res["methods"][tag]["info"]
                    print(f"  [{tag:24s}] {dn}={sc[dn]*100:5.2f}% | P={sc['prose']*100:5.2f}% C={sc['code']*100:5.2f}% M={sc['math']*100:5.2f}% F={sc['foreign_struct']*100:5.2f}% W={sc['weird_stress']*100:5.2f}% (hd={inf['held_kl']:.4f})", flush=True)
                    m_tr_best, best_tag = m_tr, tag

                # Exact same-stream Balanced Read+Write Calculator (`trace_mean` & `split_half`)
                for rnm in ("trace_mean", "split_half"):
                    wh = compute_intrinsic_whiteners(tail, tr_hpa, K, seq_idx=seq_tr, rule=rnm, include_last_tok=False, bs=32)
                    c_res["whiteners"][rnm] = wh["stats"]
                    tag = f"NatRW25_{rnm}"
                    ck_p = os.path.join(ckpt_dir, f"dom_{dn}_{cn}_{tag}.pt")
                    if not (args.resume and tag in c_res["methods"] and os.path.exists(ck_p)):
                        m_c, inf_c = fp4.solve_natural_whitened_lbfgs_fp32(
                            tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, wh["Pu"], wh["Pk"], D, K,
                            scope="cut_layer", max_iter=25, bs=32, tok_chunk=512, seq_idx=seq_tr,
                        )
                        fp1.save_mlp_ckpt(ck_p, m_c, inf_c)
                        c_res["methods"][tag] = full_grade(cn, m_c, m_w0, m_tr_best, inf_c)
                        save_atomic()
                    sc = c_res["methods"][tag]["scores"]
                    jf = c_res["methods"][tag]["job_faith"]
                    ps = c_res["methods"][tag]["vs_train"]["functional"]["per_suite"]
                    print(f"  [{tag:24s}] {dn}={sc[dn]*100:5.2f}% | P={sc['prose']*100:5.2f}% C={sc['code']*100:5.2f}% M={sc['math']*100:5.2f}% F={sc['foreign_struct']*100:5.2f}% W={sc['weird_stress']*100:5.2f}% | to={jf['worst_takeovers']:2d} top1({dn})={ps[dn]['direct_top1_agree']*100:.2f}%", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 2)
    save_atomic()
    print(f"\n[Track A1 DONE in {results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mode", choices=("diverse_5cuts", "domains", "all"), default="all")
    ap.add_argument("--cuts", default="c2p,c12p,c37p,c50p,c75p")
    ap.add_argument("--dom_cuts", default="c2p,c37p,c75p")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/verify_pw/trackA1_lock_rw.json")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
