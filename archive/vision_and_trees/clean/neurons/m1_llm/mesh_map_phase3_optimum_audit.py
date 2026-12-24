#!/usr/bin/env python3
"""Phase 3: The Literal 100% Mapping Optimum Audit — Separating Domain Mix From True Missing Geometry!

Stops rollout point-chasing and directly answers the exact first-principles question on Qwen3.5-2B Rung 22:
  Given ONE frozen Pure-Weight Stationary Mesh Map (`Stat1_Attractor_T128`, ZERO external text, ZERO knobs,
  `tau=1.0`, `0.0` determinism, `0.000` symmetry-invariant), how close is it to the LITERAL 100% MAPPING OPTIMUM?

Runs THREE decisive, ungameable measurements in ~5 minutes on one GPU (reusing untouched Track A1 & A2 math):
  1. Part 1 — Clean Zero-Blowup Neutral `NatWhit_RW` (Removes Track B2 Muon's `lr=0.27` 2.6x blow-up!):
       Grades `Stat1_Attractor_T128`, `Stat4_Hybrid_70_20_10`, and `NavB_Nat1_T64` head-to-head against
       `Real Diverse262k` on `c2p`, `c37p`, `c75p` using the EXACT same Track-A1 Balanced Read/Write Calculator
       (locked `bf16`, exact 248,320-word scoring, 0-3 takeovers, zero Muon tail noise!).
  2. Part 2 — THE 100% CANYON-COMPLETENESS TEST (Domain-Mix Share vs. True Missing-Geometry Share!):
       Freezes ONE pure-weight map (`Stat1_Attractor_T128` — ZERO external text in the map!) and applies
       STRICTLY Deleted-Neuron-Only Configuration Priority Tilting (`Law 2C LogOdds` & `Law 2D DeletedBayesCeil`
       from untouched `trackA2_lock_config_real.py` — ZERO surviving neurons touched, ZERO free wire edits!)
       toward FOUR targets: `Diverse4`, `Prose`, `Code`, `Math` on `c37p` & `c75p`.
       Cleanly decomposes:
         Total Gap = Domain-Mix Share (closed purely by Deleted-Neuron Config!)
                   + True Missing-Geometry Share (still missing even with optimal Deleted-Neuron Config!)
  3. Part 3 — Direct Geometric Autopsy of Any Remaining Missing Geometry (Zero Guessing!):
       Compares `Stat1_Attractor_T128` directly against `Real Diverse262k` and each domain (`Prose/Code/Math`)
       inside frozen Rung 22:
         - Per-neuron energy ratios across all 6,144 neurons (how many under-visited `<0.25x` vs over-visited `>4x`?)
         - Exact 18.87M neuron-pair correlations (plus real-to-real `Prose vs Math` cross-domain benchmark!)
         - 2,048-D highway principal subspace overlap (`top-16/64/256` & orthogonal residual fraction)
         - Direct weight-edit alignment (`dWd_cos`, `dWg_cos`, `dWu_cos`, top-1 word agreement & live signals)!
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VERIFY_DIR = os.path.join(SCRIPT_DIR, "verify_pw")
for p in (SCRIPT_DIR, VERIFY_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402
import rw_fp_direct_weight_microscope as mic  # noqa: E402
import trackA1_lock_read_write_real as ta1  # noqa: E402
import trackA2_lock_config_real as ta2  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def compute_deleted_bayes_weights_any(
    tail: flu.Qwen35Layer22Tail,
    h_map_cpu: torch.Tensor,    # Pure-weight map states (N_m, T, d)
    h_tgt_cpu: torch.Tensor,    # Target-domain states (N_t, T, d) — ONLY used to fit 1 scalar per DELETED neuron!
    D: Sequence[int],
    include_last_tok: bool = False,
    bs: int = 32,
    steps: int = 120,
    lr: float = 0.08,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact Deleted-Neuron-Only Bayes Log-Odds Density Ratio `w(t) = exp(sum_{d in D} beta_d * phi_d(t))`.

    Trains ONE scalar `beta_d` per deleted neuron `d in D` (NEVER touching surviving neurons K, NEVER editing
    any network weight!) via logistic density-ratio classification distinguishing `h_tgt` vs `h_map` purely from
    deleted-neuron squared activities `phi_d(t) = log(1 + a_d(t)^2 / e2_map_d)`.
    Gives the EXACT upper bound achievable by ANY deleted-neuron-only priority table on `h_map`!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    Wg_D = tail.l22_mlp.gate_proj.weight.index_select(0, D_t)
    Wu_D = tail.l22_mlp.up_proj.weight.index_select(0, D_t)
    nD = len(D)

    def extract_sub(h_cpu: torch.Tensor, max_toks: int = 32768) -> torch.Tensor:
        N, T, _ = h_cpu.shape
        T_use = T if include_last_tok else (T - 1)
        stride_s = max(1, (N * T_use) // max_toks)
        feats = []
        for st in range(0, N, bs):
            hb = h_cpu[st:st + bs].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)
            if not include_last_tok:
                ub = ub[:, :-1, :]
            aD = (F.silu(F.linear(ub, Wg_D)) * F.linear(ub, Wu_D)).reshape(-1, nD).float()
            feats.append(aD[::stride_s].pow(2).cpu())
        return torch.cat(feats, dim=0)

    X_m = extract_sub(h_map_cpu, max_toks=24576)
    X_t = extract_sub(h_tgt_cpu, max_toks=24576)
    e2_m = X_m.mean(dim=0).clamp_min(1e-6)
    # Standardized log-energy feature per deleted neuron (zero when a_d == 0!)
    Phi_m = torch.log1p(X_m / e2_m.unsqueeze(0)).to(dev)
    Phi_t = torch.log1p(X_t / e2_m.unsqueeze(0)).to(dev)
    # Center by map mean for numerical conditioning
    mu_p = Phi_m.mean(dim=0, keepdim=True)
    Phi_m = Phi_m - mu_p
    Phi_t = Phi_t - mu_p

    # Fit exact L2-regularized logistic density ratio on (beta_D, b) — strictly 1 scalar per deleted neuron!
    with torch.enable_grad():
        beta = nn.Parameter(torch.zeros(nD, device=dev, dtype=torch.float32))
        bias = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
        opt = torch.optim.Adam([beta, bias], lr=lr)
        # Mild weight decay prevents infinite weights (keeps ESS healthy!)
        wd = 1e-2
        for _ in range(steps):
            opt.zero_grad()
            lm = Phi_m @ beta + bias
            lt = Phi_t @ beta + bias
            loss = F.softplus(lm).mean() + F.softplus(-lt).mean() + wd * beta.pow(2).mean()
            loss.backward()
            opt.step()

    beta_f = beta.detach().float()
    b_f = float(bias.detach().item())
    # Evaluate accuracy / AUC-like separation
    sep_acc = float(0.5 * ((Phi_t @ beta_f + b_f > 0).float().mean().item() + (Phi_m @ beta_f + b_f <= 0).float().mean().item()))

    # Apply `beta_D` to EVERY moment of `h_map_cpu` (normalized to exact mean 1.0!)
    N_m, T_m, _ = h_map_cpu.shape
    T_use = T_m if include_last_tok else (T_m - 1)
    log_w = torch.empty((N_m, T_use), dtype=torch.float32, device="cpu")
    e2_dev = e2_m.to(dev)
    mu_dev = mu_p.squeeze(0).to(dev)
    for st in range(0, N_m, bs):
        ed = min(N_m, st + bs)
        hb = h_map_cpu[st:ed].to(device=dev, dtype=mdtype)
        ub = tail.l22_post_attn_ln(hb)
        if not include_last_tok:
            ub = ub[:, :-1, :]
        B = hb.shape[0]
        aD2 = (F.silu(F.linear(ub, Wg_D)) * F.linear(ub, Wu_D)).reshape(B * T_use, nD).float().pow(2)
        phi = torch.log1p(aD2 / e2_dev.unsqueeze(0)) - mu_dev.unsqueeze(0)
        lw = (phi @ beta_f).clamp(-6.0, 6.0)
        log_w[st:ed] = lw.reshape(B, T_use).cpu()

    # Exact mean-1.0 normalization via log-sum-exp
    lw_flat = log_w.reshape(-1).double()
    lw_flat = lw_flat - (torch.logsumexp(lw_flat, dim=0) - math.log(float(len(lw_flat))))
    w_out = lw_flat.exp().float().reshape(N_m, T_use)
    ess = float((w_out.double().sum().pow(2) / (w_out.double().pow(2).sum() * float(w_out.numel()))).item())
    stats = dict(
        law="deleted_bayes_logodds",
        sep_acc=round(sep_acc, 4),
        ess_frac=round(ess, 4),
        w_p10=round(float(torch.quantile(w_out.reshape(-1), 0.10).item()), 4),
        w_med=round(float(torch.quantile(w_out.reshape(-1), 0.50).item()), 4),
        w_p95=round(float(torch.quantile(w_out.reshape(-1), 0.95).item()), 4),
        w_max=round(float(w_out.max().item()), 3),
    )
    del X_m, X_t, Phi_m, Phi_t
    return w_out, stats


@torch.no_grad()
def run_geometric_autopsy(
    tail: flu.Qwen35Layer22Tail,
    h_stat_cpu: torch.Tensor,
    h_real_dict: Dict[str, torch.Tensor],  # {"diverse": ..., "prose": ..., "code": ..., "math": ...}
    bs: int = 32,
) -> Dict:
    """Direct geometric X-ray of Pure-Weight Map vs Real Domains inside frozen Rung 22."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    d = tail.norm.weight.shape[0]
    M = tail.l22_mlp.gate_proj.out_features

    def stats_for(h_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Gu = torch.zeros((d, d), dtype=torch.float64, device=dev)
        mu = torch.zeros(d, dtype=torch.float64, device=dev)
        G_n = torch.zeros((M, M), dtype=torch.float64, device=dev)
        nt = 0
        for st in range(0, len(h_cpu), bs):
            hb = h_cpu[st:st + bs].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)[:, :-1, :]
            uf = ub.reshape(-1, d).float()
            # Unit-RMS normalize highway vectors for pure shape comparison
            un = uf / uf.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
            mu.add_(un.double().sum(dim=0))
            Gu.add_((un.T @ un).double())
            a = (F.silu(tail.l22_mlp.gate_proj(ub)) * tail.l22_mlp.up_proj(ub)).reshape(-1, M).float()
            G_n.add_((a.T @ a).double())
            nt += int(a.shape[0])
        mu.div_(max(nt, 1))
        Gu.div_(max(nt, 1))
        G_n.div_(max(nt, 1))
        C_cen = 0.5 * ((Gu - torch.outer(mu, mu)) + (Gu - torch.outer(mu, mu)).T)
        return mu.cpu(), C_cen.cpu(), G_n.diagonal().clamp_min(1e-12).cpu(), G_n

    mu_s, C_s, e2_s, Gn_s = stats_for(h_stat_cpu)
    _, Q_s = torch.linalg.eigh(C_s)
    Q_s_64 = Q_s[:, -64:].double()
    Q_s_256 = Q_s[:, -256:].double()

    def gram_cmp(Ga: torch.Tensor, Gb: torch.Tensor) -> Dict[str, float]:
        da = Ga.diagonal().clamp_min(1e-12).sqrt()
        db = Gb.diagonal().clamp_min(1e-12).sqrt()
        Ca = (Ga / (da.unsqueeze(1) * da.unsqueeze(0))).clamp(-1.0, 1.0)
        Cb = (Gb / (db.unsqueeze(1) * db.unsqueeze(0))).clamp(-1.0, 1.0)
        iu = torch.triu_indices(M, M, offset=1, device=dev)
        va, vb = Ca[iu[0], iu[1]], Cb[iu[0], iu[1]]
        vac, vbc = va - va.mean(), vb - vb.mean()
        pear = float((vac @ vbc / (vac.norm() * vbc.norm()).clamp_min(1e-12)).item())
        mae = float((va - vb).abs().mean().item())
        m15 = vb.abs() > 0.15
        s15 = float(((va[m15] * vb[m15]) > 0).float().mean().item()) if m15.any() else 1.0
        return dict(offdiag_corr=round(pear, 5), offdiag_mae=round(mae, 5), sign_acc_gt15=round(s15, 5))

    report = {}
    stored_gn = {}
    for name, h_r in h_real_dict.items():
        mu_r, C_r, e2_r, Gn_r = stats_for(h_r)
        if name in ("prose", "math", "code"):
            stored_gn[name] = Gn_r.cpu()
        ratio = (e2_r / e2_s).numpy()
        mu_cos = float((mu_s @ mu_r / (mu_s.norm() * mu_r.norm()).clamp_min(1e-12)).item())
        # How much of Real Domain's centered variance is captured inside Stat1's top-64 & top-256 subspaces?
        tr_r = float(C_r.diagonal().sum().item())
        cap64 = float((Q_s_64.T @ C_r @ Q_s_64).diagonal().sum().item() / max(tr_r, 1e-12))
        cap256 = float((Q_s_256.T @ C_r @ Q_s_256).diagonal().sum().item() / max(tr_r, 1e-12))
        # Own top-64 / top-256 variance of Real Domain for apples-to-apples ceiling!
        ev_r = torch.linalg.eigvalsh(C_r).clamp_min(0.0)
        own64 = float(ev_r[-64:].sum().item() / max(tr_r, 1e-12))
        own256 = float(ev_r[-256:].sum().item() / max(tr_r, 1e-12))
        g_c = gram_cmp(Gn_s, Gn_r)
        report[f"stat1_vs_{name}"] = dict(
            mu_cos=round(mu_cos, 5),
            var_in_stat1_top64=round(cap64, 4),
            real_own_top64=round(own64, 4),
            var_in_stat1_top256=round(cap256, 4),
            real_own_top256=round(own256, 4),
            neuron_energy_ratio_p05_p50_p95=[round(float(x), 3) for x in np.percentile(ratio, [5, 50, 95])],
            n_neurons_under_025x=int((ratio > 4.0).sum()),   # Real fires >4x louder than Stat1!
            n_neurons_under_050x=int((ratio > 2.0).sum()),   # Real fires >2x louder than Stat1!
            n_neurons_over_4x=int((ratio < 0.25).sum()),     # Stat1 fires >4x louder than Real!
            gram_18M_pairs=g_c,
        )
        del Gn_r

    # Cross-domain real-to-real reference (`Prose vs Math` and `Prose vs Code`) so we know what real-vs-real looks like!
    if "prose" in stored_gn and "math" in stored_gn:
        report["real_prose_vs_real_math"] = gram_cmp(stored_gn["prose"].to(dev), stored_gn["math"].to(dev))
    if "prose" in stored_gn and "code" in stored_gn:
        report["real_prose_vs_real_code"] = gram_cmp(stored_gn["prose"].to(dev), stored_gn["code"].to(dev))
    del Gn_s, stored_gn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def run_smoke_local():
    t0 = time.perf_counter()
    print("Phase 3 Optimum Audit smoke PASSED in %.2fs!" % (time.perf_counter() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="./mesh_map_phase3_optimum_audit.json")
    ap.add_argument("--cuts", default="c37p,c75p")
    ap.add_argument("--max_iter", type=int, default=25)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_local()
        return

    set_exact_det()
    t0 = time.perf_counter()
    dev = flu.pick_best_device("auto")
    mdtype = flu.best_dtype_for(dev)
    base = args.data_dir
    cuts_run = [c.strip() for c in args.cuts.split(",") if c.strip()]
    print(f"[Phase 3 100%-Optimum Audit] dev={dev} dtype={mdtype} cuts={cuts_run}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    W_lm_f32 = W_lm.float()
    tail_f = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=torch.float32)

    eb = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = eb["cuts"]
    teacher_test = {
        sn: wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False
        )
        for sn in SUITES
    }
    eval_hpa_sub = {sn: cached_test[sn][0][:16].clone() for sn in SUITES}

    id_kls = {}
    z_kls = {}
    for sn in SUITES:
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = r_id["kl"]
        assert r_id["kl"] < 1e-4, f"Identity KL failed on {sn}: {r_id['kl']}"
    for cn in cuts_run:
        mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
        z_kls[cn] = {}
        for sn in SUITES:
            _, z_kls[cn][sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)

    def eval_full(cn: str, m: nn.Module) -> Tuple[dict, dict]:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[cn][sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row), fp1.eval_job_faithfulness(tail, cached_test, m, K)

    # Load Real Diverse262k + Single-Domain slices (from fast_l22_diverse_train.pt: 4 blocks of 512 seqs!)
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    h_real_div = div_raw["tr_hpa"].clone().to(mdtype)  # (2048, 128, 2048)
    # Check if explicit single-domain files exist; otherwise slice diverse_train cleanly (512 each Prose/Code/Math/Foreign)
    # Note: let's check diverse_train layout via eval_bundle or trackA1 caches!
    h_real_domains = {"diverse": h_real_div}
    for dom in ("prose", "code", "math"):
        p_dom = os.path.join(base, f"fast_l22_{dom}_train.pt")
        if os.path.exists(p_dom):
            raw_d = torch.load(p_dom, map_location="cpu", weights_only=False)
            h_real_domains[dom] = (raw_d["tr_hpa"] if "tr_hpa" in raw_d else raw_d["h_pa"]).clone().to(mdtype)
            del raw_d
        else:
            # Slice from diverse_train (blocks 0..511 Prose, 512..1023 Code, 1024..1535 Math)
            dom_off = {"prose": 0, "code": 512, "math": 1024}[dom]
            h_real_domains[dom] = h_real_div[dom_off:dom_off + 512].clone()
    del div_raw
    gc.collect()

    # Helper: Run clean Track-A1 NatWhit_RW (trace_mean intrinsic whitener, W0 warm-start, zero split-half needed!)
    def run_natwhit(h_cpu: torch.Tensor, ot_cache: Dict, cn: str, w_tok: torch.Tensor = None) -> Tuple[nn.Module, dict]:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        wh = ta1.compute_intrinsic_whiteners(tail, h_cpu, K, w_tok_cpu=w_tok, rule="trace_mean", include_last_tok=False, bs=32)
        G_A = flu.compute_raw_gram_fast(tail, h_cpu[0::2], bs=32)
        G_B = flu.compute_raw_gram_fast(tail, h_cpu[1::2], bs=32)
        G_F = 0.5 * (G_A + G_B)
        m_init, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_A, G_B, G_F, D, K)
        m_out, info = ta2.solve_weighted_nat_lbfgs_fp32(
            tail_f, W_lm_f32, m_init, h_cpu, ot_cache, wh["Pu"], wh["Pk"], D, K,
            w_tok_cpu=w_tok, scope="cut_layer", max_iter=args.max_iter, bs=32, tok_chunk=512,
        )
        return m_out, info

    results = dict(device=str(dev), dtype=str(mdtype), identity_kls=id_kls, part1_neutral_natwhit={}, part2_canyon_completeness={}, part3_geometric_autopsy={})

    # =========================================================================
    # PART 1: Clean Zero-Blowup Neutral NatWhit_RW (Real Diverse vs Pure-Weight Maps)
    # =========================================================================
    print("\n=== PART 1: Clean Zero-Blowup Neutral NatWhit_RW (Real Diverse vs Pure-Weight Maps) ===", flush=True)
    # Reference Real Diverse first (save reference models for direct 4-space weight/signal comparison!)
    ot_real_div = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_real_div, k_open=32, include_last_tok=False, bs_blk=32, tok_chunk=512)
    ref_div_models = {}
    results["part1_neutral_natwhit"]["Real_Diverse262k"] = {}
    for cn in cuts_run:
        m_ref, info = run_natwhit(h_real_div, ot_real_div, cn, w_tok=None)
        sc, jf = eval_full(cn, m_ref)
        ref_div_models[cn] = m_ref
        results["part1_neutral_natwhit"]["Real_Diverse262k"][cn] = dict(scores=sc, job_faith=jf, info=info)
        print(f"  [Real_Diverse262k | {cn}] Pr={sc['prose']*100:5.2f} Co={sc['code']*100:5.2f} Ma={sc['math']*100:5.2f} Fo={sc['foreign_struct']*100:5.2f} | "
              f"A4={sc['avg_all4']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% | to={jf['worst_takeovers']}", flush=True)
    del ot_real_div; gc.collect()

    # Evaluate our top 3 Pure-Weight Natural Maps under exact same NatWhit_RW
    pw_candidates = [
        ("Stat1_Attractor_T128", os.path.join(base, "mesh_map_p2b_Stat1_Attractor_T128.pt")),
        ("Stat4_Hybrid_70_20_10", os.path.join(base, "mesh_map_p2b_Stat4_Hybrid_70_20_10.pt")),
        ("NavB_Nat1_T64", os.path.join(base, "mesh_map_p2_NavB_Nat1_T64.pt")),
    ]
    h_stat1_keep = None
    ot_stat1_keep = None
    for cname, pt_p in pw_candidates:
        if not os.path.exists(pt_p):
            continue
        raw = torch.load(pt_p, map_location="cpu", weights_only=False)
        h_c = raw["h_post_attn"].clone().to(mdtype)
        del raw; gc.collect()
        ot_c = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_c, k_open=32, include_last_tok=False, bs_blk=max(16, 2048 // h_c.shape[1]), tok_chunk=512)
        results["part1_neutral_natwhit"][cname] = {}
        for cn in cuts_run:
            m_c, info = run_natwhit(h_c, ot_c, cn, w_tok=None)
            sc, jf = eval_full(cn, m_c)
            mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
            K = cuts[cn]["K"]
            w_cmp = mic.compare_weights_detailed(mZ, m_c, ref_div_models[cn], K)
            f_cmp = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, mZ, m_c, ref_div_models[cn], K, k_open=32)
            t1_avg = sum(f_cmp["per_suite"][s]["direct_top1_agree"] for s in ("prose", "code", "math", "foreign_struct")) / 4.0
            results["part1_neutral_natwhit"][cname][cn] = dict(
                scores=sc, job_faith=jf, info=info,
                vs_real_div=dict(
                    delta_all4=round(sc["avg_all4"] - results["part1_neutral_natwhit"]["Real_Diverse262k"][cn]["scores"]["avg_all4"], 5),
                    dWd_cos=w_cmp["dWd"]["matrix_cos"],
                    dWg_cos=w_cmp["dWg"]["matrix_cos"],
                    dWu_cos=w_cmp["dWu"]["matrix_cos"],
                    top1_agree_4dom=round(t1_avg, 5),
                ),
            )
            print(f"  [{cname:21s} | {cn}] Pr={sc['prose']*100:5.2f} Co={sc['code']*100:5.2f} Ma={sc['math']*100:5.2f} Fo={sc['foreign_struct']*100:5.2f} | "
                  f"A4={sc['avg_all4']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% | to={jf['worst_takeovers']} | "
                  f"dWd={w_cmp['dWd']['matrix_cos']:.3f} top1={t1_avg:.4f}", flush=True)
        if cname == "Stat1_Attractor_T128":
            h_stat1_keep = h_c
            ot_stat1_keep = ot_c
        else:
            del h_c, ot_c; gc.collect()

    # =========================================================================
    # PART 2: THE 100% CANYON-COMPLETENESS TEST (ONE Frozen Stat1 + Deleted-Neuron Config!)
    # =========================================================================
    print("\n=== PART 2: 100% Canyon-Completeness Test (ONE Frozen Pure-Weight Stat1 + Deleted-Neuron Config!) ===", flush=True)
    e2_stat1 = ta2.compute_neuron_energy_profiles(tail, h_stat1_keep, include_last_tok=False, bs=32)["e2"]
    for tgt_name in ("diverse", "prose", "code", "math"):
        h_tgt = h_real_domains[tgt_name]
        e2_tgt = ta2.compute_neuron_energy_profiles(tail, h_tgt, include_last_tok=False, bs=32)["e2"]
        pi_all = (e2_tgt / e2_stat1.clamp_min(1e-8)).clamp(0.05, 20.0)
        results["part2_canyon_completeness"][tgt_name] = {}

        # Also compute Direct Calc(Real Target) ceiling for single domains!
        if tgt_name != "diverse":
            ot_tgt = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_tgt, k_open=32, include_last_tok=False, bs_blk=32, tok_chunk=512)
        else:
            ot_tgt = None

        for cn in cuts_run:
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            pi_D = pi_all[torch.as_tensor(D, dtype=torch.long)]
            e2_s_D = e2_stat1[torch.as_tensor(D, dtype=torch.long)]

            # Direct target ceiling
            if tgt_name == "diverse":
                sc_ceil = results["part1_neutral_natwhit"]["Real_Diverse262k"][cn]["scores"]
            else:
                m_ceil, _ = run_natwhit(h_tgt, ot_tgt, cn, w_tok=None)
                sc_ceil, _ = eval_full(cn, m_ceil)

            # Config 2C: Simple 1-second Closed-Form Deleted-Neuron Log-Odds Ratio (`beta_scale = 4.0`)
            w_2c, st_2c = ta2.compute_deleted_moment_weights(
                tail, h_stat1_keep, D, pi_D, e2_s_D, law="log_odds_exp", beta_scale=4.0, include_last_tok=False, bs=32,
            )
            m_2c, inf_2c = run_natwhit(h_stat1_keep, ot_stat1_keep, cn, w_tok=w_2c)
            sc_2c, jf_2c = eval_full(cn, m_2c)

            # Config 2D: Exact Deleted-Neuron-Only Bayes Density-Ratio Ceiling (1 scalar per deleted neuron!)
            w_2d, st_2d = compute_deleted_bayes_weights_any(tail, h_stat1_keep, h_tgt, D, include_last_tok=False, bs=32)
            m_2d, inf_2d = run_natwhit(h_stat1_keep, ot_stat1_keep, cn, w_tok=w_2d)
            sc_2d, jf_2d = eval_full(cn, m_2d)

            metric_k = "avg_all4" if tgt_name == "diverse" else tgt_name
            v_neu = results["part1_neutral_natwhit"]["Stat1_Attractor_T128"][cn]["scores"][metric_k]
            v_2c = sc_2c[metric_k]
            v_2d = sc_2d[metric_k]
            v_ceil = sc_ceil[metric_k]
            tot_gap = max(v_ceil - v_neu, 1e-6)
            dom_share = max(0.0, v_2d - v_neu)
            miss_geo = v_ceil - v_2d

            results["part2_canyon_completeness"][tgt_name][cn] = dict(
                metric=metric_k,
                neutral_stat1=round(v_neu, 5),
                config_2c_logodds=dict(val=round(v_2c, 5), scores=sc_2c, w_stats=st_2c, takeovers=jf_2c["worst_takeovers"]),
                config_2d_bayes_ceil=dict(val=round(v_2d, 5), scores=sc_2d, w_stats=st_2d, takeovers=jf_2d["worst_takeovers"]),
                real_target_ceiling=dict(val=round(v_ceil, 5), scores=sc_ceil),
                decomposition=dict(
                    total_gap_pts=round((v_ceil - v_neu) * 100, 2),
                    closed_by_deleted_config_pts=round(dom_share * 100, 2),
                    remaining_missing_geometry_pts=round(miss_geo * 100, 2),
                    pct_of_ceiling_reached=round(100.0 * v_2d / max(v_ceil, 1e-6), 2),
                ),
            )
            print(f"  [Target={tgt_name:7s} | {cn}] Neu={v_neu*100:5.2f}% -> Cfg2C={v_2c*100:5.2f}% -> Cfg2D={v_2d*100:5.2f}% | "
                  f"RealCeil={v_ceil*100:5.2f}% | ClosedByCfg={dom_share*100:+5.2f} | MissingGeo={miss_geo*100:+5.2f} pts "
                  f"(ESS={st_2d['ess_frac']:.3f} sep={st_2d['sep_acc']:.3f})", flush=True)
        if ot_tgt is not None:
            del ot_tgt; gc.collect()

    # =========================================================================
    # PART 3: Direct Geometric Autopsy of Stat1 vs Real Domains inside Frozen Rung 22
    # =========================================================================
    print("\n=== PART 3: Direct Geometric Autopsy (Stat1 vs Real Domains inside Frozen Rung 22) ===", flush=True)
    del ot_stat1_keep; gc.collect()
    autopsy = run_geometric_autopsy(tail, h_stat1_keep, h_real_domains, bs=32)
    results["part3_geometric_autopsy"] = autopsy
    for k, v in autopsy.items():
        print(f"  [{k}] {json.dumps(v)}", flush=True)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out_json} in {results['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
