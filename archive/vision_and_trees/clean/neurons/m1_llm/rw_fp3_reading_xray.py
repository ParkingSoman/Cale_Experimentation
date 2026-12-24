"""Phase 3 First-Principles Lab: Two-Door Reading (`W_gate` Latch & `W_up` Message Door) X-Ray Autopsy
on Qwen3.5-2B (Tree Rung 22).

Dissects the exact gap between converged Write-Only training (`Train_WO_Div262k`) and converged
Full Cut-Rung training (`Train_RW_Div262k`) on the EXACT SAME 262,144-token input stream:

  1. Door-Level Causal Grafts (BOTH Raw & With Re-Matched Outgoing Wires `W_down` so ZERO mismatch!):
       - `Orig_Reads + Train_WO_Writes` (0% of reading gain)
       - `Gate_Only_Raw` & `Gate_Only_MatchedW` (Latch Door alone!)
       - `Up_Only_Raw`   & `Up_Only_MatchedW`   (Message Door alone!)
       - `Both_Doors` (`Train_RW_Div262k`: 100% of reading gain!)
  2. Exact Causal 4-Way Activation Split (Language-Model Counterpart to ResNet `s18_reading`!):
       Splits `a_k_tr(u) - a_k_orig(u)` by teacher Latch Door state `g0 = Wg0 @ u`:
         - `M_open`      : Latch was shut (`g0 < 0`) and opens wider (`gT > g0` & `gT > 0`)
         - `M_stay_up`   : Latch stayed open (`g0 >= 0, gT >= 0`), same sign, louder (`|aT| > |a0|`)
         - `M_stay_down` : Latch stayed open (`g0 >= 0, gT >= 0`), same sign, softer (`|aT| < |a0|`)
         - `M_stay_flip` : Latch stayed open (`g0 >= 0, gT >= 0`), SIGN FLIPPED (`aT * a0 < 0` via `W_up`!)
         - `M_close`     : Latch was open (`g0 >= 0`) and shuts (`gT < 0`)
         - `M_subzero`   : Both shut (`g0 < 0, gT < 0`, negative SiLU dip reshaping)
       Runs exact 248,320-word causal forward passes patching ONLY each mask individually (`open_only`,
       `stay_up_only`, `stay_down_only`, `stay_flip_only`, `close_only`, `subzero_only`, `open_plus_stay`,
       `all_tr`) using `Train_RW`'s matched outgoing wires!
  3. Neuron-by-Neuron Partner, Subspace & Twin-Absorption Audit:
       - Which surviving neurons `k` move most in Latch (`||dWg[k]||`) and Message (`||dWu[k]||`)?
         Correlates per-neuron move norm against 5 pure-circuit predictors:
           (a) Unclaimed deleted-twin co-firing energy (`sum_{d in D} G_{k,d}^2 / G_{k,k}`)
           (b) Write-compatible deleted-twin energy (`sum_{d in D} G_{k,d}^2 * max(cos(Wd_k, Wd_d), 0)`)
           (c) Pre-latch dead-space proximity (`E[g_k | a_d > 0, g_k < 0]` weighted by write match)
           (d) Deleted-sibling incoming-door similarity (`max_{d in D} cos(Wg_k, Wg_d)`, `cos(Wu_k, Wu_d)`)
           (e) Original neuron firing energy (`G_{k,k}` — tests weak-neuron takeover hypothesis!)
       - Non-trivial Subspace Concentration:
           * On `c2p` (`|D|=128 << 2048`): exact fraction of `dWg[k]` and `dWu[k]` inside `span(Wg[D])`,
             `span(Wu[D])`, and `span(Wg[D] U Wu[D])` vs random `128`-D null (`6.25%`!).
           * On ALL cuts (`c2p, c37p, c75p`): per-neuron projection of `dWg[k]` and `dWu[k]` onto
             neuron `k`'s OWN top-`m` deleted twins (`m = 1, 4, 16, 64`) ranked by co-firing `|G_{k,d}|`
             AND ranked by outgoing write match `|cos(Wd_k, Wd_d)|` vs `m` random deleted neurons!
  4. First-Principles Jacobian Scale & Conditioning Diagnostic:
       Measures exact gradient/curvature RMS of `W_gate`, `W_up`, and `W_down` at `W0_Flat` so we see
       quantitatively why un-preconditioned L-BFGS moved doors 3x-5x less than Muon!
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import fast_deleted_config_lab as fdc  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson_np(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


# =============================================================================
# 1. Exact Causal 4-Way Activation Split on Two-Door SwiGLU Neurons
# =============================================================================
@torch.no_grad()
def run_causal_activation_split(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    cached_test: Dict,
    teacher_test: Dict,
    z_kls: Dict,
    m_tr_rw: nn.Module,
    D: Sequence[int],
    K: Sequence[int],
) -> dict:
    """Patch `a_K` on ONLY each physical activation regime individually, keeping `m_tr_rw`'s
    matched outgoing wires `Wd_tr` fixed so there is ZERO write-mismatch bias!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    Wg0 = tail.l22_mlp.gate_proj.weight.index_select(0, K_t)
    Wu0 = tail.l22_mlp.up_proj.weight.index_select(0, K_t)
    WgT = m_tr_rw.gate_proj.weight.index_select(0, K_t)
    WuT = m_tr_rw.up_proj.weight.index_select(0, K_t)
    WdT = m_tr_rw.down_proj.weight.index_select(1, K_t)

    modes = (
        "orig_only",
        "open_only",
        "stay_up_only",
        "stay_down_only",
        "stay_flip_only",
        "close_only",
        "subzero_only",
        "stay_all_only",
        "open_plus_stay",
        "all_tr",
    )
    out_scores = {md: {} for md in modes}
    out_stats = {}

    for sn in SUITES:
        h_pa = cached_test[sn][0]
        tc = teacher_test[sn]
        kl_z = z_kls[sn]
        N, T, d = h_pa.shape
        Tm1 = T - 1
        cos, sin = tail.get_rope(T, dev, mdtype)

        kl_acc = {md: np.zeros(N, dtype=np.float64) for md in modes}
        e_tot = 0.0
        e_buckets = {b: 0.0 for b in ("open", "stay_up", "stay_down", "stay_flip", "close", "subzero")}
        c_buckets = {b: 0 for b in e_buckets}
        n_cells = 0

        for st in range(0, N, 16):
            ed = min(N, st + 16)
            B = ed - st
            hb = h_pa[st:ed].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)

            g0 = F.linear(ub, Wg0).float()
            u0 = F.linear(ub, Wu0).float()
            a0 = F.silu(g0) * u0

            gT = F.linear(ub, WgT).float()
            uT = F.linear(ub, WuT).float()
            aT = F.silu(gT) * uT
            da = aT - a0
            da2 = da.pow(2)

            # Disjoint partition of ALL (B, T, nK) cells by Latch Door state (g0, gT):
            m_open = (g0 < 0.0) & (gT >= 0.0)
            m_close = (g0 >= 0.0) & (gT < 0.0)
            m_subzero = (g0 < 0.0) & (gT < 0.0)
            m_stay = (g0 >= 0.0) & (gT >= 0.0)
            same_sign = (a0 * aT) >= 0.0
            m_stay_flip = m_stay & (~same_sign)
            m_stay_up = m_stay & same_sign & (aT.abs() >= a0.abs())
            m_stay_down = m_stay & same_sign & (aT.abs() < a0.abs())

            e_tot += float(da2.sum().item())
            n_cells += int(da.numel())
            for bname, mask in (
                ("open", m_open), ("stay_up", m_stay_up), ("stay_down", m_stay_down),
                ("stay_flip", m_stay_flip), ("close", m_close), ("subzero", m_subzero),
            ):
                e_buckets[bname] += float((da2 * mask.float()).sum().item())
                c_buckets[bname] += int(mask.sum().item())

            a_modes = dict(
                orig_only=a0,
                open_only=a0 + da * m_open.float(),
                stay_up_only=a0 + da * m_stay_up.float(),
                stay_down_only=a0 + da * m_stay_down.float(),
                stay_flip_only=a0 + da * m_stay_flip.float(),
                close_only=a0 + da * m_close.float(),
                subzero_only=a0 + da * m_subzero.float(),
                stay_all_only=a0 + da * m_stay.float(),
                open_plus_stay=a0 + da * (m_open | m_stay).float(),
                all_tr=aT,
            )

            nh = tc["neg_H_t"][st:ed].to(dev).reshape(B * Tm1)
            ew = tc["E_w_t"][st:ed].to(dev).reshape(B * Tm1, d)
            for md, a_cur in a_modes.items():
                h22 = hb + F.linear(a_cur.to(mdtype), WdT)
                hf = tail.norm(tail.l23(h22, cos, sin))[:, :-1, :].reshape(B * Tm1, d)
                kl_tok = torch.empty(B * Tm1, dtype=torch.float32, device=dev)
                for t0_c in range(0, B * Tm1, 512):
                    t1_c = min(B * Tm1, t0_c + 512)
                    hc = hf[t0_c:t1_c]
                    zs = F.linear(hc, W_lm).float()
                    kl_tok[t0_c:t1_c] = nh[t0_c:t1_c] + torch.logsumexp(zs, dim=-1) - (hc.float() * ew[t0_c:t1_c]).sum(dim=-1)
                kl_acc[md][st:ed] = kl_tok.view(B, Tm1).mean(dim=-1).cpu().numpy()

        for md in modes:
            rec = float(1.0 - kl_acc[md].mean() / max(float(kl_z.mean()), 1e-12))
            out_scores[md][sn] = round(rec, 5)
        out_stats[sn] = dict(
            energy_frac={b: round(v / max(e_tot, 1e-12), 4) for b, v in e_buckets.items()},
            cell_frac={b: round(v / max(n_cells, 1), 4) for b, v in c_buckets.items()},
        )

    return dict(
        causal_scores={md: flu.summarize_suite_scores(out_scores[md]) for md in modes},
        activation_stats=out_stats,
    )


# =============================================================================
# 2. Neuron-by-Neuron Partner, Subspace & Conditioning Autopsy
# =============================================================================
@torch.no_grad()
def run_neuron_partner_and_subspace_audit(
    tail: flu.Qwen35Layer22Tail,
    m_tr_rw: nn.Module,
    tr_hpa: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    n_seq_stats: int = 256,
) -> dict:
    """Measure WHICH surviving neurons move in W_gate & W_up, WHY they move, and what fraction
    of their movement sits inside their deleted twins' own incoming doors!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    nK, nD = len(K), len(D)
    d = tail.norm.weight.shape[0]

    Wg0_all = tail.l22_mlp.gate_proj.weight.detach().float()
    Wu0_all = tail.l22_mlp.up_proj.weight.detach().float()
    Wd0_all = tail.l22_mlp.down_proj.weight.detach().float()

    Wg0_K, Wg0_D = Wg0_all.index_select(0, K_t), Wg0_all.index_select(0, D_t)
    Wu0_K, Wu0_D = Wu0_all.index_select(0, K_t), Wu0_all.index_select(0, D_t)
    Wd0_K, Wd0_D = Wd0_all.index_select(1, K_t), Wd0_all.index_select(1, D_t)

    dWg = m_tr_rw.gate_proj.weight.index_select(0, K_t).detach().float() - Wg0_K  # (nK, d)
    dWu = m_tr_rw.up_proj.weight.index_select(0, K_t).detach().float() - Wu0_K    # (nK, d)
    dWd = m_tr_rw.down_proj.weight.index_select(1, K_t).detach().float() - Wd0_K  # (d, nK)

    n_dg = dWg.norm(dim=1).cpu().numpy()
    n_du = dWu.norm(dim=1).cpu().numpy()
    n_dd = dWd.norm(dim=0).cpu().numpy()

    # 1) Compute co-firing Gram G and pre-latch dead-space proximity on stratified subset of tr_hpa
    pick = torch.linspace(0, len(tr_hpa) - 1, min(n_seq_stats, len(tr_hpa)), dtype=torch.long)
    G = flu.compute_raw_gram_fast(tail, tr_hpa[pick], bs=32).float()  # (M, M)
    G_KD = G.index_select(0, K_t).index_select(1, D_t)  # (nK, nD)
    G_KK_diag = G.diagonal().index_select(0, K_t).clamp_min(1e-8)
    G_DD_diag = G.diagonal().index_select(0, D_t).clamp_min(1e-8)
    R_KD = G_KD / (G_KK_diag.sqrt().unsqueeze(1) * G_DD_diag.sqrt().unsqueeze(0))  # co-firing cosine!

    # Outgoing write cosine & incoming door cosines between surviving K and deleted D
    cos_Wd = F.normalize(Wd0_K, dim=0).T @ F.normalize(Wd0_D, dim=0)  # (nK, nD)
    cos_Wg = F.normalize(Wg0_K, dim=1) @ F.normalize(Wg0_D, dim=1).T  # (nK, nD)
    cos_Wu = F.normalize(Wu0_K, dim=1) @ F.normalize(Wu0_D, dim=1).T  # (nK, nD)

    # Pre-latch dead-space proximity: E[ exp(-(-g_k)_+) * |a_d| * 1[g_k < 0] ]
    prox_KD = torch.zeros((nK, nD), dtype=torch.float32, device=dev)
    n_tok = 0
    for i in range(0, len(pick), 16):
        hb = tr_hpa[pick[i:i + 16]].to(device=dev, dtype=mdtype)
        u = tail.l22_post_attn_ln(hb)
        gK = F.linear(u, Wg0_K.to(mdtype)).float().reshape(-1, nK)
        aD = (F.silu(F.linear(u, Wg0_D.to(mdtype))) * F.linear(u, Wu0_D.to(mdtype))).float().abs().reshape(-1, nD)
        # Near-threshold shut latch weight: 1[gK < 0] * exp(gK) in (0, 1]
        near_shut = (gK < 0.0).float() * torch.exp(gK.clamp(-10.0, 0.0))
        prox_KD.add_(near_shut.T @ aD)
        n_tok += gK.shape[0]
    prox_KD.div_(max(n_tok, 1))

    # Per-neuron predictors of movement magnitude
    pred_cofire_e = (G_KD.pow(2).sum(dim=1) / G_KK_diag).cpu().numpy()
    pred_cofire_max = R_KD.abs().max(dim=1).values.cpu().numpy()
    pred_write_twin = (R_KD.pow(2) * cos_Wd.abs()).sum(dim=1).cpu().numpy()
    pred_dead_prox = (prox_KD * cos_Wd.clamp_min(0.0)).sum(dim=1).cpu().numpy()
    pred_door_sim = (cos_Wg.clamp_min(0.0) * cos_Wu.abs()).max(dim=1).values.cpu().numpy()
    pred_orig_e = G_KK_diag.cpu().numpy()

    predictors = dict(
        unclaimed_cofire_energy=pred_cofire_e,
        max_cofire_twin=pred_cofire_max,
        write_compat_cofire=pred_write_twin,
        dead_space_prox_x_write=pred_dead_prox,
        incoming_door_twin_sim=pred_door_sim,
        orig_neuron_energy=pred_orig_e,
        dWd_move_norm=n_dd,
    )
    move_corr = {}
    for target_name, arr in (("dWg_norm", n_dg), ("dWu_norm", n_du), ("dWd_norm", n_dd)):
        move_corr[target_name] = {
            pname: dict(spearman=round(spearman_np(arr, pval), 4), pearson=round(pearson_np(arr, pval), 4))
            for pname, pval in predictors.items()
        }

    # 2) Global deleted subspace concentration (meaningful when nD < d, e.g., c2p nD=128 vs d=2048!)
    subspace_global = {}
    if nD < d:
        for bname, mat in (
            ("Wg_D", Wg0_D),
            ("Wu_D", Wu0_D),
            ("Wg_D_union_Wu_D", torch.cat([Wg0_D, Wu0_D], dim=0)),
        ):
            Q, _ = torch.linalg.qr(mat.T)  # (d, r)
            r = Q.shape[1]
            fg = float((dWg @ Q).pow(2).sum().item() / max(dWg.pow(2).sum().item(), 1e-12))
            fu = float((dWu @ Q).pow(2).sum().item() / max(dWu.pow(2).sum().item(), 1e-12))
            subspace_global[bname] = dict(
                dim=int(r), random_null=round(r / float(d), 4),
                dWg_frac=round(fg, 4), dWg_enrichment=round(fg / (r / float(d)), 2),
                dWu_frac=round(fu, 4), dWu_enrichment=round(fu / (r / float(d)), 2),
            )

    # 3) Per-neuron top-m twin door projection (works on ALL cuts including c37p/c75p!)
    # Sample 256 most-moving surviving neurons + 256 uniform surviving neurons
    top_movers = np.argsort(-(n_dg + n_du))[:min(256, nK)]
    per_neuron_twin_proj = {}
    rng = np.random.default_rng(0)
    for rank_name, score_mat in (
        ("by_cofire_R", R_KD.abs()),
        ("by_write_cos", cos_Wd.abs()),
        ("by_cofire_x_write", R_KD.abs() * cos_Wd.abs()),
    ):
        rk = {}
        for m in (1, 4, 16, 64):
            if m >= nD:
                continue
            f_g_same, f_u_same, f_g_cross, f_u_cross, f_g_rand, f_u_rand = [], [], [], [], [], []
            top_idx = torch.topk(score_mat, k=m, dim=1).indices  # (nK, m)
            for k_i in top_movers:
                idx_m = top_idx[k_i]
                rnd_m = torch.as_tensor(rng.choice(nD, size=m, replace=False), dtype=torch.long, device=dev)
                vg = dWg[k_i]
                vu = dWu[k_i]
                ng2 = float(vg.pow(2).sum().item())
                nu2 = float(vu.pow(2).sum().item())
                if ng2 < 1e-12 or nu2 < 1e-12:
                    continue
                Qg, _ = torch.linalg.qr(Wg0_D.index_select(0, idx_m).T)
                Qu, _ = torch.linalg.qr(Wu0_D.index_select(0, idx_m).T)
                Qgr, _ = torch.linalg.qr(Wg0_D.index_select(0, rnd_m).T)
                Qur, _ = torch.linalg.qr(Wu0_D.index_select(0, rnd_m).T)
                f_g_same.append(float((vg @ Qg).pow(2).sum().item() / ng2))
                f_u_same.append(float((vu @ Qu).pow(2).sum().item() / nu2))
                f_g_cross.append(float((vg @ Qu).pow(2).sum().item() / ng2))
                f_u_cross.append(float((vu @ Qg).pow(2).sum().item() / nu2))
                f_g_rand.append(float((vg @ Qgr).pow(2).sum().item() / ng2))
                f_u_rand.append(float((vu @ Qur).pow(2).sum().item() / nu2))
            rk[f"top_{m}"] = dict(
                dWg_in_twin_Wg=round(float(np.mean(f_g_same)), 4),
                dWg_in_twin_Wu=round(float(np.mean(f_g_cross)), 4),
                dWg_in_rand_Wg=round(float(np.mean(f_g_rand)), 4),
                dWu_in_twin_Wu=round(float(np.mean(f_u_same)), 4),
                dWu_in_twin_Wg=round(float(np.mean(f_u_cross)), 4),
                dWu_in_rand_Wu=round(float(np.mean(f_u_rand)), 4),
            )
        per_neuron_twin_proj[rank_name] = rk

    # 4) Self-direction vs orthogonal direction of dWg[k] and dWu[k] (is neuron k mostly scaling itself or rotating?)
    cos_self_g = F.cosine_similarity(dWg, Wg0_K, dim=1).cpu().numpy()
    cos_self_u = F.cosine_similarity(dWu, Wu0_K, dim=1).cpu().numpy()
    cos_cross_gu = F.cosine_similarity(dWg, Wu0_K, dim=1).cpu().numpy()
    cos_cross_ug = F.cosine_similarity(dWu, Wg0_K, dim=1).cpu().numpy()
    # Effective rank of dWg, dWu, dWd matrices (are they low-rank or full-rank?)
    sv_g = torch.linalg.svdvals(dWg).double().pow(2)
    sv_u = torch.linalg.svdvals(dWu).double().pow(2)
    sv_d = torch.linalg.svdvals(dWd).double().pow(2)

    def eff_rank_fn(s2):
        p = (s2 / s2.sum().clamp_min(1e-18)).clamp_min(1e-18)
        return round(float(torch.exp(-(p * p.log()).sum()).item()), 1)

    matrix_geometry = dict(
        dWg_eff_rank=eff_rank_fn(sv_g),
        dWu_eff_rank=eff_rank_fn(sv_u),
        dWd_eff_rank=eff_rank_fn(sv_d),
        cos_dWg_vs_own_Wg_med=round(float(np.median(cos_self_g)), 4),
        cos_dWu_vs_own_Wu_med=round(float(np.median(cos_self_u)), 4),
        cos_dWg_vs_own_Wu_med=round(float(np.median(cos_cross_gu)), 4),
        cos_dWu_vs_own_Wg_med=round(float(np.median(cos_cross_ug)), 4),
        dWg_norm_p50_p90_max=[round(float(np.percentile(n_dg, 50)), 4), round(float(np.percentile(n_dg, 90)), 4), round(float(n_dg.max()), 4)],
        dWu_norm_p50_p90_max=[round(float(np.percentile(n_du, 50)), 4), round(float(np.percentile(n_du, 90)), 4), round(float(n_du.max()), 4)],
    )

    return dict(
        move_correlations=move_corr,
        subspace_global=subspace_global,
        per_neuron_twin_proj=per_neuron_twin_proj,
        matrix_geometry=matrix_geometry,
    )


# =============================================================================
# 3. Gradient / Curvature Scale Audit (`dWg` vs `dWu` vs `dWd` at W0_Flat)
# =============================================================================
def audit_door_gradient_scales(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    mlp_w0: nn.Module,
    tr_hpa: torch.Tensor,
    ot_cache: Dict,
    K: Sequence[int],
    n_seqs: int = 64,
) -> dict:
    """Measure exact per-entry gradient RMS for W_gate, W_up, and W_down at W0_Flat!"""
    torch.set_grad_enabled(True)
    dev = tail_f.norm.weight.device
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    N_use = min(n_seqs, len(tr_hpa))
    _, T, d = tr_hpa.shape
    inc_last = bool(ot_cache["include_last_tok"])
    T_use = T if inc_last else (T - 1)
    k_use = int(ot_cache["k_open"])
    cos, sin = tail_f.get_rope(T, dev, torch.float32)

    Wg = mlp_w0.gate_proj.weight.index_select(0, K_t).detach().float().clone().requires_grad_(True)
    Wu = mlp_w0.up_proj.weight.index_select(0, K_t).detach().float().clone().requires_grad_(True)
    Wd = mlp_w0.down_proj.weight.index_select(1, K_t).detach().float().clone().requires_grad_(True)

    for st in range(0, N_use, 16):
        ed = min(N_use, st + 16)
        B = ed - st
        hb = tr_hpa[st:ed].to(device=dev, dtype=torch.float32)
        ub = tail_f.l22_post_attn_ln(hb)
        aK = F.silu(F.linear(ub, Wg)) * F.linear(ub, Wu)
        h22 = hb + F.linear(aK, Wd)
        ys = tail_f.norm(tail_f.l23(h22, cos, sin))
        if not inc_last:
            ys = ys[:, :-1, :]
        ys_f = ys.reshape(B * T_use, d)
        ti = ot_cache["top_idx"][st:ed].reshape(B * T_use, k_use)
        tp = ot_cache["top_p"][st:ed].reshape(B * T_use, k_use)
        pt = ot_cache["p_tail"][st:ed].reshape(B * T_use, 1)
        wt = ot_cache["w_tail"][st:ed].reshape(B * T_use, d)
        zo = ot_cache["z_tail_off"][st:ed].reshape(B * T_use, 1)
        loss_b = torch.zeros((), device=dev, dtype=torch.float32)
        for t0_c in range(0, B * T_use, 512):
            t1_c = min(B * T_use, t0_c + 512)
            hc = ys_f[t0_c:t1_c]
            ib = ti[t0_c:t1_c].to(device=dev, dtype=torch.long)
            W_op = W_lm_f32[ib]
            z_op = torch.einsum("bd,bkd->bk", hc, W_op)
            z_tl = (hc * wt[t0_c:t1_c].to(device=dev, dtype=torch.float32)).sum(dim=-1, keepdim=True) + zo[t0_c:t1_c].to(device=dev, dtype=torch.float32)
            lp = F.log_softmax(torch.cat([z_op, z_tl], dim=-1), dim=-1)
            p_all = torch.cat([tp[t0_c:t1_c].to(device=dev, dtype=torch.float32), pt[t0_c:t1_c].to(device=dev, dtype=torch.float32)], dim=-1)
            p_all = p_all / p_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            loss_b = loss_b + (p_all * (p_all.clamp_min(1e-12).log() - lp)).sum() / float(N_use * T_use)
        loss_b.backward()

    gg = float(Wg.grad.pow(2).mean().sqrt().item())
    gu = float(Wu.grad.pow(2).mean().sqrt().item())
    gd = float(Wd.grad.pow(2).mean().sqrt().item())
    return dict(
        grad_rms_Wg=round(gg, 8), grad_rms_Wu=round(gu, 8), grad_rms_Wd=round(gd, 8),
        ratio_Wd_over_Wg=round(gd / max(gg, 1e-12), 2),
        ratio_Wd_over_Wu=round(gd / max(gu, 1e-12), 2),
        weight_rms_Wg=round(float(Wg.detach().pow(2).mean().sqrt().item()), 6),
        weight_rms_Wu=round(float(Wu.detach().pow(2).mean().sqrt().item()), 6),
        weight_rms_Wd=round(float(Wd.detach().pow(2).mean().sqrt().item()), 6),
    )


# =============================================================================
# 4. Local Smoke Test (`--smoke`)
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_det = pack["h_det_128"][:6, :16, :].to(dtype)
    D, K = pack["cuts"]["c2p"]["D"], pack["cuts"]["c2p"]["K"]
    d = tail.norm.weight.shape[0]

    # Create synthetic slightly perturbed m_tr_rw on c2p (nD=128 < 2048 so global subspace path runs!)
    m_tr = flu.make_Z_mlp(tail.l22_mlp, D)
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    with torch.no_grad():
        # Inject synthetic twin-aligned move into gate & up
        WgD = tail.l22_mlp.gate_proj.weight.index_select(0, D_t)
        WuD = tail.l22_mlp.up_proj.weight.index_select(0, D_t)
        m_tr.gate_proj.weight[K_t[:len(D)]] += 0.05 * WgD
        m_tr.up_proj.weight[K_t[:len(D)]] += 0.05 * WuD
        flu.apply_deleted_mask_(m_tr, D)

    audit = run_neuron_partner_and_subspace_audit(tail, m_tr, h_det, D, K, n_seq_stats=6)
    assert audit["subspace_global"]["Wg_D"]["dWg_frac"] > 0.99, f"Subspace check failed: {audit['subspace_global']}"

    torch.manual_seed(0)
    W_lm_dummy = torch.randn((256, d), device=dev, dtype=torch.float32) * 0.05
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    ot = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_dummy, h_det, k_open=32, include_last_tok=False, bs_blk=3, tok_chunk=64)
    gs = audit_door_gradient_scales(tail_f, W_lm_dummy, m_tr, h_det, ot, K, n_seqs=6)
    print(f"[rw_fp3 SMOKE PASS] synthetic Wg_D_frac={audit['subspace_global']['Wg_D']['dWg_frac']} "
          f"grad_ratio Wd/Wg={gs['ratio_Wd_over_Wg']} Wd/Wu={gs['ratio_Wd_over_Wu']} ({time.time()-t0:.2f}s)", flush=True)


# =============================================================================
# 5. Cluster Execution (Dissects Phase-1 Checkpoints Directly!)
# =============================================================================
def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    cn = args.cut
    ckpt_dir = os.path.join(base, "rw_fp_ckpts")
    print(f"[rw_fp3_reading_xray] cut={cn} dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    teacher_test, z_kls = {}, {}
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        _, z_kls[sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)

    def eval_rec(m: nn.Module) -> dict:
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    m_w0 = fp1.load_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_W0_Flat_Div262k.pt"), tail.l22_mlp, D)
    m_tr_wo = fp1.load_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_Train_WO_Div262k.pt"), tail.l22_mlp, D)
    m_tr_rw = fp1.load_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_Train_RW_Div262k.pt"), tail.l22_mlp, D)

    results = dict(cut=cn, nD=len(D), nK=len(K), door_grafts={}, causal_activation_split={}, partner_and_subspace={}, grad_scales={})

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    # 1) Causal 4-way activation split on m_tr_rw (with m_tr_rw's matched Wd!)
    print("  [1/4] Running exact 4-way causal activation split (open / stay_up / stay_down / stay_flip / close)...", flush=True)
    results["causal_activation_split"] = run_causal_activation_split(tail, W_lm, cached_test, teacher_test, z_kls, m_tr_rw, D, K)
    for md, sc in results["causal_activation_split"]["causal_scores"].items():
        print(f"    [{md:16s}] A4={sc['avg_all4']*100:.2f}% A5={sc['avg_all5']*100:.2f}% Wr={sc['weird_stress']*100:.2f}%", flush=True)
    save_atomic()

    # Load Diverse-262k for matched-W door grafts, partner audit & gradient scale audit
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    tr_hpa = div_raw["tr_hpa"].clone()
    del div_raw
    gc.collect()

    # 2) Neuron-by-neuron partner & subspace audit
    print("  [2/4] Running neuron-by-neuron partner & twin-subspace audit...", flush=True)
    results["partner_and_subspace"] = run_neuron_partner_and_subspace_audit(tail, m_tr_rw, tr_hpa, D, K, n_seq_stats=256)
    print(f"    Matrix geometry: {results['partner_and_subspace']['matrix_geometry']}", flush=True)
    save_atomic()

    # 3) Door-Level Causal Grafts (Raw AND Matched-W via fast Open+Tail L-BFGS write-only!)
    print("  [3/4] Running Latch-Only vs Message-Only causal grafts (both Raw & Re-Matched W_down)...", flush=True)
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()
    ot_div = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, tr_hpa, k_open=args.k_open, include_last_tok=False, bs_blk=16, tok_chunk=512)

    results["door_grafts"]["OrigReads_TrainWO"] = eval_rec(m_tr_wo)
    results["door_grafts"]["BothDoors_TrainRW"] = eval_rec(m_tr_rw)

    for gname, use_gate, use_up in (
        ("GateOnly", True, False),
        ("UpOnly", False, True),
    ):
        # Raw graft (pasted onto Train_RW's down_proj)
        m_raw = flu.clone_mlp(m_tr_rw)
        with torch.no_grad():
            if not use_gate:
                m_raw.gate_proj.weight[K_t] = tail.l22_mlp.gate_proj.weight[K_t]
            if not use_up:
                m_raw.up_proj.weight[K_t] = tail.l22_mlp.up_proj.weight[K_t]
            flu.apply_deleted_mask_(m_raw, D)
        sc_raw = eval_rec(m_raw)
        results["door_grafts"][f"{gname}_Raw"] = sc_raw

        # Matched-W graft (re-solve W_down cleanly on exact same Diverse262k stream!)
        m_mat, inf_mat = fp1.solve_open_tail_lbfgs_fp32(
            tail_f, W_lm_f32, m_raw, tr_hpa, ot_div, D, K, scope="write_only", max_iter=60, bs=32, tok_chunk=512,
        )
        sc_mat = eval_rec(m_mat)
        results["door_grafts"][f"{gname}_MatchedW"] = sc_mat
        print(f"    [{gname:10s}] Raw A4={sc_raw['avg_all4']*100:.2f}% | MatchedW A4={sc_mat['avg_all4']*100:.2f}% ({inf_mat['sec']:.1f}s)", flush=True)
        del m_raw, m_mat
        save_atomic()

    # 4) Gradient/Curvature scale audit at W0_Flat
    print("  [4/5] Auditing exact per-entry gradient RMS across W_gate, W_up, W_down...", flush=True)
    results["grad_scales"] = audit_door_gradient_scales(tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, K, n_seqs=64)
    print(f"    Grad RMS scales: {results['grad_scales']}", flush=True)

    # 5) Cross-Half Signal-vs-Noise Singular-Spectrum Audit (Half A vs Half B — zero pooling bias!)
    print("  [5/5] Auditing Cross-Half Signal vs Noise Spectrum on Train_RW & Train_WO...", flush=True)
    cross_spec = {}
    for label, tagA, tagB, m_ref in (
        ("Train_RW_vs_orig", f"{cn}_Train_RW_DivHalfA.pt", f"{cn}_Train_RW_DivHalfB.pt", tail.l22_mlp),
        ("Train_WO_vs_w0", f"{cn}_Train_WO_DivHalfA.pt", f"{cn}_Train_WO_DivHalfB.pt", m_w0),
    ):
        pA, pB = os.path.join(ckpt_dir, tagA), os.path.join(ckpt_dir, tagB)
        if not (os.path.exists(pA) and os.path.exists(pB)):
            continue
        mA = fp1.load_mlp_ckpt(pA, tail.l22_mlp, D)
        mB = fp1.load_mlp_ckpt(pB, tail.l22_mlp, D)
        cs_entry = {}
        with torch.no_grad():
            for wname, fn in (
                ("dWg", lambda m: m.gate_proj.weight.index_select(0, K_t).float()),
                ("dWu", lambda m: m.up_proj.weight.index_select(0, K_t).float()),
                ("dWd", lambda m: m.down_proj.weight.index_select(1, K_t).float()),
            ):
                dA = fn(mA) - fn(m_ref)
                dB = fn(mB) - fn(m_ref)
                nA, nB = float(dA.norm().item()), float(dB.norm().item())
                if nA < 1e-8 or nB < 1e-8:
                    continue
                U, S, Vh = torch.linalg.svd(dA, full_matrices=False)
                # Strictly cross-half: project dB onto Half A's top-r singular directions!
                # Also measure per-row cosine on top-10% biggest-moving neurons vs median!
                B_proj = U.T @ dB @ Vh.T  # diagonal entries = <u_i v_i^T, dB>
                diag_ab = B_proj.diagonal()
                raw_cos = float((dA * dB).sum().item() / (nA * nB))
                ranks = {}
                for r in (1, 4, 16, 64, 256):
                    rr = min(r, len(S))
                    # Correlation of dA_r (top-r SVD of dA) with dB
                    num = float((S[:rr] * diag_ab[:rr]).sum().item())
                    dA_r_n = float(S[:rr].norm().item())
                    # Also top-r of dA vs projection of dB into span(U_r, V_r)
                    dB_r = U[:, :rr] @ (U[:, :rr].T @ dB @ Vh[:rr, :].T) @ Vh[:rr, :]
                    dA_r = (U[:, :rr] * S[:rr].unsqueeze(0)) @ Vh[:rr, :]
                    cos_topr_sub = float((dA_r * dB_r).sum().item() / max(float(dA_r.norm().item()) * float(dB_r.norm().item()), 1e-12))
                    ranks[f"top_{rr}"] = dict(
                        energy_frac_A=round(float(S[:rr].pow(2).sum().item() / max(S.pow(2).sum().item(), 1e-12)), 4),
                        cross_half_cos_in_topr=round(cos_topr_sub, 4),
                        cross_align_fullB=round(num / max(dA_r_n * nB, 1e-12), 4),
                    )
                # Neuron-level agreement: top-10% largest movers vs all neurons!
                dim_n = 1 if wname in ("dWg", "dWu") else 0
                nr_A = dA.norm(dim=dim_n)
                nr_B = dB.norm(dim=dim_n)
                dot_n = (dA * dB).sum(dim=dim_n)
                cos_n = (dot_n / (nr_A * nr_B).clamp_min(1e-12)).cpu().numpy()
                top10_idx = torch.topk(nr_A, k=max(1, len(nr_A) // 10)).indices.cpu().numpy()
                cs_entry[wname] = dict(
                    raw_matrix_cos=round(raw_cos, 4),
                    neuron_cos_med=round(float(np.median(cos_n)), 4),
                    neuron_cos_top10pct_movers=round(float(np.mean(cos_n[top10_idx])), 4),
                    neuron_norm_spearman_AB=round(spearman_np(nr_A.cpu().numpy(), nr_B.cpu().numpy()), 4),
                    top_ranks=ranks,
                )
        cross_spec[label] = cs_entry
        print(f"    [{label}] {json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'top_ranks'} for k, v in cs_entry.items()})}", flush=True)
    results["cross_half_spectrum"] = cross_spec

    results["elapsed_sec"] = round(time.time() - t0, 1)
    save_atomic()
    print(f"\n[rw_fp3 DONE {cn}] ({results['elapsed_sec']}s) -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--cut", default="c37p")
    ap.add_argument("--k_open", type=int, default=32)
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/rw_fp3_c37p.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
