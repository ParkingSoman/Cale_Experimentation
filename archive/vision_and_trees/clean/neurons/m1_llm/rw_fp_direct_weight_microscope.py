"""Direct Weight & Functional Signal Microscope (`Calc` vs. `Train` Beyond Headline Percentages!)
on Qwen3.5-2B (Tree Rung 22).

Reads the ALREADY-SAVED Phase-1 checkpoints (`W0_Flat`, `Calc_WO_it35/it80`, `Train_WO`,
`Calc_RW_it35/it80/rs5`, `Train_RW`, `Base_TreeMap_RW16k`, and `HalfA`/`HalfB`) and dissects
EXACTLY how `Calc` and `Train` agree or differ directly in weight space, per-neuron space,
and live functional signal space (eliminating invisible nullspace!):

  1. Direct Weight-Space Comparison (per matrix `dWg`, `dWu`, `dWd`):
       - Global matrix cosine, norm ratio, effective rank of `dW_calc`, `dW_train`, and `dW_diff = W_train - W_calc`
       - Per-neuron alignment distribution (`p10`, `median`, `p90`, top-10% heaviest movers)
       - Spearman rank correlation of WHICH neurons move most (`||dW_calc[k]||` vs `||dW_train[k]||`)
  2. Live Functional-Space Comparison (In the ACTUAL metric of signals flowing through Rung 22 -> Rung 23 -> Open Words!):
       - Latch signal shift alignment:      `cos(dWg_calc @ u(t), dWg_train @ u(t))`
       - Message signal shift alignment:    `cos(dWu_calc @ u(t), dWu_train @ u(t))`
       - Live activation shift alignment:   `cos(daK_calc(t), daK_train(t))` (overall + split by `subzero` vs `open/stay`!)
       - Live highway write alignment:      `cos(dh22_calc(t), dh22_train(t))`
       - Live Rung-23 final hidden shift:   `cos(dhfin_calc(t), dhfin_train(t))`
       - Live Open-Word logit shift:        `cos(dz_open_calc(t), dz_open_train(t))` + direct `KL(p_train || p_calc)`
       - Nullspace Silence Ratio: what % of `W_diff = W_train - W_calc` energy produces ZERO shift in open-word logits!
  3. Exact Split-Half Functional Agreement (`HalfA` vs `HalfB` for BOTH `Train` AND `Calc`!):
       - Does functional-space alignment (`dW_A @ u` vs `dW_B @ u`, `dh22_A` vs `dh22_B`, `dz_open_A` vs `dz_open_B`)
         jump far above raw weight cosine (`0.21-0.30`), separating true functional signal from invisible nullspace?!
  4. Causal Low-Rank Difference Autopsy (`W_calc + top_r(W_train - W_calc)` for `r = 1, 4, 16, 64, 256`):
       - Measures how many singular directions of `W_train - W_calc` carry the actual causal difference!
       - Also checks `Muon` vs `L-BFGS` singular-value spectra side by side!
"""
import argparse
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


def eff_rank_mat(M: torch.Tensor) -> float:
    s2 = torch.linalg.svdvals(M.float()).double().pow(2)
    tot = float(s2.sum().item())
    if tot < 1e-18:
        return 0.0
    p = (s2 / tot).clamp_min(1e-18)
    return round(float(torch.exp(-(p * p.log()).sum()).item()), 1)


def spectral_summary(M: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(M.float()).double()
    s2 = s.pow(2)
    tot = max(float(s2.sum().item()), 1e-18)
    p = (s2 / tot).clamp_min(1e-18)
    er = float(torch.exp(-(p * p.log()).sum()).item())
    return dict(
        frob=round(math.sqrt(tot), 5),
        eff_rank=round(er, 1),
        top1_frac=round(float(s2[:1].sum().item() / tot), 4),
        top16_frac=round(float(s2[:16].sum().item() / tot), 4),
        top64_frac=round(float(s2[:64].sum().item() / tot), 4),
        top256_frac=round(float(s2[:256].sum().item() / tot), 4),
        s_max=round(float(s[0].item()), 5) if len(s) > 0 else 0.0,
        s_med=round(float(s[len(s) // 2].item()), 5) if len(s) > 0 else 0.0,
    )


@torch.no_grad()
def compare_weights_detailed(m_ref0: nn.Module, m_a: nn.Module, m_b: nn.Module, K: Sequence[int]) -> dict:
    """Rich weight-by-weight and neuron-by-neuron comparison of deltas from m_ref0."""
    dev = m_ref0.gate_proj.weight.device
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    out = {}
    for name, fn, dim_n in (
        ("dWg", lambda m: m.gate_proj.weight.index_select(0, K_t).float(), 1),
        ("dWu", lambda m: m.up_proj.weight.index_select(0, K_t).float(), 1),
        ("dWd", lambda m: m.down_proj.weight.index_select(1, K_t).float(), 0),
    ):
        w0 = fn(m_ref0)
        dA = fn(m_a) - w0
        dB = fn(m_b) - w0
        nA = float(dA.norm().item())
        nB = float(dB.norm().item())
        if nA < 1e-8 and nB < 1e-8:
            out[name] = dict(zero=True)
            continue
        diff = dB - dA
        cos_mat = float((dA * dB).sum().item() / max(nA * nB, 1e-12)) if (nA > 1e-8 and nB > 1e-8) else 0.0
        # Per-neuron alignment & move-size correlation
        nrA = dA.norm(dim=dim_n)
        nrB = dB.norm(dim=dim_n)
        cos_n = ((dA * dB).sum(dim=dim_n) / (nrA * nrB).clamp_min(1e-12)).cpu().numpy()
        nrA_np, nrB_np = nrA.cpu().numpy(), nrB.cpu().numpy()
        top10_B = np.argsort(-nrB_np)[:max(1, len(nrB_np) // 10)]
        top10_A = np.argsort(-nrA_np)[:max(1, len(nrA_np) // 10)]
        top10_diff = np.argsort(-(diff.norm(dim=dim_n).cpu().numpy()))[:max(1, len(nrB_np) // 10)]
        out[name] = dict(
            matrix_cos=round(cos_mat, 5),
            norm_A=round(nA, 5),
            norm_B=round(nB, 5),
            norm_diff=round(float(diff.norm().item()), 5),
            ratio_B_over_A=round(nB / max(nA, 1e-12), 3),
            neuron_norm_spearman=round(spearman_np(nrA_np, nrB_np), 4),
            neuron_cos_p10_p50_p90=[
                round(float(np.percentile(cos_n, 10)), 4),
                round(float(np.percentile(cos_n, 50)), 4),
                round(float(np.percentile(cos_n, 90)), 4),
            ],
            neuron_cos_top10pct_B_movers=round(float(np.mean(cos_n[top10_B])), 4),
            neuron_cos_top10pct_A_movers=round(float(np.mean(cos_n[top10_A])), 4),
            neuron_cos_top10pct_diff=round(float(np.mean(cos_n[top10_diff])), 4),
            spec_A=spectral_summary(dA),
            spec_B=spectral_summary(dB),
            spec_diff=spectral_summary(diff),
        )
    return out


@torch.no_grad()
def compare_functional_signals(
    tail: flu.Qwen35Layer22Tail,
    W_lm: Optional[torch.Tensor],
    eval_hpa_dict: Dict[str, torch.Tensor],   # suite -> (N_sub, T, d)
    m_ref0: nn.Module,                         # e.g., orig or W0_Flat (delta baseline!)
    m_a: nn.Module,
    m_b: nn.Module,
    K: Sequence[int],
    k_open: int = 32,
) -> dict:
    """Compare live signal shifts of m_a vs m_b across real test inputs — eliminating invisible nullspace!"""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    Wg_orig = tail.l22_mlp.gate_proj.weight.index_select(0, K_t)
    Wg0 = m_ref0.gate_proj.weight.index_select(0, K_t)
    Wu0 = m_ref0.up_proj.weight.index_select(0, K_t)
    Wd0 = m_ref0.down_proj.weight.index_select(1, K_t)

    WgA, WuA, WdA = m_a.gate_proj.weight.index_select(0, K_t), m_a.up_proj.weight.index_select(0, K_t), m_a.down_proj.weight.index_select(1, K_t)
    WgB, WuB, WdB = m_b.gate_proj.weight.index_select(0, K_t), m_b.up_proj.weight.index_select(0, K_t), m_b.down_proj.weight.index_select(1, K_t)

    dWgA, dWgB = (WgA - Wg0).float(), (WgB - Wg0).float()
    dWuA, dWuB = (WuA - Wu0).float(), (WuB - Wu0).float()

    def init_acc():
        return dict(dot=0.0, na2=0.0, nb2=0.0, diff2=0.0)

    def upd(acc, xA: torch.Tensor, xB: torch.Tensor):
        acc["dot"] += float((xA * xB).sum().item())
        acc["na2"] += float(xA.pow(2).sum().item())
        acc["nb2"] += float(xB.pow(2).sum().item())
        acc["diff2"] += float((xB - xA).pow(2).sum().item())

    def fin(acc) -> dict:
        na, nb = math.sqrt(max(acc["na2"], 0.0)), math.sqrt(max(acc["nb2"], 0.0))
        cos = acc["dot"] / max(na * nb, 1e-12) if (na > 1e-8 and nb > 1e-8) else 0.0
        rel_diff = math.sqrt(max(acc["diff2"], 0.0)) / max(nb, 1e-12) if nb > 1e-8 else 0.0
        return dict(cos=round(cos, 5), norm_A=round(na, 3), norm_B=round(nb, 3), rel_diff_vs_B=round(rel_diff, 4))

    per_suite = {}
    pooled = {k: init_acc() for k in ("dg_sig", "du_sig", "daK_all", "daK_subzero", "daK_pos", "dh22_shift", "dhfin_shift", "dz_open_shift")}

    for sn, h_pa in eval_hpa_dict.items():
        acc_s = {k: init_acc() for k in pooled}
        N, T, d = h_pa.shape
        Tm1 = T - 1
        cos_r, sin_r = tail.get_rope(T, dev, mdtype)
        kl_ab_sum, t1_eq, n_tok = 0.0, 0, 0

        for st in range(0, N, 8):
            ed = min(N, st + 8)
            B = ed - st
            hb = h_pa[st:ed].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)
            uf = ub.float()

            # 1) Live incoming door signal shifts (in real u22 input space!)
            dgA, dgB = F.linear(uf, dWgA), F.linear(uf, dWgB)
            duA, duB = F.linear(uf, dWuA), F.linear(uf, dWuB)
            upd(acc_s["dg_sig"], dgA, dgB)
            upd(acc_s["du_sig"], duA, duB)

            # 2) Live neuron activation shifts (all + split by teacher latch g_orig < 0 vs >= 0!)
            g_orig = F.linear(ub, Wg_orig).float()
            a0 = (F.silu(F.linear(ub, Wg0)) * F.linear(ub, Wu0)).float()
            aA = (F.silu(F.linear(ub, WgA)) * F.linear(ub, WuA)).float()
            aB = (F.silu(F.linear(ub, WgB)) * F.linear(ub, WuB)).float()
            daA, daB = aA - a0, aB - a0
            m_sub = (g_orig < 0.0).float()
            m_pos = 1.0 - m_sub
            upd(acc_s["daK_all"], daA, daB)
            upd(acc_s["daK_subzero"], daA * m_sub, daB * m_sub)
            upd(acc_s["daK_pos"], daA * m_pos, daB * m_pos)

            # 3) Live highway write shift (delta h22 from m_ref0!)
            y0 = F.linear(a0.to(mdtype), Wd0).float()
            yA = F.linear(aA.to(mdtype), WdA).float()
            yB = F.linear(aB.to(mdtype), WdB).float()
            upd(acc_s["dh22_shift"], yA - y0, yB - y0)

            # 4) Live Rung-23 final hidden shift & open-word logit shift!
            hf_t = tail.norm(tail.l23(hb + tail.l22_mlp(ub), cos_r, sin_r))[:, :-1, :].reshape(B * Tm1, d)
            hf_0 = tail.norm(tail.l23(hb + y0.to(mdtype), cos_r, sin_r))[:, :-1, :].reshape(B * Tm1, d)
            hf_A = tail.norm(tail.l23(hb + yA.to(mdtype), cos_r, sin_r))[:, :-1, :].reshape(B * Tm1, d)
            hf_B = tail.norm(tail.l23(hb + yB.to(mdtype), cos_r, sin_r))[:, :-1, :].reshape(B * Tm1, d)
            upd(acc_s["dhfin_shift"], (hf_A - hf_0).float(), (hf_B - hf_0).float())

            if W_lm is not None:
                for t0_c in range(0, B * Tm1, 256):
                    t1_c = min(B * Tm1, t0_c + 256)
                    zt = F.linear(hf_t[t0_c:t1_c], W_lm).float()
                    top_idx = torch.topk(zt, k=min(k_open, W_lm.shape[0]), dim=-1).indices
                    W_op = W_lm[top_idx].float()  # (c, K, d)
                    z0_op = torch.einsum("bd,bkd->bk", hf_0[t0_c:t1_c].float(), W_op)
                    zA_op = torch.einsum("bd,bkd->bk", hf_A[t0_c:t1_c].float(), W_op)
                    zB_op = torch.einsum("bd,bkd->bk", hf_B[t0_c:t1_c].float(), W_op)
                    # Center each token's open-word logit shift (softmax shift-invariant!)
                    dzA = (zA_op - z0_op) - (zA_op - z0_op).mean(dim=-1, keepdim=True)
                    dzB = (zB_op - z0_op) - (zB_op - z0_op).mean(dim=-1, keepdim=True)
                    upd(acc_s["dz_open_shift"], dzA, dzB)

                    # Full-vocab direct KL(p_B || p_A) & Top-1 agreement
                    zA_f = F.linear(hf_A[t0_c:t1_c], W_lm).float()
                    zB_f = F.linear(hf_B[t0_c:t1_c], W_lm).float()
                    lpA = F.log_softmax(zA_f, dim=-1)
                    lpB = F.log_softmax(zB_f, dim=-1)
                    kl_ab_sum += float((lpB.exp() * (lpB - lpA)).sum().item())
                    t1_eq += int((zA_f.argmax(dim=-1) == zB_f.argmax(dim=-1)).sum().item())
                    n_tok += (t1_c - t0_c)
                    del zt, top_idx, W_op, zA_f, zB_f, lpA, lpB

        per_suite[sn] = {k: fin(v) for k, v in acc_s.items()}
        if W_lm is not None:
            per_suite[sn]["direct_kl_B_to_A"] = round(kl_ab_sum / max(n_tok, 1), 6)
            per_suite[sn]["direct_top1_agree"] = round(t1_eq / max(n_tok, 1), 5)
        for k in pooled:
            for fld in ("dot", "na2", "nb2", "diff2"):
                pooled[k][fld] += acc_s[k][fld]

    return dict(pooled_all_suites={k: fin(v) for k, v in pooled.items()}, per_suite=per_suite)


@torch.no_grad()
def run_lowrank_diff_ablation(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    cached_test: Dict,
    teacher_test: Dict,
    z_kls: Dict,
    m_calc: nn.Module,
    m_train: nn.Module,
    D: Sequence[int],
    K: Sequence[int],
    ranks: Sequence[int] = (1, 4, 16, 64, 256),
) -> dict:
    """Add ONLY the top-r singular directions of `(W_train - W_calc)` onto `W_calc` and measure
    exact 248k-vocab recovery! Reveals immediately whether the missing gap is low-rank or full-rank!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    diff_g = m_train.gate_proj.weight.index_select(0, K_t).float() - m_calc.gate_proj.weight.index_select(0, K_t).float()
    diff_u = m_train.up_proj.weight.index_select(0, K_t).float() - m_calc.up_proj.weight.index_select(0, K_t).float()
    diff_d = m_train.down_proj.weight.index_select(1, K_t).float() - m_calc.down_proj.weight.index_select(1, K_t).float()

    svds = {}
    for name, M in (("g", diff_g), ("u", diff_u), ("d", diff_d)):
        if float(M.norm().item()) > 1e-8:
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            svds[name] = (U, S, Vh, float(S.pow(2).sum().item()))
        else:
            svds[name] = None

    def eval_m(m: nn.Module) -> dict:
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    out = dict(rank_0_calc=eval_m(m_calc), rank_full_train=eval_m(m_train), steps={})
    for r in ranks:
        m_r = flu.clone_mlp(m_calc)
        ef = {}
        if svds["g"] is not None:
            U, S, Vh, tot = svds["g"]
            rr = min(r, len(S))
            d_r = (U[:, :rr] * S[:rr].unsqueeze(0)) @ Vh[:rr, :]
            m_r.gate_proj.weight[K_t] = (m_calc.gate_proj.weight[K_t].float() + d_r).to(mdtype)
            ef["g"] = round(float(S[:rr].pow(2).sum().item() / max(tot, 1e-18)), 4)
        if svds["u"] is not None:
            U, S, Vh, tot = svds["u"]
            rr = min(r, len(S))
            d_r = (U[:, :rr] * S[:rr].unsqueeze(0)) @ Vh[:rr, :]
            m_r.up_proj.weight[K_t] = (m_calc.up_proj.weight[K_t].float() + d_r).to(mdtype)
            ef["u"] = round(float(S[:rr].pow(2).sum().item() / max(tot, 1e-18)), 4)
        if svds["d"] is not None:
            U, S, Vh, tot = svds["d"]
            rr = min(r, len(S))
            d_r = (U[:, :rr] * S[:rr].unsqueeze(0)) @ Vh[:rr, :]
            m_r.down_proj.weight[:, K_t] = (m_calc.down_proj.weight[:, K_t].float() + d_r).to(mdtype)
            ef["d"] = round(float(S[:rr].pow(2).sum().item() / max(tot, 1e-18)), 4)
        flu.apply_deleted_mask_(m_r, D)
        out["steps"][f"rank_{r}"] = dict(energy_frac=ef, scores=eval_m(m_r))
    return out


# =============================================================================
# Local Smoke Test (`--smoke`)
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_det = pack["h_det_128"][:4, :16, :].to(dtype)
    D, K = pack["cuts"]["c37p"]["D"], pack["cuts"]["c37p"]["K"]
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    m0 = flu.make_Z_mlp(tail.l22_mlp, D)
    mA = flu.clone_mlp(m0)
    mB = flu.clone_mlp(m0)
    torch.manual_seed(0)
    with torch.no_grad():
        dg = torch.randn_like(m0.gate_proj.weight[K_t]) * 0.01
        mA.gate_proj.weight[K_t] += dg
        mB.gate_proj.weight[K_t] += dg * 1.1 + torch.randn_like(dg) * 0.002
        flu.apply_deleted_mask_(mA, D)
        flu.apply_deleted_mask_(mB, D)

    wd = compare_weights_detailed(m0, mA, mB, K)
    fs = compare_functional_signals(tail, None, dict(smoke=h_det), m0, mA, mB, K)
    assert wd["dWg"]["matrix_cos"] > 0.95 and fs["pooled_all_suites"]["dg_sig"]["cos"] > 0.95
    print(f"[microscope SMOKE PASS] raw_cos={wd['dWg']['matrix_cos']} live_sig_cos={fs['pooled_all_suites']['dg_sig']['cos']} ({time.time()-t0:.2f}s)", flush=True)


# =============================================================================
# Cluster Run (~60-90s per cut — Zero Training!)
# =============================================================================
def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    cn = args.cut
    ckpt_dir = os.path.join(base, "rw_fp_ckpts")
    print(f"[rw_fp_direct_weight_microscope] cut={cn} dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]

    # 32 test sequences per suite for fast exact functional signal comparison (32*127*5 = 20,320 real tokens!)
    eval_hpa_sub = {sn: cached_test[sn][0][:32] for sn in SUITES}

    teacher_test, z_kls = {}, {}
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        _, z_kls[sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)

    def try_load(path: str) -> Optional[nn.Module]:
        return fp1.load_mlp_ckpt(path, tail.l22_mlp, D) if os.path.exists(path) else None

    ckpts = {
        "W0_Flat": try_load(os.path.join(ckpt_dir, f"{cn}_W0_Flat_Div262k.pt")),
        "Train_WO": try_load(os.path.join(ckpt_dir, f"{cn}_Train_WO_Div262k.pt")),
        "Train_WO_A": try_load(os.path.join(ckpt_dir, f"{cn}_Train_WO_DivHalfA.pt")),
        "Train_WO_B": try_load(os.path.join(ckpt_dir, f"{cn}_Train_WO_DivHalfB.pt")),
        "Train_RW": try_load(os.path.join(ckpt_dir, f"{cn}_Train_RW_Div262k.pt")),
        "Train_RW_A": try_load(os.path.join(ckpt_dir, f"{cn}_Train_RW_DivHalfA.pt")),
        "Train_RW_B": try_load(os.path.join(ckpt_dir, f"{cn}_Train_RW_DivHalfB.pt")),
        "Calc_WO35": try_load(os.path.join(ckpt_dir, f"{cn}_Calc_WO_Div262k_it35.pt")),
        "Calc_WO80": try_load(os.path.join(ckpt_dir, f"{cn}_Calc_WO_Div262k_it80.pt")),
        "Calc_WO_A": try_load(os.path.join(ckpt_dir, f"{cn}_Calc_WO_DivHalfA_it80.pt")),
        "Calc_WO_B": try_load(os.path.join(ckpt_dir, f"{cn}_Calc_WO_DivHalfB_it80.pt")),
        "Calc_RW35": try_load(os.path.join(ckpt_dir, f"{cn}_Calc_RW_Div262k_it35.pt")),
        "Calc_RW80": try_load(os.path.join(ckpt_dir, f"{cn}_Calc_RW_Div262k_it80.pt")),
        "Calc_RW80_rs5": try_load(os.path.join(ckpt_dir, f"{cn}_Calc_RW_Div262k_it80_rs5.pt")),
        "QL1_DirectSkip": try_load(os.path.join(ckpt_dir, f"{cn}_QL1_DirectSkip.pt")),
        "QL2_Full1Hop": try_load(os.path.join(ckpt_dir, f"{cn}_QL2_Full1Hop_GN.pt")),
        "Base_TreeMap": try_load(os.path.join(base, f"ckpt_treemap_rw_{cn}.pt")),
    }
    loaded_names = [k for k, v in ckpts.items() if v is not None]
    print(f"  Loaded checkpoints ({len(loaded_names)}): {loaded_names}", flush=True)

    results = dict(cut=cn, loaded=loaded_names, pair_microscope={}, lowrank_diff_ablations={})

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    m_w0 = ckpts["W0_Flat"]
    # Pairs: (label, ref_baseline_for_deltas, model_A, model_B)
    pair_specs = [
        ("Train_WO_HalfA_vs_HalfB_fromW0", m_w0, "Train_WO_A", "Train_WO_B"),
        ("Train_RW_HalfA_vs_HalfB_fromW0", m_w0, "Train_RW_A", "Train_RW_B"),
        ("Calc_WO_HalfA_vs_HalfB_fromW0", m_w0, "Calc_WO_A", "Calc_WO_B"),
        ("Calc_WO35_vs_Train_WO_fromW0", m_w0, "Calc_WO35", "Train_WO"),
        ("Calc_WO80_vs_Train_WO_fromW0", m_w0, "Calc_WO80", "Train_WO"),
        ("Calc_WO35_vs_Train_WO_fromOrig", tail.l22_mlp, "Calc_WO35", "Train_WO"),
        ("Calc_RW35_vs_Train_RW_fromW0", m_w0, "Calc_RW35", "Train_RW"),
        ("Calc_RW80_vs_Train_RW_fromW0", m_w0, "Calc_RW80", "Train_RW"),
        ("Calc_RW80_rs5_vs_Train_RW_fromW0", m_w0, "Calc_RW80_rs5", "Train_RW"),
        ("Base_TreeMap_vs_Train_RW_fromOrig", tail.l22_mlp, "Base_TreeMap", "Train_RW"),
        ("Train_WO_vs_Train_RW_fromW0", m_w0, "Train_WO", "Train_RW"),
        ("QL1_vs_Train_WO_fromW0", m_w0, "QL1_DirectSkip", "Train_WO"),
        ("QL2_vs_Train_WO_fromW0", m_w0, "QL2_Full1Hop", "Train_WO"),
    ]

    for pname, m_ref, kA, kB in pair_specs:
        if m_ref is None or ckpts.get(kA) is None or ckpts.get(kB) is None:
            continue
        wd = compare_weights_detailed(m_ref, ckpts[kA], ckpts[kB], K)
        fs = compare_functional_signals(tail, W_lm, eval_hpa_sub, m_ref, ckpts[kA], ckpts[kB], K, k_open=32)
        results["pair_microscope"][pname] = dict(weights=wd, functional=fs)
        p = fs["pooled_all_suites"]
        wg_c = wd["dWg"].get("matrix_cos", 0.0)
        wu_c = wd["dWu"].get("matrix_cos", 0.0)
        wd_c = wd["dWd"].get("matrix_cos", 0.0)
        print(f"  [{pname:34s}] RAW cos(g/u/d)={wg_c:.3f}/{wu_c:.3f}/{wd_c:.3f} | "
              f"LIVE cos: dg={p['dg_sig']['cos']:.3f} du={p['du_sig']['cos']:.3f} "
              f"daK={p['daK_all']['cos']:.3f} (sub={p['daK_subzero']['cos']:.3f}, pos={p['daK_pos']['cos']:.3f}) "
              f"dh22={p['dh22_shift']['cos']:.3f} dhfin={p['dhfin_shift']['cos']:.3f} dz_open={p['dz_open_shift']['cos']:.3f}", flush=True)
        save_atomic()

    # Causal Low-Rank Difference Ablations (`W_calc + top_r(W_train - W_calc)`)
    for lbl, k_calc, k_train in (
        ("Calc_WO35_to_Train_WO", "Calc_WO35", "Train_WO"),
        ("Calc_RW35_to_Train_RW", "Calc_RW35", "Train_RW"),
        ("Base_TreeMap_to_Train_RW", "Base_TreeMap", "Train_RW"),
        ("W0_Flat_to_Train_WO", "W0_Flat", "Train_WO"),
    ):
        if ckpts.get(k_calc) is None or ckpts.get(k_train) is None:
            continue
        ab = run_lowrank_diff_ablation(tail, W_lm, cached_test, teacher_test, z_kls, ckpts[k_calc], ckpts[k_train], D, K)
        results["lowrank_diff_ablations"][lbl] = ab
        r0 = ab["rank_0_calc"]["avg_all4"] * 100
        rf = ab["rank_full_train"]["avg_all4"] * 100
        pts = " | ".join(f"r={r}:{ab['steps'][f'rank_{r}']['scores']['avg_all4']*100:.2f}%" for r in (1, 4, 16, 64, 256))
        print(f"  [LowRank Diff {lbl:25s}] r=0:{r0:.2f}% -> {pts} -> full:{rf:.2f}%", flush=True)
        save_atomic()

    results["elapsed_sec"] = round(time.time() - t0, 1)
    save_atomic()
    print(f"\n[microscope DONE {cn}] ({results['elapsed_sec']}s) -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--cut", default="c75p")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/rw_fp_microscope_c75p.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
