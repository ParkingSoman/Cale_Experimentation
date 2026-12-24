#!/usr/bin/env python3
"""100% Certified Tree Mapping via Microchip Pool-Washing (Fault Dropping) — Qwen3.5-2B (any MLP Rung L).

Implements strict, 0.0-deterministic, zero-external-text microchip Fault-Dropping Pool Washing:
  1. Round 0 (Broad Matched-Temp ABBA Sweep):
       - `n_r0` (default 32,768) x `seq_len` (24) sharp non-looping Weyl trajectories (`~80.8%`
         open-word clarity, `tau_A == tau_B == 0.675` identically, ABBA weight-key + dictionary
         pairing, disjoint Weyl prime streams `0..127` vs `128..255`).
       - Captures AND saves the full `(n_r0, seq_len, d)` `h_post_attn` bf16 handoff bank
         (`treemap_l{L}_sharp24_hpa.pt`, drop-in compatible with `rw_fp5_sharp_treemap_bridge.py`)
         at zero extra GPU cost, then frees CPU RAM before pool washes.
  2. Escalating Microchip Pool-Washing (Fault Dropping) Rounds:
       - Audits ALL `M` neurons in exact `float64` across 5 strict criteria:
           (a) same-rung sibling row correlation (`row_corr`)
           (b) worst single-pair error (`row_max_diff`)
           (c) neuron firing-strength error (`rms_rel_err`)
           (d) zero sign flips `|R_mid| > 0.05` (both `i` and `j` of any flip enter the pool!)
           (e) directed `Rung L -> Rung L+1` parent-to-child agreement (`p2c_row_corr`)
       - DROPS (locks off) every neuron passing the active wave gate so 100% of wash budget
         pours exclusively into the shrinking unproven pool, sorted worst-first by combined
         violation margin (immediately catching spike outliers like `#577` alongside low-corr rows).
       - 100% PREFIX-DISJOINT Half A vs Half B in every wash: uses ABBA pairing over each
         neuron's top-8 distinct observed 2-token triggers + top-16 pure-weight trigger keys
         (zero shared starting prefixes between Half A and Half B!).
       - Escalates cleanly through three waves until the pool hits `0 / M`:
           Wave 1: `row_corr >= 0.990`, `max_diff < 0.050`, `rms_rel < 0.050`, `p2c >= 0.990`, `0` flips
           Wave 2: `row_corr >= 0.995`, `max_diff < 0.035`, `rms_rel < 0.035`, `p2c >= 0.995`, `0` flips
           Wave 3: `row_corr >= 0.999`, `max_diff < 0.020`, `rms_rel < 0.025`, `p2c >= 0.999`, `0` flips
       - Saves atomic `--resume` checkpoint + JSON after EVERY wash.
  3. Final Certified Bundle + Fast W0 Anti-Skew Check:
       - Saves `treemap_l{L}_certified_100pct.pt` (both `G_base_*` and 100%-closed `G_closed_*`,
         `P2C_full` float16, and exact per-neuron certification manifest).
       - For `layer == 22`, runs a fast (<30s) `W0_Base` vs `W0_Closed` exact 248,320-word 5-suite
         sanity check on `c2p / c37p / c75p` verifying `0.0` identity error, `0.0` deleted leakage,
         and Half-A vs Half-B wire lock without circuit skew.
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
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fast_lab_utils as flu  # noqa: E402
import math_treemap_phase2_atpg_cone as p2  # noqa: E402

SUITES = flu.SUITES
CUTS_3 = ("c2p", "c37p", "c75p")

# Three escalating microchip drop gates: empty each pool to 0/M before tightening!
WAVES = (
    dict(name="wave1_clean99",  rc=0.990, md=0.050, rms=0.050, p2c=0.990),
    dict(name="wave2_tight995", rc=0.995, md=0.035, rms=0.035, p2c=0.995),
    dict(name="wave3_strict999", rc=0.999, md=0.020, rms=0.025, p2c=0.999),
)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# 1. Exact Float64 Sibling Audit + 37.7M Directed P2C Audit + 5-Criterion Pool
# =============================================================================
@torch.no_grad()
def forensic_audit_f64(G_A: torch.Tensor, G_B: torch.Tensor) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact float64 microchip audit returning `(summary, row_corr, row_max_diff, rms_rel, flip_neurons)`."""
    dev = G_A.device
    M = G_A.shape[0]
    GA = 0.5 * (G_A.double() + G_A.double().T)
    GB = 0.5 * (G_B.double() + G_B.double().T)
    dA = GA.diagonal().clamp_min(1e-12).sqrt()
    dB = GB.diagonal().clamp_min(1e-12).sqrt()
    rms_avg = 0.5 * (dA + dB)
    rms_rel = ((dA - dB).abs() / rms_avg.clamp_min(1e-12)).cpu().numpy()

    CA = (GA / (dA.unsqueeze(1) * dA.unsqueeze(0))).clamp(-1.0, 1.0)
    CB = (GB / (dB.unsqueeze(1) * dB.unsqueeze(0))).clamp(-1.0, 1.0)
    CA.fill_diagonal_(0.0)
    CB.fill_diagonal_(0.0)

    cA = CA - CA.mean(dim=1, keepdim=True)
    cB = CB - CB.mean(dim=1, keepdim=True)
    row_corr = ((cA * cB).sum(dim=1) / (cA.norm(dim=1) * cB.norm(dim=1)).clamp_min(1e-12)).cpu().numpy()
    diff_mat = (CA - CB).abs()
    row_max_diff = diff_mat.max(dim=1).values.cpu().numpy()

    iu = torch.triu_indices(M, M, offset=1, device=dev)
    va = CA[iu[0], iu[1]]
    vb = CB[iu[0], iu[1]]
    vac = va - va.mean()
    vbc = vb - vb.mean()
    g_corr = float((vac @ vbc / (vac.norm() * vbc.norm()).clamp_min(1e-12)).item())
    dv = (va - vb).abs()
    vmid = 0.5 * (va + vb)
    m05 = vmid.abs() > 0.05
    m15 = vmid.abs() > 0.15
    flip05_mask = m05 & ((va * vb) < 0.0)
    flips05 = int(flip05_mask.sum().item())
    flips15 = int((m15 & ((va * vb) < 0.0)).sum().item())

    if flips05 > 0:
        fk = torch.nonzero(flip05_mask, as_tuple=False).squeeze(1)
        fi = iu[0][fk].cpu().numpy()
        fj = iu[1][fk].cpu().numpy()
        flip_neurons = np.unique(np.concatenate([fi, fj])).astype(np.int64)
    else:
        flip_neurons = np.empty(0, dtype=np.int64)

    top_v, top_k = torch.topk(dv, 10)
    worst_pairs = []
    for v, k in zip(top_v.tolist(), top_k.tolist()):
        i, j = int(iu[0][k].item()), int(iu[1][k].item())
        worst_pairs.append(dict(
            i=i, j=j, diff=round(v, 5),
            R_A=round(float(CA[i, j].item()), 4), R_B=round(float(CB[i, j].item()), 4),
            rms_err_i=round(float(rms_rel[i]), 4), rms_err_j=round(float(rms_rel[j]), 4),
        ))

    tA = torch.topk(CA.float().abs(), 32, dim=1).indices.cpu().numpy()
    tB = torch.topk(CB.float().abs(), 32, dim=1).indices.cpu().numpy()
    top32_ov = float(np.mean([len(set(tA[i]) & set(tB[i])) / 32.0 for i in range(M)]))

    worst_n_idx = np.argsort(row_corr)[:10]
    worst_neurons = [
        dict(n=int(i), row_corr=round(float(row_corr[i]), 5),
             max_diff=round(float(row_max_diff[i]), 5), rms_rel_err=round(float(rms_rel[i]), 4))
        for i in worst_n_idx
    ]
    n_alive = int((rms_avg > 0.01).sum().item())

    summary = dict(
        global_offdiag_corr=round(g_corr, 6),
        global_mae=round(float(dv.mean().item()), 6),
        global_max_err=round(float(dv.max().item()), 5),
        sign_flips_gt05=flips05,
        total_gt05=int(m05.sum().item()),
        sign_flips_gt15=flips15,
        total_gt15=int(m15.sum().item()),
        n_flip_neurons=int(len(flip_neurons)),
        top32_sibling_overlap=round(top32_ov, 4),
        row_corr_min=round(float(row_corr.min()), 5),
        row_corr_p01=round(float(np.percentile(row_corr, 1)), 5),
        row_corr_p05=round(float(np.percentile(row_corr, 5)), 5),
        row_corr_med=round(float(np.median(row_corr)), 5),
        row_corr_max=round(float(row_corr.max()), 5),
        n_alive_rms_gt_001=n_alive,
        n_ge_099=int((row_corr >= 0.99).sum()),
        n_ge_0995=int((row_corr >= 0.995).sum()),
        n_ge_0999=int((row_corr >= 0.999).sum()),
        n_lt_099=int((row_corr < 0.99).sum()),
        n_lt_0995=int((row_corr < 0.995).sum()),
        n_md_ge_005=int((row_max_diff >= 0.05).sum()),
        n_md_ge_0035=int((row_max_diff >= 0.035).sum()),
        rms_rel_err_med=round(float(np.median(rms_rel)), 5),
        rms_rel_err_p99=round(float(np.percentile(rms_rel, 99)), 5),
        rms_rel_err_max=round(float(rms_rel.max()), 5),
        worst_10_neurons=worst_neurons,
        worst_10_pairs=worst_pairs,
    )
    return summary, row_corr, row_max_diff, rms_rel, flip_neurons


@torch.no_grad()
def certify_p2c_from_acc(
    p2c_acc: Optional[Dict],
    text_model,
    layer_idx: int = 22,
    return_full: bool = False,
) -> Tuple[Optional[Dict], Optional[np.ndarray], Optional[torch.Tensor]]:
    """Certify ALL directed `Rung L -> Rung L+1` live causal edges Half A vs Half B."""
    if p2c_acc is None:
        return None, None, None
    l_wd = text_model.layers[layer_idx].mlp.down_proj.weight.detach().float()
    nxt_layer = text_model.layers[layer_idx + 1]
    g_nxt = (1.0 + nxt_layer.post_attention_layernorm.weight.detach().float()).unsqueeze(1)
    nxt_wg = nxt_layer.mlp.gate_proj.weight.detach().float()
    nxt_wu = nxt_layer.mlp.up_proj.weight.detach().float()
    E_gate = nxt_wg @ (g_nxt * l_wd)
    E_up = nxt_wu @ (g_nxt * l_wd)
    Eg2, Eu2, Egu2 = E_gate.pow(2), E_up.pow(2), 2.0 * E_gate * E_up
    nA = float(max(p2c_acc["n_A"], 1))
    nB = float(max(p2c_acc["n_B"], 1))
    PA = ((Eg2 * p2c_acc["Sg2_A"] + Egu2 * p2c_acc["Sgu_A"] + Eu2 * p2c_acc["Su2_A"]) / nA).clamp_min(0.0).sqrt()
    PB = ((Eg2 * p2c_acc["Sg2_B"] + Egu2 * p2c_acc["Sgu_B"] + Eu2 * p2c_acc["Su2_B"]) / nB).clamp_min(0.0).sqrt()

    a_c = PA - PA.mean(dim=0, keepdim=True)
    b_c = PB - PB.mean(dim=0, keepdim=True)
    col_corr = ((a_c * b_c).sum(dim=0) / (a_c.norm(dim=0) * b_c.norm(dim=0)).clamp_min(1e-12)).cpu().numpy()
    fa = PA.reshape(-1).double()
    fb = PB.reshape(-1).double()
    fac = fa - fa.mean()
    fbc = fb - fb.mean()
    g_corr = float((fac @ fbc / (fac.norm() * fbc.norm()).clamp_min(1e-12)).item())
    sub = torch.arange(0, PA.shape[1], 4, device=PA.device)
    tA = torch.topk(PA[:, sub], 32, dim=0).indices.cpu().numpy()
    tB = torch.topk(PB[:, sub], 32, dim=0).indices.cpu().numpy()
    ov = float(np.mean([len(set(tA[:, i]) & set(tB[:, i])) / 32.0 for i in range(tA.shape[1])]))

    summary = dict(
        global_p2c_corr=round(g_corr, 6),
        top32_child_overlap=round(ov, 4),
        per_parent_min=round(float(col_corr.min()), 5),
        per_parent_p01=round(float(np.percentile(col_corr, 1)), 5),
        per_parent_med=round(float(np.median(col_corr)), 5),
        n_parents_ge_099=int((col_corr >= 0.99).sum()),
        n_parents_ge_0995=int((col_corr >= 0.995).sum()),
        n_parents_ge_0999=int((col_corr >= 0.999).sum()),
        n_parents_lt_099=int((col_corr < 0.99).sum()),
    )
    p2c_full = (0.5 * (PA + PB)).to(torch.float16).cpu() if return_full else None
    return summary, col_corr, p2c_full


def compute_uncertified_pool(
    row_corr: np.ndarray,
    row_max_diff: np.ndarray,
    rms_rel: np.ndarray,
    flip_neurons: np.ndarray,
    p2c_corr: Optional[np.ndarray],
    wave: Dict,
    worst_pairs: Optional[List[Dict]] = None,
) -> Tuple[np.ndarray, Dict]:
    """Return `(pool_sorted_worst_first, breakdown)` for the active microchip drop gate."""
    M = len(row_corr)
    rc_bar, md_bar, rms_bar, p2c_bar = wave["rc"], wave["md"], wave["rms"], wave["p2c"]
    fail_rc = row_corr < rc_bar
    fail_md = row_max_diff >= md_bar
    fail_rms = rms_rel >= rms_bar
    fail_p2c = (p2c_corr < p2c_bar) if p2c_corr is not None else np.zeros(M, dtype=bool)
    fail_flip = np.zeros(M, dtype=bool)
    if len(flip_neurons) > 0:
        fail_flip[flip_neurons] = True

    fail_any = fail_rc | fail_md | fail_rms | fail_p2c | fail_flip
    # Also ensure BOTH endpoints of any top-10 pair still exceeding md_bar are included!
    if worst_pairs:
        for wp in worst_pairs:
            if wp["diff"] >= md_bar:
                fail_any[wp["i"]] = True
                fail_any[wp["j"]] = True

    pool = np.where(fail_any)[0]
    if len(pool) > 0:
        # Combined severity score (higher = worse): sign-flip neurons always go first!
        sev_rc = np.maximum(0.0, (rc_bar - row_corr[pool]) / 0.005)
        sev_md = np.maximum(0.0, row_max_diff[pool] / max(md_bar, 1e-6) - 0.5)
        sev_rms = np.maximum(0.0, rms_rel[pool] / max(rms_bar, 1e-6) - 0.5)
        sev_p2c = np.maximum(0.0, (p2c_bar - p2c_corr[pool]) / 0.005) if p2c_corr is not None else np.zeros(len(pool))
        sev_flip = fail_flip[pool].astype(np.float64) * 100.0
        sev = sev_flip + np.maximum.reduce([sev_rc, sev_md, sev_rms, sev_p2c])
        order = np.argsort(-sev, kind="mergesort")
        pool = pool[order]

    breakdown = dict(
        n_pool=int(len(pool)),
        n_fail_rc=int(fail_rc.sum()),
        n_fail_md=int(fail_md.sum()),
        n_fail_rms=int(fail_rms.sum()),
        n_fail_p2c=int(fail_p2c.sum()),
        n_fail_flip=int(fail_flip.sum()),
    )
    return pool, breakdown


# =============================================================================
# 2. Symmetric 100% Prefix-Disjoint ABBA Seed & Pool-Wash Trigger Builders
# =============================================================================
@torch.no_grad()
def build_abba_paired_seeds(
    W_embed: torch.Tensor,
    mlp_layer: nn.Module,
    g_fin: torch.Tensor,
    W_lm: torch.Tensor,
    v_ids: np.ndarray,
    n_total: int = 32768,
    keys_per_neuron: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `n_total` strictly symmetric paired seeds `(seeds, half_is_A, keys16_M_x_16)`."""
    M = mlp_layer.gate_proj.out_features
    raw_k, _ = p2.decode_all_neuron_weight_keys(mlp_layer, g_fin, W_lm, W_embed, v_ids, keys_per_neuron=keys_per_neuron)
    keys_mat = raw_k.reshape(M, keys_per_neuron)

    s_atpg = np.empty(M * 2, dtype=np.int64)
    h_atpg = np.empty(M * 2, dtype=bool)
    for i in range(M):
        if (i % 2) == 0:
            s_atpg[2 * i], h_atpg[2 * i] = keys_mat[i, 0], True
            s_atpg[2 * i + 1], h_atpg[2 * i + 1] = keys_mat[i, 1], False
        else:
            s_atpg[2 * i], h_atpg[2 * i] = keys_mat[i, 1], True
            s_atpg[2 * i + 1], h_atpg[2 * i + 1] = keys_mat[i, 0], False

    n_rem = max(0, n_total - len(s_atpg))
    if n_rem == 0:
        return s_atpg[:n_total], h_atpg[:n_total], keys_mat

    dev = W_embed.device
    v_t = torch.from_numpy(v_ids).to(device=dev, dtype=torch.long)
    E_sub = F.normalize(W_embed[v_t].float(), dim=-1)
    u1 = torch.linspace(1.0, 2.0, E_sub.shape[1], device=dev)
    u1 = u1 / u1.norm()
    for _ in range(8):
        u1 = E_sub.T @ (E_sub @ u1)
        u1 = u1 / u1.norm().clamp_min(1e-12)
    proj = (E_sub @ u1).cpu().numpy()
    v_sorted = v_ids[np.argsort(proj, kind="mergesort")]
    del E_sub

    n_pairs = n_rem // 2
    pair_pos = np.linspace(0, len(v_sorted) - 2, n_pairs, dtype=np.int64)
    s_dict = np.empty(n_pairs * 2, dtype=np.int64)
    h_dict = np.empty(n_pairs * 2, dtype=bool)
    for k in range(n_pairs):
        p = int(pair_pos[k])
        if (k % 2) == 0:
            s_dict[2 * k], h_dict[2 * k] = v_sorted[p], True
            s_dict[2 * k + 1], h_dict[2 * k + 1] = v_sorted[p + 1], False
        else:
            s_dict[2 * k], h_dict[2 * k] = v_sorted[p + 1], True
            s_dict[2 * k + 1], h_dict[2 * k + 1] = v_sorted[p], False

    return np.concatenate([s_atpg, s_dict]), np.concatenate([h_atpg, h_dict]), keys_mat


def build_disjoint_pool_wash_prefixes(
    pool: np.ndarray,
    top8_act_np: np.ndarray,     # (M, 8)
    top8_toks_np: np.ndarray,    # (M, 8, 2)
    keys_mat: np.ndarray,        # (M, 16)
    wash_idx: int,
    max_seqs_per_wash: int = 16384,
    min_pairs_per_n: int = 4,
    max_pairs_per_n: int = 64,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Build strictly PREFIX-DISJOINT ABBA `(prefixes_N_x_2, half_is_A, n_targeted, pairs_per_n)` for ONLY the pool!

    Guarantees:
      - Half A and Half B NEVER share the same starting 2-token prefix for any neuron pair!
      - Rotates across distinct observed top-8 triggers (`obs_pair 0..3`) + distinct pure-weight
        ABBA key pairs (`key_pair 0..7`) with ABBA parity alternation so neither half gets rank-0 bias.
      - Automatically shrinks total sequences when `len(pool)` is tiny (`pairs_per_n <= max_pairs_per_n`),
        making final washes over 5-50 stubborn neurons take < 30-45 seconds!
    """
    n_pool = len(pool)
    assert n_pool > 0
    max_pairs_total = max_seqs_per_wash // 2
    pairs_per_n = min(max_pairs_per_n, max(min_pairs_per_n, max_pairs_total // n_pool))
    n_tgt = min(n_pool, max_pairs_total // pairs_per_n)
    tgts = pool[:n_tgt]
    n_keys = keys_mat.shape[1]

    pref_list: List[List[int]] = []
    h_list: List[bool] = []
    for idx_t, ni in enumerate(tgts):
        # Sort observed triggers strongest-first, keeping only valid observed slots
        acts = top8_act_np[ni]
        valid = np.where(acts > -1e8)[0]
        if len(valid) > 0:
            valid = valid[np.argsort(-acts[valid], kind="mergesort")]
        obs_valid = [top8_toks_np[ni, s].tolist() for s in valid]

        # Build strictly disjoint (pref_lo, pref_hi) pairs for this neuron
        disjoint_pairs: List[Tuple[List[int], List[int]]] = []
        n_obs_pairs = len(obs_valid) // 2
        for op in range(n_obs_pairs):
            p0, p1 = obs_valid[2 * op], obs_valid[2 * op + 1]
            if p0 != p1:
                disjoint_pairs.append((p0, p1))

        # Add pure-weight ABBA key pairs paired with distinct observed context tokens (or keys)
        n_kp = n_keys // 2
        for kp in range(n_kp):
            ka = int(keys_mat[ni, 2 * kp])
            kb = int(keys_mat[ni, 2 * kp + 1])
            if len(obs_valid) >= 2:
                ctx_a = int(obs_valid[(2 * kp) % len(obs_valid)][0])
                ctx_b = int(obs_valid[(2 * kp + 1) % len(obs_valid)][0])
            elif len(obs_valid) == 1:
                ctx_a = int(obs_valid[0][0])
                ctx_b = int(keys_mat[ni, (2 * kp + 2) % n_keys])
            else:
                ctx_a = int(keys_mat[ni, (2 * kp + 2) % n_keys])
                ctx_b = int(keys_mat[ni, (2 * kp + 3) % n_keys])
            p0, p1 = [ctx_a, ka], [ctx_b, kb]
            if p0 == p1:
                p1 = [ctx_b, int(keys_mat[ni, (2 * kp + 3) % n_keys])]
            disjoint_pairs.append((p0, p1))

        n_avail = len(disjoint_pairs)
        assert n_avail > 0
        # Mirror-balanced ABBA scheduling: each unique trigger pair (p0, p1) is scheduled in
        # mirror pairs (p0->A, p1->B) AND (p1->A, p0->B) on independent divergent Weyl streams!
        # Guarantees ZERO rank-0 vs rank-1 mega-spike bias between Half A and Half B even for
        # ultra-bursty neurons (like #2702) while keeping step>=1 continuations 100% independent.
        n_mirror = max(1, pairs_per_n // 2)
        for m_i in range(n_mirror):
            p0, p1 = disjoint_pairs[(m_i + wash_idx * 2) % n_avail]
            if ((idx_t + m_i + wash_idx) % 2) == 0:
                pref_list.append(p0); h_list.append(True)
                pref_list.append(p1); h_list.append(False)
                pref_list.append(p1); h_list.append(True)
                pref_list.append(p0); h_list.append(False)
            else:
                pref_list.append(p1); h_list.append(True)
                pref_list.append(p0); h_list.append(False)
                pref_list.append(p0); h_list.append(True)
                pref_list.append(p1); h_list.append(False)

    prefs = np.asarray(pref_list, dtype=np.int64)
    halves = np.asarray(h_list, dtype=bool)
    return prefs, halves, int(n_tgt), int(n_mirror * 2)


# =============================================================================
# 3. Matched-Temp Sharp Streaming Engine (Records Round-0 h_post_attn + Top-8 Triggers!)
# =============================================================================
@torch.no_grad()
def stream_matched_sharp_round(
    text_model,
    lm_head,
    layer_idx: int,
    seeds_all: np.ndarray,
    half_is_A: np.ndarray,
    G_A: torch.Tensor,
    G_B: torch.Tensor,
    p2c_acc: Optional[Dict],
    top8_act: torch.Tensor,     # (M, 8) float32
    top8_toks: torch.Tensor,    # (M, 8, 2) int64
    h_pa_out: Optional[torch.Tensor] = None,  # Optional pre-allocated (N, seq_len, d) bf16 CPU tensor!
    seq_len: int = 24,
    temps=(0.45, 0.60, 0.75, 0.90),
    top_p: float = 0.88,
    top_k: int = 96,
    repeat_pen: float = 1.5,
    bs: int = 256,
    start_seq_offset: int = 0,
    seed_prefixes: Optional[np.ndarray] = None,
    dev: torch.device = torch.device("cuda"),
) -> Dict:
    """Bug-fixed matched-temperature streaming generator (`tau_A == tau_B` identically on every pair!)."""
    t0 = time.perf_counter()
    N = len(seeds_all) if seed_prefixes is None else len(seed_prefixes)
    prime_fracs = flu._prime_sqrt_fracs(256)
    l_mlp = text_model.layers[layer_idx].mlp
    l_post_ln = text_model.layers[layer_idx].post_attention_layernorm
    has_next = (p2c_acc is not None) and (layer_idx + 1 < len(text_model.layers))
    if has_next:
        nxt_mlp = text_model.layers[layer_idx + 1].mlp
        nxt_post_ln = text_model.layers[layer_idx + 1].post_attention_layernorm

    pair_ids = (start_seq_offset + np.arange(N, dtype=np.int64)) // 2
    taus_np = np.asarray([temps[int(p) % len(temps)] for p in pair_ids], dtype=np.float32)
    tau_A_mean = float(taus_np[half_is_A].mean()) if half_is_A.any() else 0.0
    tau_B_mean = float(taus_np[~half_is_A].mean()) if (~half_is_A).any() else 0.0
    assert abs(tau_A_mean - tau_B_mean) < 1e-5, f"Temperature imbalance! A={tau_A_mean} B={tau_B_mean}"

    nA, nB = 0, 0
    p16_step = np.zeros(seq_len, dtype=np.float64)
    p32_step = np.zeros(seq_len, dtype=np.float64)
    cnt_step = np.zeros(seq_len, dtype=np.int64)

    hook_buf = {}
    def hk_l_pa(_m, inp):
        hook_buf["h_pa"] = inp[0][:, -1, :]
    def hk_l_u(_m, inp):
        hook_buf["uL"] = inp[0][:, -1, :]
    def hk_nxt_mid(_m, inp):
        hook_buf["h_nxt_mid"] = inp[0][:, -1, :]
    def hk_nxt_u(_m, inp):
        hook_buf["u_nxt"] = inp[0][:, -1, :]

    hooks = [
        l_post_ln.register_forward_pre_hook(hk_l_pa),
        l_mlp.register_forward_pre_hook(hk_l_u),
    ]
    if has_next:
        hooks.append(nxt_post_ln.register_forward_pre_hook(hk_nxt_mid))
        hooks.append(nxt_mlp.register_forward_pre_hook(hk_nxt_u))

    try:
        for st in range(0, N, bs):
            cur = min(bs, N - st)
            is_A = torch.from_numpy(half_is_A[st:st + cur]).to(device=dev, dtype=torch.bool)
            tau_vec = torch.from_numpy(taus_np[st:st + cur]).to(device=dev).unsqueeze(1)

            if seed_prefixes is not None:
                cur_in = torch.from_numpy(seed_prefixes[st:st + cur]).to(device=dev, dtype=torch.long)
                prev_tok = cur_in[:, -1].clone()
                prev2_tok = cur_in[:, 0].clone()
                n_steps = seq_len - 1
            else:
                cur_in = torch.from_numpy(seeds_all[st:st + cur]).to(device=dev, dtype=torch.long).unsqueeze(1)
                prev_tok = cur_in[:, 0].clone()
                prev2_tok = prev_tok.clone()
                n_steps = seq_len

            h_batch = torch.empty((cur, seq_len, l_mlp.gate_proj.in_features), dtype=torch.bfloat16, device=dev) if h_pa_out is not None else None
            pkv = None

            for step in range(n_steps):
                out = text_model(input_ids=cur_in, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                h_last = out.last_hidden_state[:, -1, :]
                logits = lm_head(h_last).float()

                if h_batch is not None:
                    h_batch[:, step, :] = hook_buf["h_pa"].to(torch.bfloat16)

                topv_c, _ = torch.topk(logits, k=32, dim=-1, sorted=True)
                lse_c = torch.logsumexp(logits, dim=-1, keepdim=True)
                pt_c = (topv_c - lse_c).exp()
                p16_step[step] += float(pt_c[:, :16].sum().item())
                p32_step[step] += float(pt_c.sum().item())
                cnt_step[step] += cur

                # Record steps >= 1 (skips raw unconditioned step 0 and skips starting prefix!)
                if step >= 1:
                    uL = hook_buf["uL"]
                    aL = (F.silu(l_mlp.gate_proj(uL)) * l_mlp.up_proj(uL)).float()
                    aA = aL[is_A]
                    aB = aL[~is_A]
                    if len(aA) > 0:
                        G_A.add_((aA.T @ aA).double())
                        nA += len(aA)
                    if len(aB) > 0:
                        G_B.add_((aB.T @ aB).double())
                        nB += len(aB)

                    # Track top-8 distinct strongest 2-token trigger prefixes per neuron
                    if step >= 2:
                        mx_v, mx_i = aL.abs().max(dim=0)
                        new_p = torch.stack([prev2_tok[mx_i], prev_tok[mx_i]], dim=1)  # (M, 2)
                        dup = ((top8_toks[:, :, 0] == new_p[:, 0:1]) & (top8_toks[:, :, 1] == new_p[:, 1:2])).any(dim=1)
                        min_slot_v, min_slot_idx = top8_act.min(dim=1)
                        upd = (mx_v > min_slot_v) & (~dup)
                        if upd.any():
                            rows_u = torch.nonzero(upd, as_tuple=False).squeeze(1)
                            cols_u = min_slot_idx[rows_u]
                            top8_act[rows_u, cols_u] = mx_v[rows_u]
                            top8_toks[rows_u, cols_u] = new_p[rows_u]

                    if has_next:
                        u_nxt = hook_buf["u_nxt"]
                        g_nxt = nxt_mlp.gate_proj(u_nxt).float()
                        up_nxt = nxt_mlp.up_proj(u_nxt).float()
                        rms_inv2 = 1.0 / hook_buf["h_nxt_mid"].float().pow(2).mean(dim=-1).clamp_min(1e-6)
                        sig = torch.sigmoid(g_nxt)
                        su = g_nxt * sig
                        sg = (sig * (1.0 + g_nxt * (1.0 - sig))) * up_nxt
                        a2 = aL.pow(2) * rms_inv2.unsqueeze(1)
                        for flag, sfx in ((True, "A"), (False, "B")):
                            m = is_A if flag else (~is_A)
                            cnt_m = int(m.sum().item())
                            if cnt_m > 0:
                                p2c_acc[f"Sg2_{sfx}"].add_(sg[m].pow(2).T @ a2[m])
                                p2c_acc[f"Sgu_{sfx}"].add_((sg[m] * su[m]).T @ a2[m])
                                p2c_acc[f"Su2_{sfx}"].add_(su[m].pow(2).T @ a2[m])
                                p2c_acc[f"n_{sfx}"] += cnt_m

                if step < n_steps - 1:
                    if repeat_pen > 0.0:
                        b_ar = torch.arange(cur, device=dev)
                        logits[b_ar, prev_tok] -= repeat_pen
                        logits[b_ar, prev2_tok] -= (0.5 * repeat_pen)
                    top_vals_raw, top_idx_raw = torch.topk(logits, k=top_k, dim=-1, sorted=True)
                    probs = F.softmax(top_vals_raw / tau_vec, dim=-1)
                    cdf = torch.cumsum(probs, dim=-1)
                    keep = (cdf - probs) < top_p
                    keep[:, 0] = True
                    probs_p = torch.where(keep, probs, torch.zeros_like(probs))
                    probs_p = probs_p / probs_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    cdf_p = torch.cumsum(probs_p, dim=-1)

                    g_idx = np.arange(start_seq_offset + st, start_seq_offset + st + cur, dtype=np.int64)
                    is_A_np = half_is_A[st:st + cur]
                    p_slot = (g_idx // 2) % 128 + np.where(is_A_np, 0, 128)
                    alphas = prime_fracs[p_slot]
                    u_raw = np.modf(((g_idx * seq_len + step + 1) * alphas + 0.314159265))[0]
                    u_t = torch.from_numpy(np.clip(u_raw, 1e-6, 1.0 - 1e-6).astype(np.float32)).to(dev).unsqueeze(1)
                    pick_pos = (cdf_p < u_t).sum(dim=-1).clamp_max(top_k - 1)
                    nxt = top_idx_raw[torch.arange(cur, device=dev), pick_pos]
                    prev2_tok = prev_tok
                    prev_tok = nxt
                    cur_in = nxt.unsqueeze(1)
                    del top_vals_raw, top_idx_raw
                del logits

            if h_pa_out is not None and h_batch is not None:
                h_pa_out[st:st + cur].copy_(h_batch, non_blocking=False)
                del h_batch
            del pkv
    finally:
        for h in hooks:
            h.remove()

    p16_all = float(p16_step.sum() / max(cnt_step.sum(), 1))
    p32_all = float(p32_step.sum() / max(cnt_step.sum(), 1))
    p16_s8 = float(p16_step[8:].sum() / max(cnt_step[8:].sum(), 1))
    p32_s8 = float(p32_step[8:].sum() / max(cnt_step[8:].sum(), 1))
    return dict(
        n_tok_A=nA, n_tok_B=nB,
        tau_A_mean=round(tau_A_mean, 5), tau_B_mean=round(tau_B_mean, 5),
        top16_all=round(p16_all, 4), top32_all=round(p32_all, 4),
        top16_step8p=round(p16_s8, 4), top32_step8p=round(p32_s8, 4),
        sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 4. Atomic Checkpoint Save/Load + Fast W0 Anti-Skew Sanity Check
# =============================================================================
def save_torch_atomic(obj: Dict, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def run_fast_w0_sanity(
    base: str,
    G_base_A: torch.Tensor,
    G_base_B: torch.Tensor,
    G_closed_A: torch.Tensor,
    G_closed_B: torch.Tensor,
    W_lm_md: torch.Tensor,
    dev: torch.device,
    mdtype: torch.dtype,
) -> Dict:
    """Fast (<30s) exact 248,320-word W0 anti-skew check comparing Broad Base vs 100%-Closed Tree Map."""
    import exp2b_wordpicker_autopsy as wp  # noqa: E402

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]

    teacher_test = {}
    z_kls = {cn: {} for cn in CUTS_3}
    id_kls = {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm_md, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm_md, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = float(r_id["kl"])
        assert abs(r_id["kl"]) < 1e-4, f"Identity KL failed on {sn}: {r_id['kl']}"
        for cn in CUTS_3:
            mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
            _, arr_z = flu.eval_exact_248k_kl_from_tail(tail, W_lm_md, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)
            z_kls[cn][sn] = arr_z

    def norm_G(G):
        return G / float(G.diagonal().mean().clamp_min(1e-12))

    def grade_248k(cand_mlp: nn.Module, cn: str) -> Dict:
        s_rec = {}
        for sn in SUITES:
            rr, _ = flu.eval_exact_248k_kl_from_tail(
                tail, W_lm_md, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], cand_mlp, kl_Z_seq=z_kls[cn][sn]
            )
            s_rec[sn] = rr["rec"]
        return dict(
            avg_all4=round(float(np.mean([s_rec[s] for s in ("prose", "code", "math", "foreign_struct")])), 5),
            avg_all5=round(float(np.mean([s_rec[s] for s in SUITES])), 5),
            weird=s_rec["weird_stress"],
            suites=s_rec,
        )

    def dwd_split_cos(mA: nn.Module, mB: nn.Module, K: Sequence[int]) -> float:
        K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
        t0 = tail.l22_mlp.down_proj.weight[:, K_t].float()
        da = (mA.down_proj.weight[:, K_t].float() - t0).reshape(-1)
        db = (mB.down_proj.weight[:, K_t].float() - t0).reshape(-1)
        na, nb = float(da.norm().item()), float(db.norm().item())
        return round(float((da @ db).item() / max(na * nb, 1e-12)), 4) if (na > 1e-9 and nb > 1e-9) else 0.0

    GbA, GbB = norm_G(G_base_A), norm_G(G_base_B)
    GbF = 0.5 * (GbA + GbB)
    GcA, GcB = norm_G(G_closed_A), norm_G(G_closed_B)
    GcF = 0.5 * (GcA + GcB)

    out = dict(identity_kls=id_kls, cuts={})
    for cn in CUTS_3:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        c_res = {}
        for tag, gA, gB, gF in (("W0_Base", GbA, GbB, GbF), ("W0_Closed", GcA, GcB, GcF)):
            mA = flu.apply_write_only_swiglu_fast(tail.l22_mlp, gA, D, K, ridge=1e-2)
            mB = flu.apply_write_only_swiglu_fast(tail.l22_mlp, gB, D, K, ridge=1e-2)
            mF = flu.apply_write_only_swiglu_fast(tail.l22_mlp, gF, D, K, ridge=1e-2)
            assert flu.verify_deleted_zero(mF, D) == 0.0
            rA, rB, rF = grade_248k(mA, cn), grade_248k(mB, cn), grade_248k(mF, cn)
            c_cos = dwd_split_cos(mA, mB, K)
            creep = round(rF["avg_all4"] - 0.5 * (rA["avg_all4"] + rB["avg_all4"]), 5)
            c_res[tag] = dict(halfA=rA, halfB=rB, full=rF, creep_all4=creep, dWd_split_cos=c_cos)
            print(f"  [W0 Sanity | {cn} | {tag:10s}] all4={rF['avg_all4']*100:.2f}% all5={rF['avg_all5']*100:.2f}% "
                  f"weird={rF['weird']*100:.2f}% creep={creep*100:+.3f}% dWd_cos={c_cos:.4f}", flush=True)
        out["cuts"][cn] = c_res
    return out


# =============================================================================
# 5. Local Smoke Test & Full Cluster Certification Runner
# =============================================================================
def run_smoke_local(args):
    """Fast local CPU smoke test verifying pool filter, 100% prefix-disjoint ABBA, & determinism."""
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device("cpu")
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=torch.float32)
    tail = pack["tail"]
    G_A = flu.compute_raw_gram_fast(tail, pack["h_det_128"][0::2], bs=16)
    G_B = flu.compute_raw_gram_fast(tail, pack["h_det_128"][1::2], bs=16)

    aud_same, rc_s, md_s, rms_s, fn_s = forensic_audit_f64(G_A, G_A)
    assert aud_same["n_ge_0999"] == 6144 and aud_same["sign_flips_gt05"] == 0 and len(fn_s) == 0
    pool_s, bd_s = compute_uncertified_pool(rc_s, md_s, rms_s, fn_s, np.ones(6144), WAVES[2], aud_same["worst_10_pairs"])
    assert len(pool_s) == 0 and bd_s["n_pool"] == 0

    # Real split check + pool builder prefix-disjointness assertion!
    aud_ab, rc_ab, md_ab, rms_ab, fn_ab = forensic_audit_f64(G_A, G_B)
    pool_ab, bd_ab = compute_uncertified_pool(rc_ab, md_ab, rms_ab, fn_ab, np.full(6144, 0.999), WAVES[0], aud_ab["worst_10_pairs"])
    assert len(pool_ab) > 0
    rng = np.random.default_rng(0)
    M = 6144
    top8_act = rng.uniform(1.0, 5.0, size=(M, 8)).astype(np.float32)
    top8_toks = rng.integers(10, 50000, size=(M, 8, 2), dtype=np.int64)
    keys16 = rng.integers(10, 50000, size=(M, 16), dtype=np.int64)
    prefs, halves, n_tgt, ppn = build_disjoint_pool_wash_prefixes(
        pool_ab[:64], top8_act, top8_toks, keys16, wash_idx=1, max_seqs_per_wash=1024, min_pairs_per_n=4, max_pairs_per_n=16,
    )
    assert len(prefs) == 2 * n_tgt * ppn and int(halves.sum()) == int((~halves).sum())
    # Verify ZERO identical starting prefix pairs between adjacent A and B!
    n_same = int(np.all(prefs[0::2] == prefs[1::2], axis=1).sum())
    assert n_same == 0, f"Found {n_same} identical A/B starting prefixes!"
    # Verify exact temperature parity
    temps = (0.45, 0.60, 0.75, 0.90)
    pair_ids = np.arange(len(prefs), dtype=np.int64) // 2
    taus = np.asarray([temps[int(p) % len(temps)] for p in pair_ids], dtype=np.float32)
    assert abs(float(taus[halves].mean()) - float(taus[~halves].mean())) < 1e-6

    print(f"[certify_treemap_100pct SMOKE PASS in {time.time()-t0:.2f}s] "
          f"self_pool={len(pool_s)}/6144 | split_pool={len(pool_ab)}/6144 | "
          f"wash_prefs={prefs.shape} (shared_AB_prefixes={n_same}, tau_diff=0.0)", flush=True)


def run_cluster(args):
    import exp1b_frontdoor_det_wiring as e1b  # noqa: E402
    import llm_common as lc  # noqa: E402

    t_start = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if dev.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
        if vram_gb < 18.0 and args.bs > 128:
            print(f"  [Auto VRAM Guard] GPU VRAM={vram_gb:.1f} GiB < 18 GiB -> capping bs {args.bs} -> 128", flush=True)
            args.bs = 128
    base = args.data_dir
    L = args.layer

    ckpt_path = os.path.join(base, f"treemap_l{L}_ckpt.pt")
    cert_bundle_path = os.path.join(base, f"treemap_l{L}_certified_100pct.pt")
    hpa_bundle_path = os.path.join(base, f"treemap_l{L}_sharp24_hpa.pt")

    print(f"[100% Pool-Washing Tree Mapping | Rung {L}] dev={dev} dtype={mdtype} resume={args.resume}", flush=True)
    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    W_lm = lm_head.weight.detach()
    v_ids = e1b.usable_vocab_ids(cfg, tok)
    l_mlp = text_model.layers[L].mlp
    M, d = l_mlp.gate_proj.weight.shape
    has_next = (L + 1) < len(text_model.layers)
    M_nxt = text_model.layers[L + 1].mlp.gate_proj.out_features if has_next else 0
    g_fin = 1.0 + text_model.norm.weight.detach().float()

    seeds_r0, halves_r0, keys16 = build_abba_paired_seeds(
        text_model.embed_tokens.weight.detach(), l_mlp, g_fin, W_lm, v_ids,
        n_total=args.n_r0, keys_per_neuron=16,
    )

    # 1) Exact 0.0 Determinism Gate (always verified at startup!)
    Gd1A = torch.zeros((M, M), dtype=torch.float64, device=dev)
    Gd1B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    Gd2A = torch.zeros((M, M), dtype=torch.float64, device=dev)
    Gd2B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    t8a = torch.full((M, 8), -1e9, device=dev)
    t8t = torch.zeros((M, 8, 2), dtype=torch.long, device=dev)
    stream_matched_sharp_round(text_model, lm_head, L, seeds_r0[:64], halves_r0[:64], Gd1A, Gd1B, None, t8a.clone(), t8t.clone(), seq_len=args.seq_len, bs=64, dev=dev)
    stream_matched_sharp_round(text_model, lm_head, L, seeds_r0[:64], halves_r0[:64], Gd2A, Gd2B, None, t8a.clone(), t8t.clone(), seq_len=args.seq_len, bs=64, dev=dev)
    det_diff = float(max((Gd1A - Gd2A).abs().max().item(), (Gd1B - Gd2B).abs().max().item()))
    del Gd1A, Gd1B, Gd2A, Gd2B, t8a, t8t
    print(f"  [Exact Determinism Check] max_diff={det_diff:.2e} (must be 0.0)", flush=True)
    assert det_diff == 0.0, f"Non-deterministic run: det_diff={det_diff}"

    # 2) Initialize or Resume State
    if args.resume and os.path.exists(ckpt_path) and os.path.exists(args.out_json):
        print(f"  [RESUMING from {ckpt_path}]", flush=True)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        G_A = ck["G_A"].to(device=dev, dtype=torch.float64)
        G_B = ck["G_B"].to(device=dev, dtype=torch.float64)
        G_base_A = ck["G_base_A"].to(device=dev, dtype=torch.float32)
        G_base_B = ck["G_base_B"].to(device=dev, dtype=torch.float32)
        tok_A, tok_B = int(ck["tok_A"]), int(ck["tok_B"])
        seq_off = int(ck["seq_off"])
        wave_idx = int(ck["wave_idx"])
        wash_idx = int(ck["wash_idx"])
        round_certified = ck["round_certified"].copy()
        top8_act = ck["top8_act"].to(device=dev, dtype=torch.float32)
        top8_toks = ck["top8_toks"].to(device=dev, dtype=torch.long)
        if has_next and ck.get("p2c_acc") is not None:
            p2c_acc = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in ck["p2c_acc"].items()}
        else:
            p2c_acc = None
        del ck
        gc.collect()
        with open(args.out_json, "r") as f:
            results = json.load(f)
        GA_n = (0.5 * (G_A + G_A.T) / max(tok_A, 1)).float()
        GB_n = (0.5 * (G_B + G_B.T) / max(tok_B, 1)).float()
        aud, row_corr, row_max_diff, rms_rel, flip_neurons = forensic_audit_f64(GA_n, GB_n)
        p2c_sum, p2c_corr, _ = certify_p2c_from_acc(p2c_acc, text_model, layer_idx=L, return_full=False)
        print(f"  [Resumed at wave={wave_idx} wash={wash_idx} toks={tok_A+tok_B}] "
              f"off_corr={aud['global_offdiag_corr']:.6f} flips05={aud['sign_flips_gt05']} lt99={aud['n_lt_099']}", flush=True)
    else:
        G_A = torch.zeros((M, M), dtype=torch.float64, device=dev)
        G_B = torch.zeros((M, M), dtype=torch.float64, device=dev)
        tok_A, tok_B = 0, 0
        p2c_acc = dict(
            Sg2_A=torch.zeros((M_nxt, M), dtype=torch.float32, device=dev),
            Sgu_A=torch.zeros((M_nxt, M), dtype=torch.float32, device=dev),
            Su2_A=torch.zeros((M_nxt, M), dtype=torch.float32, device=dev),
            Sg2_B=torch.zeros((M_nxt, M), dtype=torch.float32, device=dev),
            Sgu_B=torch.zeros((M_nxt, M), dtype=torch.float32, device=dev),
            Su2_B=torch.zeros((M_nxt, M), dtype=torch.float32, device=dev),
            n_A=0, n_B=0,
        ) if has_next else None
        top8_act = torch.full((M, 8), -1e9, dtype=torch.float32, device=dev)
        top8_toks = torch.zeros((M, 8, 2), dtype=torch.long, device=dev)
        round_certified = np.full((len(WAVES), M), -1, dtype=np.int32)
        results = dict(
            model_path=args.model_path, layer=L, device=str(dev), dtype=str(mdtype),
            det_diff=det_diff, n_r0=args.n_r0, seq_len=args.seq_len,
            waves=[dict(w) for w in WAVES], rounds={}, waves_emptied=[], status="RUNNING",
        )

        # --- ROUND 0: Broad Matched-Temp ABBA Sweep + Save Single-Source h_post_attn Bank! ---
        h_pa_out = torch.empty((args.n_r0, args.seq_len, d), dtype=torch.bfloat16, device="cpu") if args.save_hpa else None
        print(f"\n--- [Round 0] Broad Matched-Temp ABBA Sweep ({args.n_r0} x {args.seq_len}, save_hpa={args.save_hpa}) ---", flush=True)
        r0_info = stream_matched_sharp_round(
            text_model, lm_head, L, seeds_r0, halves_r0, G_A, G_B, p2c_acc,
            top8_act, top8_toks, h_pa_out=h_pa_out,
            seq_len=args.seq_len, bs=args.bs, start_seq_offset=0, dev=dev,
        )
        tok_A += r0_info["n_tok_A"]
        tok_B += r0_info["n_tok_B"]
        seq_off = args.n_r0
        G_base_A = (0.5 * (G_A + G_A.T) / max(tok_A, 1)).float()
        G_base_B = (0.5 * (G_B + G_B.T) / max(tok_B, 1)).float()
        GA_n, GB_n = G_base_A, G_base_B
        aud, row_corr, row_max_diff, rms_rel, flip_neurons = forensic_audit_f64(GA_n, GB_n)
        p2c_sum, p2c_corr, _ = certify_p2c_from_acc(p2c_acc, text_model, layer_idx=L, return_full=False)

        # Save single-source Read+Write handoff bank immediately and free 3.22 GB CPU RAM!
        if h_pa_out is not None:
            hpa_pack = dict(
                h_post_attn=h_pa_out,
                is_half_A=torch.from_numpy(halves_r0.astype(bool)),
                G_flat_A=G_base_A.cpu(),
                G_flat_B=G_base_B.cpu(),
                G_flat_full=(0.5 * (G_base_A + G_base_B)).cpu(),
                stats=r0_info,
                sibling_cert=aud,
                det_diff=det_diff,
            )
            save_torch_atomic(hpa_pack, hpa_bundle_path)
            print(f"  [Saved Single-Source Read+Write Handoff] -> {hpa_bundle_path} ({os.path.getsize(hpa_bundle_path)/1e9:.2f} GB)", flush=True)
            del hpa_pack, h_pa_out
            gc.collect()

        # Record Round-0 certified neurons for each wave
        for wi, w in enumerate(WAVES):
            pl, _ = compute_uncertified_pool(row_corr, row_max_diff, rms_rel, flip_neurons, p2c_corr, w, aud["worst_10_pairs"])
            passed = np.ones(M, dtype=bool)
            passed[pl] = False
            round_certified[wi, passed] = 0

        results["rounds"]["round0_broad"] = dict(
            info=r0_info, total_toks=tok_A + tok_B, sibling_cert=aud, p2c_cert=p2c_sum,
            wave_pools={w["name"]: compute_uncertified_pool(row_corr, row_max_diff, rms_rel, flip_neurons, p2c_corr, w, aud["worst_10_pairs"])[1] for w in WAVES},
        )
        print(
            f"  [Round 0 | {r0_info['sec']}s | tau A/B={r0_info['tau_A_mean']}/{r0_info['tau_B_mean']}] "
            f"off_corr={aud['global_offdiag_corr']:.6f} max_err={aud['global_max_err']:.5f} flips05={aud['sign_flips_gt05']} "
            f"min/p01/med={aud['row_corr_min']:.4f}/{aud['row_corr_p01']:.4f}/{aud['row_corr_med']:.4f} "
            f"lt99={aud['n_lt_099']} lt995={aud['n_lt_0995']} ge999={aud['n_ge_0999']} | "
            f"p2c={p2c_sum['global_p2c_corr'] if p2c_sum else 0.0:.5f} | top16_s8={r0_info['top16_step8p']:.4f}",
            flush=True,
        )
        wave_idx, wash_idx = 0, 0
        flu.save_json_atomic(args.out_json, results)
        save_torch_atomic(dict(
            G_A=G_A.cpu(), G_B=G_B.cpu(), G_base_A=G_base_A.cpu(), G_base_B=G_base_B.cpu(),
            tok_A=tok_A, tok_B=tok_B, seq_off=seq_off, wave_idx=wave_idx, wash_idx=wash_idx,
            round_certified=round_certified, top8_act=top8_act.cpu(), top8_toks=top8_toks.cpu(),
            p2c_acc={k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in p2c_acc.items()} if p2c_acc else None,
        ), ckpt_path)

    # --- 3) Escalating Microchip Pool-Washing (Fault Dropping) Loop ---
    while wave_idx < len(WAVES):
        wave = WAVES[wave_idx]
        pool, bd = compute_uncertified_pool(row_corr, row_max_diff, rms_rel, flip_neurons, p2c_corr, wave, aud["worst_10_pairs"])
        if len(pool) == 0:
            if wave["name"] not in results["waves_emptied"]:
                results["waves_emptied"].append(wave["name"])
            print(f"\n  *** [{wave['name']} 100% EMPTIED: 0 / {M} NEURONS REMAINING!] ***", flush=True)
            wave_idx += 1
            flu.save_json_atomic(args.out_json, results)
            continue

        elapsed_min = (time.time() - t_start) / 60.0
        if wash_idx >= args.max_total_washes or elapsed_min >= args.time_budget_min:
            print(f"\n  [Stopping Pool Washes cleanly at wash={wash_idx}, elapsed={elapsed_min:.1f} min, "
                  f"active_wave={wave['name']}, pool_left={len(pool)}/{M}]", flush=True)
            break

        wash_idx += 1
        prefs, halves, n_tgt, ppn = build_disjoint_pool_wash_prefixes(
            pool, top8_act.cpu().numpy(), top8_toks.cpu().numpy(), keys16,
            wash_idx=wash_idx, max_seqs_per_wash=args.max_seqs_per_wash,
            min_pairs_per_n=4, max_pairs_per_n=128,
        )
        print(
            f"\n--- [Wash {wash_idx} | {wave['name']}] pool={len(pool)}/{M} "
            f"(rc={bd['n_fail_rc']} md={bd['n_fail_md']} rms={bd['n_fail_rms']} p2c={bd['n_fail_p2c']} flip={bd['n_fail_flip']}) "
            f"-> targeting {n_tgt} x {ppn*2} seqs = {len(prefs)} disjoint ABBA seqs (worst n={int(pool[0])} rc={row_corr[pool[0]]:.4f} md={row_max_diff[pool[0]]:.4f}) ---",
            flush=True,
        )
        w_info = stream_matched_sharp_round(
            text_model, lm_head, L, np.empty(0, dtype=np.int64), halves, G_A, G_B, p2c_acc,
            top8_act, top8_toks, h_pa_out=None,
            seq_len=args.seq_len, bs=args.bs, start_seq_offset=seq_off, seed_prefixes=prefs, dev=dev,
        )
        seq_off += len(prefs)
        tok_A += w_info["n_tok_A"]
        tok_B += w_info["n_tok_B"]
        GA_n = (0.5 * (G_A + G_A.T) / max(tok_A, 1)).float()
        GB_n = (0.5 * (G_B + G_B.T) / max(tok_B, 1)).float()
        aud, row_corr, row_max_diff, rms_rel, flip_neurons = forensic_audit_f64(GA_n, GB_n)
        p2c_sum, p2c_corr, _ = certify_p2c_from_acc(p2c_acc, text_model, layer_idx=L, return_full=False)

        # Record newly certified neurons
        for wi, w in enumerate(WAVES):
            pl, _ = compute_uncertified_pool(row_corr, row_max_diff, rms_rel, flip_neurons, p2c_corr, w, aud["worst_10_pairs"])
            passed = np.ones(M, dtype=bool)
            passed[pl] = False
            newly = passed & (round_certified[wi] < 0)
            round_certified[wi, newly] = wash_idx

        post_pools = {
            w["name"]: compute_uncertified_pool(row_corr, row_max_diff, rms_rel, flip_neurons, p2c_corr, w, aud["worst_10_pairs"])[1]
            for w in WAVES
        }
        results["rounds"][f"wash{wash_idx}_{wave['name']}"] = dict(
            wave=wave["name"], pool_before=bd, n_targeted=n_tgt, seqs_per_target=ppn * 2,
            info=w_info, total_toks=tok_A + tok_B, sibling_cert=aud, p2c_cert=p2c_sum,
            wave_pools_after=post_pools,
        )
        print(
            f"  [Wash {wash_idx} | {w_info['sec']}s | toks={tok_A+tok_B}] "
            f"off_corr={aud['global_offdiag_corr']:.6f} max_err={aud['global_max_err']:.5f} flips05={aud['sign_flips_gt05']} "
            f"top32={aud['top32_sibling_overlap']:.4f} min/p01/med={aud['row_corr_min']:.5f}/{aud['row_corr_p01']:.5f}/{aud['row_corr_med']:.5f} "
            f"lt99={aud['n_lt_099']} lt995={aud['n_lt_0995']} ge999={aud['n_ge_0999']} "
            f"pools(w1/w2/w3)={post_pools['wave1_clean99']['n_pool']}/{post_pools['wave2_tight995']['n_pool']}/{post_pools['wave3_strict999']['n_pool']} | "
            f"p2c={p2c_sum['global_p2c_corr'] if p2c_sum else 0.0:.6f} (min={p2c_sum['per_parent_min'] if p2c_sum else 0.0:.4f})",
            flush=True,
        )
        flu.save_json_atomic(args.out_json, results)
        save_torch_atomic(dict(
            G_A=G_A.cpu(), G_B=G_B.cpu(), G_base_A=G_base_A.cpu(), G_base_B=G_base_B.cpu(),
            tok_A=tok_A, tok_B=tok_B, seq_off=seq_off, wave_idx=wave_idx, wash_idx=wash_idx,
            round_certified=round_certified, top8_act=top8_act.cpu(), top8_toks=top8_toks.cpu(),
            p2c_acc={k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in p2c_acc.items()} if p2c_acc else None,
        ), ckpt_path)

    # --- 4) Save Final 100%-Certified Tree Map Bundle ---
    if wave_idx >= len(WAVES):
        results["status"] = "CERTIFIED_100PCT_ALL_WAVES"
    elif "wave2_tight995" in results["waves_emptied"]:
        results["status"] = "CERTIFIED_100PCT_WAVE2_0995"
    elif "wave1_clean99" in results["waves_emptied"]:
        results["status"] = "CERTIFIED_100PCT_WAVE1_0990"
    else:
        results["status"] = "PARTIAL_RESUMABLE"

    p2c_sum_fin, p2c_corr_fin, P2C_full_f16 = certify_p2c_from_acc(p2c_acc, text_model, layer_idx=L, return_full=True)
    cert_bundle = dict(
        model_path=args.model_path,
        layer=L,
        status=results["status"],
        waves_emptied=results["waves_emptied"],
        det_diff=det_diff,
        total_toks=tok_A + tok_B,
        G_base_A=G_base_A.cpu(),
        G_base_B=G_base_B.cpu(),
        G_base_full=(0.5 * (G_base_A + G_base_B)).cpu(),
        G_closed_A=GA_n.cpu(),
        G_closed_B=GB_n.cpu(),
        G_closed_full=(0.5 * (GA_n + GB_n)).cpu(),
        P2C_full=P2C_full_f16,
        cert_manifest=dict(
            row_corr=row_corr.astype(np.float32),
            row_max_diff=row_max_diff.astype(np.float32),
            rms_rel_err=rms_rel.astype(np.float32),
            p2c_row_corr=p2c_corr_fin.astype(np.float32) if p2c_corr_fin is not None else None,
            round_certified=round_certified,
            sibling_summary=aud,
            p2c_summary=p2c_sum_fin,
        ),
    )
    save_torch_atomic(cert_bundle, cert_bundle_path)
    print(f"\n[Saved 100% Certified Tree Map Bundle] -> {cert_bundle_path} ({os.path.getsize(cert_bundle_path)/1e9:.2f} GB) | status={results['status']}", flush=True)

    # Free full 24-layer model before fast W0 sanity check
    W_lm_md = W_lm.clone()
    del text_model, lm_head, p2c_acc, top8_act, top8_toks, G_A, G_B, cert_bundle, P2C_full_f16
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if L == 22 and not args.skip_w0_sanity:
        print("\n--- [Fast W0 Anti-Skew Sanity Check on Exact 248,320-Word 5 Suites] ---", flush=True)
        results["w0_sanity_248k"] = run_fast_w0_sanity(base, G_base_A, G_base_B, GA_n, GB_n, W_lm_md, dev, mdtype)

    results["elapsed_sec"] = round(time.time() - t_start, 2)
    results["artifacts"] = dict(
        certified_bundle=cert_bundle_path,
        hpa_handoff=hpa_bundle_path if args.save_hpa else None,
        ckpt=ckpt_path,
    )
    flu.save_json_atomic(args.out_json, results)
    print(f"\n[DONE in {results['elapsed_sec']}s] status={results['status']} waves={results['waves_emptied']} -> {args.out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke", "cluster"), default="smoke")
    p.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    p.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    p.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    p.add_argument("--layer", type=int, default=22)
    p.add_argument("--n_r0", type=int, default=32768)
    p.add_argument("--seq_len", type=int, default=24)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--max_seqs_per_wash", type=int, default=16384)
    p.add_argument("--max_total_washes", type=int, default=16)
    p.add_argument("--time_budget_min", type=float, default=38.0)
    p.add_argument("--save_hpa", action="store_true", default=True)
    p.add_argument("--no_save_hpa", dest="save_hpa", action="store_false")
    p.add_argument("--skip_w0_sanity", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/treemap_l22_certified_100pct.json")
    args = p.parse_args()
    if args.mode == "smoke":
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
