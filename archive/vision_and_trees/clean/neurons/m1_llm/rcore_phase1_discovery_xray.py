#!/usr/bin/env python3
"""Phase 1 — Open-Minded Unified Geometric Discovery X-Ray (`Qwen3.5-2B`, Rungs 0..23).

"The Network Is the Answer — What Is the Question?"

Hard Scientific Rules:
  1. Do NOT bake a new peeling formula in advance. Measure a broad, unbiased panel of 26
     100% pure-weight, symmetry-invariant (`D_c`, `Pi`, `Q` invariant, `0.0` determinism,
     ZERO external text) observables across ALL 147,456 switches (`r = 0..23`) of the unified
     Attention + DeltaNet + MLP + Embedding/Exit Origami Mesh.
  2. Separately run strictly READ-ONLY observation-dye experiments on untouched `Qwen3.5-2B`
     (NEVER fed into Phase 2's pure-weight law):
       - Test 1A: Trunk Sharing & Hierarchical Sub-Branching across 5 reasoning families
         (deductive logic, Python code tracing, multi-step argumentation, reading synthesis,
         arithmetic & counting — 300 runs) vs. verified 100%-Teacher-known closed-book facts.
       - Test 1B: Multi-Token Argument Trajectory & Paraphrase-Shifted Attention Placemark Test
         (40 matched paraphrase deduction pairs vs. 40 one-pass trivia runs across generated
         steps `t = 1..T`, tracking cross-token Full-Attention Q/K placemark routing).
       - Test 1C: Population Separation, Depth Distribution (including Rung 23!) & Outlier
         Anatomy against `KnownEncyclopediaThermometer` (250+ closed-book world facts strictly
         verified at `Teacher_Acc == 100%` on BOTH free recall and 10-way same-type choice
         [`10.0%` random baseline], paired with 100% Open-Book Twins) via exact multi-token
         cross-attention causal attribution (`a * dL/da`).
       - Test 1D: Saved Mesh Shard Illumination Check (`Rung 3` single-bridge QK neighborhood
         vs. `All-6-Bridge {3,7,11,15,19,23}` pure-weight QK resonance).

Outputs:
  - `rcore_phase1_discovery_xray.json` (complete quantitative X-ray for inspection before Phase 2)
  - `rcore_phase1_observables.pt`      (compact pure-weight observable table & thermometer metadata)
"""
import argparse
import gc
import json
import math
import os
import re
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

import rcore_stage1_24rung_explorer as s1      # noqa: E402
import rcore_benchmark_and_search as rbs       # noqa: E402
import rcore_whole_model_carver as carver      # noqa: E402


# =============================================================================
# 1. Pure-Math & Statistical Helpers (Zero Scipy, 0.0 Determinism)
# =============================================================================
def set_exact_determinism():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def auroc_binary(scores_pos: torch.Tensor, scores_neg: torch.Tensor) -> float:
    """Exact deterministic Mann-Whitney U AUROC `P(score_pos > score_neg)` without scipy."""
    sp = scores_pos.detach().to(dtype=torch.float64).reshape(-1)
    sn = scores_neg.detach().to(dtype=torch.float64).reshape(-1)
    np_ = int(sp.numel())
    nn_ = int(sn.numel())
    if np_ == 0 or nn_ == 0:
        return 0.5
    all_v = torch.cat([sp, sn], dim=0)
    order = torch.argsort(all_v, stable=True)
    sorted_v = all_v[order]
    n_tot = np_ + nn_
    ranks = torch.empty(n_tot, dtype=torch.float64, device=all_v.device)
    # Tie-aware average ranks (1-based)
    i = 0
    vals_np = sorted_v.cpu().numpy()
    r_np = np.empty(n_tot, dtype=np.float64)
    while i < n_tot:
        j = i + 1
        while j < n_tot and vals_np[j] == vals_np[i]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        r_np[i:j] = avg_r
        i = j
    ranks_orig = np.empty(n_tot, dtype=np.float64)
    ranks_orig[order.cpu().numpy()] = r_np
    sum_pos_ranks = float(ranks_orig[:np_].sum())
    u_stat = sum_pos_ranks - 0.5 * np_ * (np_ + 1)
    return float(u_stat / float(np_ * nn_))


def quantiles_dict(x: torch.Tensor) -> Dict[str, float]:
    xf = x.detach().to(dtype=torch.float64).reshape(-1)
    if xf.numel() == 0:
        return dict(mean=0.0, p10=0.0, p50=0.0, p90=0.0)
    qs = torch.quantile(xf, torch.tensor([0.10, 0.50, 0.90], dtype=torch.float64, device=xf.device))
    return dict(
        mean=round(float(xf.mean().item()), 5),
        p10=round(float(qs[0].item()), 5),
        p50=round(float(qs[1].item()), 5),
        p90=round(float(qs[2].item()), 5),
    )


def grassmann_overlap(H_a: torch.Tensor, H_b: torch.Tensor, k: int = 16) -> float:
    """Mean squared principal cosine `||U_a^T U_b||_F^2 / k` between top-k centered subspaces."""
    Xa = H_a.detach().to(dtype=torch.float64)
    Xb = H_b.detach().to(dtype=torch.float64)
    Xa = Xa - Xa.mean(dim=0, keepdim=True)
    Xb = Xb - Xb.mean(dim=0, keepdim=True)
    Ca = (Xa.T @ Xa) / float(max(1, Xa.shape[0]))
    Cb = (Xb.T @ Xb) / float(max(1, Xb.shape[0]))
    Ca = 0.5 * (Ca + Ca.T)
    Cb = 0.5 * (Cb + Cb.T)
    eva, Va = torch.linalg.eigh(Ca)
    evb, Vb = torch.linalg.eigh(Cb)
    ka = min(k, Va.shape[1])
    Ua = Va[:, -ka:]
    Ub = Vb[:, -ka:]
    overlap = float((Ua.T @ Ub).pow(2).sum().item()) / float(max(1, ka))
    return max(0.0, min(1.0, overlap))


# =============================================================================
# 2. Pure-Weight Unified Attention-Mesh Observable Panel (26 Symmetry-Invariant Axes!)
# =============================================================================
OBSERVABLE_NAMES: Tuple[str, ...] = (
    # Group 1: Hierarchical Trunk & Sub-Branch Geometry
    "canyon_write_align",         # 0: alignment of w_dir with global condensed canyon P_canyon
    "canyon_facet_align",         # 1: alignment of incoming active facet f_dir with P_canyon
    "local_spine_align",          # 2: alignment of w_dir with rung's own active manifold C_cen[r]
    "downstream_tree_reuse",      # 3: causal downstream parent_open + |veto| + |skip| edge mass (unit-mean)
    "upstream_parent_push",       # 4: causal incoming push from upstream parents + vetoes (unit-mean)
    "subbranch_trunk_anchor",     # 5: causal-push-weighted trunk alignment of upstream parents!
    # Group 2: Cross-Token Attention Placemark & Thought-Splitting Coupling
    "placemark_qk_fullattn",      # 6: w_dir coupling into downstream Full-Attn Q/K/AttnGate (r' > r)
    "placemark_qk_deltanet",      # 7: w_dir coupling into downstream DeltaNet Q/K/a/b state-gates (r' > r)
    "thought_v_fullattn",         # 8: w_dir coupling into downstream Full-Attn V storage (r' > r)
    "thought_vz_deltanet",        # 9: w_dir coupling into downstream DeltaNet V/z storage (r' > r)
    "downstream_mlp_gate_write",  # 10: w_dir coupling into downstream MLP gates Wg (r' > r)
    "placemark_ov_read_fullattn", # 11: (g_dir, u_dir) coupling from upstream+same-rung Full-Attn OV (r' <= r, incl R23!)
    "placemark_ov_read_deltanet", # 12: (g_dir, u_dir) coupling from upstream+same-rung DeltaNet OV (r' <= r)
    "bridge_read_to_lex_ratio",   # 13: cross-token OV read coupling / static embed_tokens RMS read coupling!
    # Group 3: Input-Read & Output-Exit Lexical Spikiness vs. Internal Routing
    "read_gate_emb_crest",        # 14: max_v |E_valid[v] . g_dir| / rms_v (input trigger word spikiness!)
    "read_up_emb_crest",          # 15: max_v |E_valid[v] . u_dir| / rms_v (input message word spikiness!)
    "read_gate_emb_log_eff",      # 16: log(effective # positive input words activating gate g_dir)
    "exit_crest",                 # 17: max_v |W_lm_sc[v] . w_dir| / exit_rms (output word spikiness!)
    "exit_log_eff_pos",           # 18: log(effective # positive output words pushed by w_dir)
    "internal_to_exit_ratio",     # 19: total internal operator coupling (write + OV read) / exit_rms!
    # Group 4: Local Cloud vs. Stream Dispersion & Twin/Rival Geometry
    "open_rate",                  # 20: pure-weight switch open fraction across dictionary manifold
    "pos_gate_cleanliness",       # 21: fraction of neuron energy in positive open pole (g_pre > 0)
    "cone_cohesion",              # 22: incoming active cone directional tightness
    "twin_coherence",             # 23: mean top-16 same-rung twin firing correlation
    "rival_strength",             # 24: mean top-16 opposing-switch rival strength under shared parents
    "twin_write_tangent_align",   # 25: twin-weighted outgoing write cosine |w_i^T w_j| (stream vs scattered cloud!)
)


@torch.no_grad()
def build_unified_weight_gram_operators(
    rungs_weights: List[Dict[str, torch.Tensor]],
    d: int,
    dev: torch.device,
) -> Dict[str, List[Optional[torch.Tensor]]]:
    """Build exact `D_c / Pi / Q` & head-scale invariant `(d, d)` Gram operators from frozen weights!

    Works identically on real `Qwen3.5-2B` layers and synthetic self-test modules:
      - Full-Attention QK+Gate write target `G_qk_fa[r]`: sum over heads of Frobenius-normalized
        `(W_q_addr_sc, W_k_sc, W_q_gate_sc)` (respecting `q_norm` & `k_norm` scale invariance!).
      - Full-Attention V write target `G_v_fa[r]`: Frobenius-normalized `W_v_sc`.
      - Full-Attention end-to-end OV cross-token readout `G_ov_fa[r]`: sum over query heads `h` of
        `B_{ov,h} B_{ov,h}^T / ||B_{ov,h}||_F^2` where `B_{ov,h} = W_{o,h} @ W_{v, kv(h), sc}`
        (100% invariant to `W_v -> alpha W_v, W_o -> W_o / alpha` AND highway rotation `Q`!).
      - DeltaNet Q/K/a/b state-routing target `G_qkab_dn[r]`, V/z target `G_vz_dn[r]`, and
        end-to-end OV readout `G_ov_dn[r]`.
      - MLP Gate target `G_mlp_gate[r]`: Frobenius-normalized `Wg_sc^T Wg_sc`.
    """
    n_rungs = len(rungs_weights)
    G_qk_fa: List[torch.Tensor] = []
    G_v_fa: List[torch.Tensor] = []
    G_ov_fa: List[torch.Tensor] = []
    G_qkab_dn: List[torch.Tensor] = []
    G_vz_dn: List[torch.Tensor] = []
    G_ov_dn: List[torch.Tensor] = []
    G_mlp_gate: List[torch.Tensor] = []

    def _frob_gram(W: torch.Tensor) -> torch.Tensor:
        """Scale-free `(d, d)` Gram `(W^T W) / ||W||_F^2 * d` so isotropic unit vector has E[u^T G u] == 1.0!"""
        Wf = W.to(device=dev, dtype=torch.float64)
        n2 = float(Wf.pow(2).sum().item())
        if n2 <= 1e-30:
            return torch.zeros((d, d), dtype=torch.float64, device=dev)
        G = (Wf.T @ Wf) * (float(d) / n2)
        return 0.5 * (G + G.T)

    for r in range(n_rungs):
        rw = rungs_weights[r]
        gamma_in = rw["gamma_in"].to(device=dev, dtype=torch.float64)    # (d,)
        gamma_mlp = rw["gamma_mlp"].to(device=dev, dtype=torch.float64)  # (d,)

        # MLP Gate operator (per-row normalized so no single loud neuron dominates, or Frobenius-normalized?
        #Wait: row-normalizing each `Wg[m] * gamma_mlp` makes G_mlp_gate 100% invariant to any row scaling of Wg too!)
        Wg_sc = rw["Wg"].to(device=dev, dtype=torch.float64) * gamma_mlp.unsqueeze(0)
        Wg_unit = Wg_sc / Wg_sc.norm(dim=1, keepdim=True).clamp_min(1e-18)
        G_mg = (Wg_unit.T @ Wg_unit) * (float(d) / float(Wg_unit.shape[0]))
        G_mlp_gate.append(0.5 * (G_mg + G_mg.T))

        z_zero = torch.zeros((d, d), dtype=torch.float64, device=dev)
        if rw["mixer_type"] == "full_attention":
            hd = int(rw["hd"])
            H_q = int(rw["H_q"])
            H_kv = int(rw["H_kv"])
            kv_g = H_q // H_kv
            Wq_all = rw["Wq"].to(device=dev, dtype=torch.float64) * gamma_in.unsqueeze(0)  # (H_q*2*hd, d)
            Wk_all = rw["Wk"].to(device=dev, dtype=torch.float64) * gamma_in.unsqueeze(0)  # (H_kv*hd, d)
            Wv_all = rw["Wv"].to(device=dev, dtype=torch.float64) * gamma_in.unsqueeze(0)  # (H_kv*hd, d)
            Wo_all = rw["Wo"].to(device=dev, dtype=torch.float64)                          # (d, H_q*hd)
            qn_g = (1.0 + rw["q_norm_w"].to(device=dev, dtype=torch.float64))              # (hd,)
            kn_g = (1.0 + rw["k_norm_w"].to(device=dev, dtype=torch.float64))              # (hd,)

            Wq_3 = Wq_all.view(H_q, 2 * hd, d)
            Wq_addr = Wq_3[:, :hd, :] * qn_g.view(1, hd, 1)
            Wq_gate = Wq_3[:, hd:, :]
            Wk_3 = Wk_all.view(H_kv, hd, d) * kn_g.view(1, hd, 1)
            Wv_3 = Wv_all.view(H_kv, hd, d)
            Wo_3 = Wo_all.view(d, H_q, hd)

            acc_qk = torch.zeros((d, d), dtype=torch.float64, device=dev)
            for h in range(H_q):
                acc_qk.add_(_frob_gram(Wq_addr[h]))
                acc_qk.add_(0.5 * _frob_gram(Wq_gate[h]))
            for g in range(H_kv):
                acc_qk.add_(_frob_gram(Wk_3[g]))
            G_qk_fa.append(acc_qk / float(1.5 * H_q + H_kv))

            acc_v = torch.zeros((d, d), dtype=torch.float64, device=dev)
            for g in range(H_kv):
                acc_v.add_(_frob_gram(Wv_3[g]))
            G_v_fa.append(acc_v / float(H_kv))

            # Exact head-scale-invariant end-to-end OV operator `B_{ov,h} = Wo[:, h, :] @ Wv[h // kv_g]`!
            acc_ov = torch.zeros((d, d), dtype=torch.float64, device=dev)
            for h in range(H_q):
                B_ov = Wo_3[:, h, :] @ Wv_3[h // kv_g]  # (d, d): maps input highway -> output highway!
                # Note B_ov.T maps output-read direction g_dir -> input highway, so g_dir^T (B_ov B_ov^T) g_dir!
                acc_ov.add_(_frob_gram(B_ov.T))
            G_ov_fa.append(acc_ov / float(H_q))

            G_qkab_dn.append(z_zero)
            G_vz_dn.append(z_zero)
            G_ov_dn.append(z_zero)
        else:
            H_k = int(rw["H_k"])
            H_v = int(rw["H_v"])
            dk = int(rw["dk"])
            dv = int(rw["dv"])
            kv_rep = H_v // H_k
            k_dim = H_k * dk
            v_dim = H_v * dv

            Wqkv = rw["Wqkv"].to(device=dev, dtype=torch.float64) * gamma_in.unsqueeze(0)
            cw_sum = rw["conv_w"].to(device=dev, dtype=torch.float64).abs().pow(2).sum(dim=-1).sqrt()  # (2*k_dim+v_dim,)
            Wqkv_c = Wqkv * cw_sum.unsqueeze(1)
            Wq_dn = Wqkv_c[:k_dim].view(H_k, dk, d)
            Wk_dn = Wqkv_c[k_dim:2 * k_dim].view(H_k, dk, d)
            Wv_dn = Wqkv_c[2 * k_dim:].view(H_v, dv, d)
            Wz_dn = (rw["Wz"].to(device=dev, dtype=torch.float64) * gamma_in.unsqueeze(0)).view(H_v, dv, d)
            Wa_dn = rw["Wa"].to(device=dev, dtype=torch.float64) * gamma_in.unsqueeze(0)  # (H_v, d)
            Wb_dn = rw["Wb"].to(device=dev, dtype=torch.float64) * gamma_in.unsqueeze(0)  # (H_v, d)
            Wo_dn = rw["Wout"].to(device=dev, dtype=torch.float64).view(d, H_v, dv)
            dn_nw = rw["dn_norm_w"].to(device=dev, dtype=torch.float64)                   # (dv,)

            acc_qkab = torch.zeros((d, d), dtype=torch.float64, device=dev)
            for g in range(H_k):
                acc_qkab.add_(_frob_gram(Wq_dn[g]))
                acc_qkab.add_(_frob_gram(Wk_dn[g]))
            acc_qkab.add_(_frob_gram(Wa_dn))
            acc_qkab.add_(_frob_gram(Wb_dn))
            G_qkab_dn.append(acc_qkab / float(2 * H_k + 2))

            acc_vz = torch.zeros((d, d), dtype=torch.float64, device=dev)
            for hv in range(H_v):
                acc_vz.add_(_frob_gram(Wv_dn[hv]))
                acc_vz.add_(_frob_gram(Wz_dn[hv]))
            G_vz_dn.append(acc_vz / float(2 * H_v))

            acc_ov = torch.zeros((d, d), dtype=torch.float64, device=dev)
            for hv in range(H_v):
                Wv_u = Wv_dn[hv] / Wv_dn[hv].norm().clamp_min(1e-18)
                Wo_s = Wo_dn[:, hv, :] * dn_nw.unsqueeze(0)
                B_ov = Wo_s @ Wv_u  # (d, d), invariant to Wv head scaling due to RMSNormGated!
                acc_ov.add_(_frob_gram(B_ov.T))
            G_ov_dn.append(acc_ov / float(H_v))

            G_qk_fa.append(z_zero)
            G_v_fa.append(z_zero)
            G_ov_fa.append(z_zero)

    # Suffix sums (r' > r for outgoing writes) and Prefix-inclusive sums (r' <= r for incoming reads!)
    # Store compact float32 on CPU (~1.1 GB total across all 7x24 matrices) and cast per-rung on GPU!
    def _suffix_mean(lst: List[torch.Tensor], active_flags: List[bool]) -> List[Optional[torch.Tensor]]:
        out: List[Optional[torch.Tensor]] = [None] * n_rungs
        acc = torch.zeros((d, d), dtype=torch.float64, device=dev)
        cnt = 0
        for r in range(n_rungs - 1, -1, -1):
            if cnt > 0:
                out[r] = (acc / float(cnt)).to(dtype=(torch.float64 if dev.type == "cpu" else torch.float32)).cpu()
            if active_flags[r]:
                acc.add_(lst[r])
                cnt += 1
        return out

    def _prefix_incl_mean(lst: List[torch.Tensor], active_flags: List[bool]) -> List[Optional[torch.Tensor]]:
        out: List[Optional[torch.Tensor]] = [None] * n_rungs
        acc = torch.zeros((d, d), dtype=torch.float64, device=dev)
        cnt = 0
        for r in range(n_rungs):
            if active_flags[r]:
                acc.add_(lst[r])
                cnt += 1
            if cnt > 0:
                out[r] = (acc / float(cnt)).to(dtype=(torch.float64 if dev.type == "cpu" else torch.float32)).cpu()
        return out

    is_fa = [rw["mixer_type"] == "full_attention" for rw in rungs_weights]
    is_dn = [rw["mixer_type"] != "full_attention" for rw in rungs_weights]
    is_all = [True] * n_rungs

    res_grams = dict(
        suf_qk_fa=_suffix_mean(G_qk_fa, is_fa),
        suf_v_fa=_suffix_mean(G_v_fa, is_fa),
        suf_qkab_dn=_suffix_mean(G_qkab_dn, is_dn),
        suf_vz_dn=_suffix_mean(G_vz_dn, is_dn),
        suf_mlp_gate=_suffix_mean(G_mlp_gate, is_all),
        pre_ov_fa=_prefix_incl_mean(G_ov_fa, is_fa),
        pre_ov_dn=_prefix_incl_mean(G_ov_dn, is_dn),
    )
    del G_qk_fa, G_v_fa, G_ov_fa, G_qkab_dn, G_vz_dn, G_ov_dn, G_mlp_gate
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res_grams


@torch.no_grad()
def _vocab_projection_stats(
    U_dirs: torch.Tensor,         # (d, K) float64 unit directions
    W_vocab: torch.Tensor,        # (V, d) float32/bf16 (stays in-place on GPU or CPU, ZERO copy!)
    dev: torch.device,
    bs_vocab: int = 4096,
    col_scale: Optional[torch.Tensor] = None,  # optional (d,) scale (e.g. `1 + final_norm.weight`) folded into U_dirs!
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `(rms, eff_pos, crest)` of `(W_vocab * col_scale) @ U_dirs` across all V rows (0-copy!)."""
    V = W_vocab.shape[0]
    K = U_dirs.shape[1]
    use_f64 = (dev.type == "cpu" or V <= 4096)
    U_eff = U_dirs if col_scale is None else (U_dirs * col_scale.to(device=U_dirs.device, dtype=torch.float64).unsqueeze(1))
    U_mm = U_eff.to(device=dev, dtype=torch.float64 if use_f64 else W_vocab.dtype)

    sum_z2 = torch.zeros(K, dtype=torch.float64, device=dev)
    sum_zp2 = torch.zeros(K, dtype=torch.float64, device=dev)
    sum_zp4 = torch.zeros(K, dtype=torch.float64, device=dev)
    max_abs = torch.zeros(K, dtype=torch.float64, device=dev)

    for st in range(0, V, bs_vocab):
        ed = min(V, st + bs_vocab)
        Wb = W_vocab[st:ed].to(device=dev, dtype=U_mm.dtype)
        Z = (Wb @ U_mm).double() if use_f64 else (Wb @ U_mm).float()
        Z2 = Z.pow(2)
        sum_z2.add_(Z2.double().sum(dim=0))
        max_abs = torch.maximum(max_abs, Z.abs().max(dim=0).values.double())
        Zp = F.relu(Z)
        Zp2 = Zp.pow(2)
        sum_zp2.add_(Zp2.double().sum(dim=0))
        sum_zp4.add_(Zp2.pow(2).double().sum(dim=0))

    rms = (sum_z2 / float(max(1, V))).clamp_min(1e-24).sqrt()
    eff_pos = (sum_zp2.pow(2) / sum_zp4.clamp_min(1e-30)).clamp_min(1.0)
    crest = max_abs / rms.clamp_min(1e-18)
    return rms, eff_pos, crest


@torch.no_grad()
def compute_all_pure_weight_observables(
    shards: List[Dict],
    rungs_weights: List[Dict[str, torch.Tensor]],
    W_emb_valid: torch.Tensor,      # (V, d)
    W_lm_valid: torch.Tensor,       # (V, d)
    dev: torch.device = torch.device("cpu"),
    rms_eps: float = 1e-6,
    lm_col_scale: Optional[torch.Tensor] = None,  # optional (d,) = 1 + final_norm.weight
) -> Tuple[torch.Tensor, Dict]:
    """Compute `(n_rungs, M, 26)` pure-weight observable tensor strictly from frozen weights & shards.

    Zero-copy streaming across rungs: `< 3 GB` CPU RAM and `< 6 GB` GPU VRAM on `Qwen3.5-2B`!
    """
    t0 = time.perf_counter()
    n_rungs = len(shards)
    d = int(rungs_weights[0]["Wd"].shape[0])
    M = int(rungs_weights[0]["Wd"].shape[1])

    # 1) Global Canyon Projector P_canyon (streamed in two lightweight passes, ZERO 24x(d,M) copies!)
    cen_eff_ranks: List[float] = []
    C_cen_cpu_list: List[torch.Tensor] = []
    for r in range(n_rungs):
        sh = shards[r]
        H = sh["h_facets_fp16"].to(device=dev, dtype=torch.float64)
        pi = sh["pi_facets_f32"].to(device=dev, dtype=torch.float64).clamp_min(0.0)
        pi = pi / pi.sum().clamp_min(1e-24)
        H_u = H / (H.pow(2).mean(dim=-1, keepdim=True) + rms_eps).sqrt()
        H_cen = H_u - (pi.unsqueeze(1) * H_u).sum(dim=0, keepdim=True)
        Hw = H_cen * pi.sqrt().unsqueeze(1)
        C_cen = 0.5 * ((Hw.T @ Hw) + (Hw.T @ Hw).T)
        C_cen_cpu_list.append(C_cen.cpu())
        if isinstance(sh.get("summary"), dict) and "cen_eff_rank" in sh["summary"]:
            cen_eff_ranks.append(float(sh["summary"]["cen_eff_rank"]))
        else:
            ev = torch.linalg.eigvalsh(C_cen).clamp_min(0.0)
            cen_eff_ranks.append(float((ev.sum().pow(2) / ev.pow(2).sum().clamp_min(1e-30)).item()))

    med_rk = float(np.median(cen_eff_ranks))
    canyon_rungs = [r for r in range(n_rungs) if cen_eff_ranks[r] <= med_rk + 1e-9] or list(range(n_rungs))
    C_can = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for r in canyon_rungs:
        Cr_d = C_cen_cpu_list[r].to(device=dev)
        tr = float(Cr_d.diagonal().sum().item())
        if tr > 1e-24:
            C_can.add_(Cr_d / tr)
    C_can = 0.5 * ((C_can / float(len(canyon_rungs))) + (C_can / float(len(canyon_rungs))).T)
    lam_c, U_c = torch.linalg.eigh(C_can)
    lam_c = lam_c.clamp_min(0.0)
    pos_c = lam_c > 1e-18
    mean_c = float(lam_c[pos_c].mean().item()) if pos_c.any() else 1.0
    P_canyon = (U_c * (lam_c / (lam_c + mean_c)).unsqueeze(0)) @ U_c.T
    P_canyon = 0.5 * (P_canyon + P_canyon.T)

    # 2) Unified Weight Gram Operators (~1.1 GB compact CPU RAM)
    grams = build_unified_weight_gram_operators(rungs_weights, d=d, dev=dev)

    # 3) Precompute ONLY 1D `(M,)` canyon_w_per_rung (0 bytes of 24x(d,M) W_dir storage!)
    canyon_w_per_rung: List[torch.Tensor] = []
    for r in range(n_rungs):
        Wd64 = rungs_weights[r]["Wd"].to(device=dev, dtype=torch.float64)
        W_dir = Wd64 / Wd64.norm(dim=0, keepdim=True).clamp_min(1e-18)
        cw = (W_dir * (P_canyon @ W_dir)).sum(dim=0).clamp(0.0, 1.0)
        canyon_w_per_rung.append(cw)
        del Wd64, W_dir

    # 4) Directed Downstream Tree Reuse & Upstream Trunk-Anchored Parent Attachment
    ds_tree = [torch.zeros(M, dtype=torch.float64, device=dev) for _ in range(n_rungs)]
    up_push = [torch.zeros(M, dtype=torch.float64, device=dev) for _ in range(n_rungs)]
    up_trunk_anchor = [torch.zeros(M, dtype=torch.float64, device=dev) for _ in range(n_rungs)]

    for r in range(1, n_rungs):
        sh = shards[r]
        num_anc = torch.zeros(M, dtype=torch.float64, device=dev)
        den_anc = torch.zeros(M, dtype=torch.float64, device=dev)

        if sh.get("parent_open_idx") is not None and sh.get("parent_open_val") is not None:
            pi_idx = sh["parent_open_idx"].to(device=dev, dtype=torch.long)     # (M, K)
            pv_val = sh["parent_open_val"].to(device=dev, dtype=torch.float64).clamp_min(0.0)
            ds_tree[r - 1].scatter_add_(0, pi_idx.reshape(-1), pv_val.reshape(-1))
            up_push[r].add_(pv_val.sum(dim=1))
            p_cw = canyon_w_per_rung[r - 1][pi_idx]
            num_anc.add_((pv_val * p_cw).sum(dim=1))
            den_anc.add_(pv_val.sum(dim=1))

        if sh.get("parent_veto_idx") is not None and sh.get("parent_veto_val") is not None:
            vi_idx = sh["parent_veto_idx"].to(device=dev, dtype=torch.long)
            vv_val = sh["parent_veto_val"].to(device=dev, dtype=torch.float64).abs()
            ds_tree[r - 1].scatter_add_(0, vi_idx.reshape(-1), vv_val.reshape(-1))
            up_push[r].add_(vv_val.sum(dim=1))
            v_cw = canyon_w_per_rung[r - 1][vi_idx]
            num_anc.add_((vv_val * v_cw).sum(dim=1))
            den_anc.add_(vv_val.sum(dim=1))

        if sh.get("global_parent_rungs") is not None and sh.get("global_parent_idx") is not None:
            gr = sh["global_parent_rungs"].to(device=dev, dtype=torch.long)
            gi = sh["global_parent_idx"].to(device=dev, dtype=torch.long)
            gv = sh["global_parent_val"].to(device=dev, dtype=torch.float64).abs()
            up_push[r].add_(gv.sum(dim=1))
            for rp in range(r):
                m = (gr == rp)
                if m.any():
                    ds_tree[rp].scatter_add_(0, gi[m], gv[m])
                    gp_cw = canyon_w_per_rung[rp][gi.clamp(0, M - 1)]
                    num_anc.add_((gv * gp_cw * m.double()).sum(dim=1))
                    den_anc.add_((gv * m.double()).sum(dim=1))

        up_trunk_anchor[r] = torch.where(
            den_anc > 1e-18,
            num_anc / den_anc.clamp_min(1e-18),
            canyon_w_per_rung[r],
        )
    up_trunk_anchor[0] = canyon_w_per_rung[0].clone()

    # 5) Assemble All 26 Pure-Weight Observables Per Rung (zero persistent 2D copies!)
    obs_out = torch.zeros((n_rungs, M, len(OBSERVABLE_NAMES)), dtype=torch.float32)

    def _chunk_mean_sq(W: torch.Tensor, c_sc: Optional[torch.Tensor] = None) -> float:
        acc_s = 0.0
        V_w, d_w = W.shape
        cs = None if c_sc is None else c_sc.to(device=dev, dtype=torch.float32).unsqueeze(0)
        for st in range(0, V_w, 8192):
            ed = min(V_w, st + 8192)
            wb = W[st:ed].to(device=dev, dtype=torch.float32)
            if cs is not None:
                wb = wb * cs
            acc_s += float(wb.pow(2).sum().item())
        return (acc_s / float(max(1, V_w * d_w))) ** 0.5

    emb_iso = _chunk_mean_sq(W_emb_valid, None)
    ex_iso = _chunk_mean_sq(W_lm_valid, lm_col_scale)

    def _qform(U: torch.Tensor, G_cpu: Optional[torch.Tensor]) -> torch.Tensor:
        if G_cpu is None:
            return torch.zeros(U.shape[1], dtype=torch.float64, device=dev)
        G = G_cpu.to(device=dev, dtype=torch.float64)
        return (U * (G @ U)).sum(dim=0).clamp_min(0.0).sqrt()

    def _unit_mean(v: torch.Tensor) -> torch.Tensor:
        m = float(v.mean().item())
        return (v / m) if m > 1e-24 else torch.zeros_like(v)

    for r in range(n_rungs):
        sh = shards[r]
        rw = rungs_weights[r]
        Wd64 = rw["Wd"].to(device=dev, dtype=torch.float64)
        W_dir = Wd64 / Wd64.norm(dim=0, keepdim=True).clamp_min(1e-18)           # (d, M)
        del Wd64

        H = sh["h_facets_fp16"].to(device=dev, dtype=torch.float64)
        pi = sh["pi_facets_f32"].to(device=dev, dtype=torch.float64).clamp_min(0.0)
        pi = pi / pi.sum().clamp_min(1e-24)
        H_u = H / (H.pow(2).mean(dim=-1, keepdim=True) + rms_eps).sqrt()
        H_cen = H_u - (pi.unsqueeze(1) * H_u).sum(dim=0, keepdim=True)
        F_dir = (H_cen / H_cen.norm(dim=-1, keepdim=True).clamp_min(1e-18)).T    # (d, M)
        del H, H_u, H_cen

        C_cen_r = C_cen_cpu_list[r].to(device=dev, dtype=torch.float64)
        ev_r, Vc_r = torch.linalg.eigh(C_cen_r)
        ev_r = ev_r.clamp_min(0.0)
        pos_m = ev_r > 1e-18
        m_ev = float(ev_r[pos_m].mean().item()) if pos_m.any() else 1.0
        P_loc_r = (Vc_r * (ev_r / (ev_r + m_ev)).unsqueeze(0)) @ Vc_r.T
        P_loc_r = 0.5 * (P_loc_r + P_loc_r.T)
        del C_cen_r, Vc_r

        gamma_mlp = rw["gamma_mlp"].to(device=dev, dtype=torch.float64)         # (d,)
        Wg_sc = rw["Wg"].to(device=dev, dtype=torch.float64) * gamma_mlp.unsqueeze(0)
        Wu_sc = rw["Wu"].to(device=dev, dtype=torch.float64) * gamma_mlp.unsqueeze(0)
        G_dir = (Wg_sc / Wg_sc.norm(dim=1, keepdim=True).clamp_min(1e-18)).T    # (d, M)
        U_dir = (Wu_sc / Wu_sc.norm(dim=1, keepdim=True).clamp_min(1e-18)).T    # (d, M)
        del Wg_sc, Wu_sc

        # Group 1
        canyon_w = canyon_w_per_rung[r]
        canyon_f = (F_dir * (P_canyon @ F_dir)).sum(dim=0).clamp(0.0, 1.0)
        loc_sp = (W_dir * (P_loc_r @ W_dir)).sum(dim=0).clamp(0.0, 1.0)
        del F_dir, P_loc_r
        ds_tr_n = _unit_mean(ds_tree[r])
        up_pu_n = _unit_mean(up_push[r]) if r > 0 else torch.ones(M, dtype=torch.float64, device=dev)
        sub_anc = up_trunk_anchor[r]

        # Group 2: Outgoing write & Incoming OV read couplings
        qk_fa = _qform(W_dir, grams["suf_qk_fa"][r])
        qk_dn = _qform(W_dir, grams["suf_qkab_dn"][r])
        v_fa = _qform(W_dir, grams["suf_v_fa"][r])
        vz_dn = _qform(W_dir, grams["suf_vz_dn"][r])
        mg_wr = _qform(W_dir, grams["suf_mlp_gate"][r])

        ov_fa_g = _qform(G_dir, grams["pre_ov_fa"][r])
        ov_fa_u = _qform(U_dir, grams["pre_ov_fa"][r])
        ov_fa = 0.5 * (ov_fa_g + ov_fa_u)

        ov_dn_g = _qform(G_dir, grams["pre_ov_dn"][r])
        ov_dn_u = _qform(U_dir, grams["pre_ov_dn"][r])
        ov_dn = 0.5 * (ov_dn_g + ov_dn_u)

        # Group 3: Exact Dictionary Read & Exit Projections (0-copy in-place!)
        emb_rms_g, emb_ep_g, rg_crest = _vocab_projection_stats(G_dir, W_emb_valid, dev=dev)
        emb_rms_u, _, ru_crest = _vocab_projection_stats(U_dir, W_emb_valid, dev=dev)
        del G_dir, U_dir
        rg_log_ep = emb_ep_g.clamp_min(1.0).log()

        ex_rms, ex_ep, ex_crest = _vocab_projection_stats(W_dir, W_lm_valid, dev=dev, col_scale=lm_col_scale)
        ex_log_ep = ex_ep.clamp_min(1.0).log()

        emb_rms_mean = 0.5 * (emb_rms_g + emb_rms_u)
        rel_emb_read = emb_rms_mean / max(1e-18, emb_iso)
        rel_ex_write = ex_rms / max(1e-18, ex_iso)

        bridge_read_tot = ov_fa + ov_dn
        bridge_read_to_lex = bridge_read_tot / rel_emb_read.clamp_min(1e-12)
        internal_tot = qk_fa + qk_dn + v_fa + vz_dn + mg_wr + bridge_read_tot
        int_to_exit = internal_tot / rel_ex_write.clamp_min(1e-12)

        # Group 4: Switch & Twin/Rival Stream Dispersion
        open_rate = sh["neuron_open_rate_f32"].to(device=dev, dtype=torch.float64)
        pos_clean = sh["neuron_pos_energy_frac_f32"].to(device=dev, dtype=torch.float64)
        cone_coh = sh["neuron_cone_cohesion_f32"].to(device=dev, dtype=torch.float64)

        if sh.get("twin_top_val") is not None and sh.get("twin_top_idx") is not None:
            kt = min(16, int(sh["twin_top_val"].shape[1]))
            tv = sh["twin_top_val"][:, :kt].to(device=dev, dtype=torch.float64).clamp_min(0.0)
            ti = sh["twin_top_idx"][:, :kt].to(device=dev, dtype=torch.long).clamp(0, M - 1)
            twin_coh = tv.mean(dim=1)
            # Twin outgoing write tangent alignment: `sum_k tv[i,k] * |w_i^T w_{ti[i,k]}| / sum_k tv[i,k]`
            # Compute chunked in float32/float64 cleanly without giant (d, M, kt) allocation!
            tw_align = torch.zeros(M, dtype=torch.float64, device=dev)
            W_T = W_dir.T  # (M, d)
            for st_m in range(0, M, 512):
                ed_m = min(M, st_m + 512)
                wi = W_T[st_m:ed_m].unsqueeze(1)          # (B_m, 1, d)
                wj = W_T[ti[st_m:ed_m]]                   # (B_m, kt, d)
                dots = (wi * wj).sum(dim=-1).abs()        # (B_m, kt)
                w_tv = tv[st_m:ed_m]
                den_t = w_tv.sum(dim=1)
                tw_align[st_m:ed_m] = torch.where(
                    den_t > 1e-12, (w_tv * dots).sum(dim=1) / den_t.clamp_min(1e-12), dots.mean(dim=1)
                )
        else:
            twin_coh = torch.zeros(M, dtype=torch.float64, device=dev)
            tw_align = torch.zeros(M, dtype=torch.float64, device=dev)

        if sh.get("rival_top_val") is not None:
            kr = min(16, int(sh["rival_top_val"].shape[1]))
            rival_str = sh["rival_top_val"][:, :kr].to(device=dev, dtype=torch.float64).clamp_min(0.0).mean(dim=1)
        else:
            rival_str = torch.zeros(M, dtype=torch.float64, device=dev)

        cols = [
            canyon_w, canyon_f, loc_sp, ds_tr_n, up_pu_n, sub_anc,
            qk_fa, qk_dn, v_fa, vz_dn, mg_wr, ov_fa, ov_dn, bridge_read_to_lex,
            rg_crest, ru_crest, rg_log_ep, ex_crest, ex_log_ep, int_to_exit,
            open_rate, pos_clean, cone_coh, twin_coh, rival_str, tw_align,
        ]
        assert len(cols) == len(OBSERVABLE_NAMES)
        obs_out[r] = torch.stack([c.float().cpu() for c in cols], dim=-1)

    meta = dict(
        observable_names=list(OBSERVABLE_NAMES),
        canyon_rungs=canyon_rungs,
        median_cen_eff_rank=round(med_rk, 2),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    return obs_out, meta


# =============================================================================
# 3. Deterministic Observation-Dye Suites (400 Homogeneous Encyclopedia + 300 Reasoning + 40 Paraphrase Pairs)
# =============================================================================
def build_homogeneous_encyclopedia_pool() -> List[Dict]:
    """Build 400 unambiguous closed-book world facts across 10 strictly homogeneous answer-type groups!

    Why homogeneous `foil_group` matters:
      Every question in `foil_group == g` is paired with 9 deterministic foils drawn STRICTLY from
      other answers in `foil_group == g` (e.g. capital -> 9 other capitals, element symbol -> 9 other
      1-2 letter element symbols, 4-digit year -> 9 other 4-digit years, author -> 9 other authors).
      Grammar/type elimination is 0% — true encyclopedia oblivion drops 10-way accuracy straight toward 10.0%!
    """
    raw: List[Tuple[str, str, str, str]] = []

    # 1) 45 Sovereign World Capitals (`foil_group = "capital"`)
    capitals = [
        ("Japan", "Tokyo", "Tokyo on Honshu serves as the modern national capital of Japan."),
        ("Australia", "Canberra", "Canberra was purpose-built inland as the federal capital of Australia."),
        ("Canada", "Ottawa", "Ottawa in eastern Ontario serves as the national capital of Canada."),
        ("Brazil", "Brasilia", "Brasilia became the planned federal capital of Brazil in 1960."),
        ("Egypt", "Cairo", "Cairo near the Nile Delta is the capital city of Egypt."),
        ("Kenya", "Nairobi", "Nairobi in the central highlands serves as the capital city of Kenya."),
        ("Turkey", "Ankara", "Ankara in central Anatolia is the capital city of Turkey."),
        ("Switzerland", "Bern", "Bern serves as the federal seat and de facto capital of Switzerland."),
        ("New Zealand", "Wellington", "Wellington on the Cook Strait is the capital city of New Zealand."),
        ("Morocco", "Rabat", "Rabat on the Atlantic coast is the national capital of Morocco."),
        ("Nigeria", "Abuja", "Abuja in the center of the country is the federal capital of Nigeria."),
        ("Norway", "Oslo", "Oslo at the head of the Oslofjord is the capital of Norway."),
        ("Iceland", "Reykjavik", "Reykjavik on the southwest coast is the capital of Iceland."),
        ("Finland", "Helsinki", "Helsinki on the Gulf of Finland is the capital of Finland."),
        ("Portugal", "Lisbon", "Lisbon at the mouth of the Tagus River is the capital of Portugal."),
        ("Thailand", "Bangkok", "Bangkok along the Chao Phraya River is the capital of Thailand."),
        ("Argentina", "Buenos Aires", "Buenos Aires on the Rio de la Plata is the capital of Argentina."),
        ("Peru", "Lima", "Lima along the Pacific coast is the modern capital city of Peru."),
        ("South Korea", "Seoul", "Seoul on the Han River is the national capital of South Korea."),
        ("Poland", "Warsaw", "Warsaw along the Vistula River is the modern capital of Poland."),
        ("Germany", "Berlin", "Berlin in northeastern Germany serves as the nation's capital city."),
        ("Italy", "Rome", "Rome on the Tiber River is the historic and modern capital of Italy."),
        ("Spain", "Madrid", "Madrid in central Iberia serves as the national capital of Spain."),
        ("Greece", "Athens", "Athens in Attica is the historic and modern capital of Greece."),
        ("Sweden", "Stockholm", "Stockholm spread across fourteen islands is the capital of Sweden."),
        ("Denmark", "Copenhagen", "Copenhagen on Zealand island is the national capital of Denmark."),
        ("Ireland", "Dublin", "Dublin at the mouth of the River Liffey is the capital of Ireland."),
        ("Austria", "Vienna", "Vienna along the Danube River is the federal capital of Austria."),
        ("Hungary", "Budapest", "Budapest spanning the Danube is the capital city of Hungary."),
        ("Czech Republic", "Prague", "Prague on the Vltava River is the capital of the Czech Republic."),
        ("Romania", "Bucharest", "Bucharest in southern Wallachia is the capital city of Romania."),
        ("Bulgaria", "Sofia", "Sofia at the foot of Mount Vitosha is the capital of Bulgaria."),
        ("Mongolia", "Ulaanbaatar", "Ulaanbaatar in the Tuul River valley is the capital of Mongolia."),
        ("Vietnam", "Hanoi", "Hanoi on the Red River is the national capital of Vietnam."),
        ("Indonesia", "Jakarta", "Jakarta on northwest Java serves as the capital of Indonesia."),
        ("Philippines", "Manila", "Manila on Manila Bay in Luzon is the capital of the Philippines."),
        ("Malaysia", "Kuala Lumpur", "Kuala Lumpur on the peninsula is the national capital of Malaysia."),
        ("India", "New Delhi", "New Delhi serves as the seat of government and capital of India."),
        ("Pakistan", "Islamabad", "Islamabad beneath the Margalla Hills is the planned capital of Pakistan."),
        ("Iran", "Tehran", "Tehran at the foot of the Alborz Mountains is the capital of Iran."),
        ("Iraq", "Baghdad", "Baghdad along the Tigris River is the capital city of Iraq."),
        ("Saudi Arabia", "Riyadh", "Riyadh on the central Najd plateau is the capital of Saudi Arabia."),
        ("Ethiopia", "Addis Ababa", "Addis Ababa in the central highlands is the capital of Ethiopia."),
        ("Ghana", "Accra", "Accra along the Gulf of Guinea is the capital city of Ghana."),
        ("Chile", "Santiago", "Santiago in the central valley beneath the Andes is the capital of Chile."),
    ]
    for country, cap, snip in capitals:
        raw.append((f"What is the capital city of {country}?", cap, snip, "capital"))

    # 2) 40 Chemical Element Symbols (`foil_group = "chem_symbol"`)
    elems = [
        ("Gold", "Au", "Gold carries atomic number 79 and uses the chemical symbol Au from Latin aurum."),
        ("Iron", "Fe", "Iron carries atomic number 26 and uses the chemical symbol Fe from ferrum."),
        ("Sodium", "Na", "Sodium is an alkali metal represented by the chemical symbol Na from natrium."),
        ("Potassium", "K", "Potassium is an alkali metal represented by the chemical symbol K from kalium."),
        ("Tungsten", "W", "Tungsten melts at extreme temperatures and uses the chemical symbol W from wolfram."),
        ("Mercury", "Hg", "Mercury is liquid at room temperature and uses the chemical symbol Hg."),
        ("Lead", "Pb", "Lead is a dense post-transition metal with chemical symbol Pb from plumbum."),
        ("Silver", "Ag", "Silver is a precious metal represented by the chemical symbol Ag from argentum."),
        ("Tin", "Sn", "Tin is used in bronze and solder and uses the chemical symbol Sn from stannum."),
        ("Antimony", "Sb", "Antimony is a metalloid represented by the chemical symbol Sb from stibium."),
        ("Copper", "Cu", "Copper is a ductile electrical conductor with chemical symbol Cu from cuprum."),
        ("Neon", "Ne", "Neon is an inert noble gas represented by the chemical symbol Ne."),
        ("Chlorine", "Cl", "Chlorine is a yellow-green halogen gas with chemical symbol Cl."),
        ("Calcium", "Ca", "Calcium is an alkaline earth metal essential for bones with symbol Ca."),
        ("Zinc", "Zn", "Zinc is used to galvanize steel and carries the chemical symbol Zn."),
        ("Nickel", "Ni", "Nickel is a corrosion-resistant transition metal with symbol Ni."),
        ("Platinum", "Pt", "Platinum is a dense catalytic precious metal with chemical symbol Pt."),
        ("Uranium", "U", "Uranium is a heavy actinide element represented by the symbol U."),
        ("Helium", "He", "Helium is the lightest noble gas and uses the chemical symbol He."),
        ("Boron", "B", "Boron is a light metalloid element represented by the single-letter symbol B."),
        ("Carbon", "C", "Carbon forms organic molecules and diamond and uses the chemical symbol C."),
        ("Nitrogen", "N", "Nitrogen makes up most of Earth's air and uses the chemical symbol N."),
        ("Fluorine", "F", "Fluorine is the most electronegative halogen and uses the symbol F."),
        ("Phosphorus", "P", "Phosphorus is essential in DNA and ATP and uses the chemical symbol P."),
        ("Sulfur", "S", "Sulfur forms yellow crystals near volcanoes and uses the chemical symbol S."),
        ("Argon", "Ar", "Argon is the third most abundant atmospheric gas and uses symbol Ar."),
        ("Titanium", "Ti", "Titanium is a strong lightweight aerospace metal with chemical symbol Ti."),
        ("Chromium", "Cr", "Chromium gives stainless steel its shine and uses the symbol Cr."),
        ("Manganese", "Mn", "Manganese hardens steel alloys and carries the chemical symbol Mn."),
        ("Cobalt", "Co", "Cobalt is used in blue pigments and batteries and uses the symbol Co."),
        ("Bromine", "Br", "Bromine is a reddish-brown liquid halogen with chemical symbol Br."),
        ("Krypton", "Kr", "Krypton is a noble gas used in lighting with chemical symbol Kr."),
        ("Molybdenum", "Mo", "Molybdenum strengthens high-temperature alloys and uses symbol Mo."),
        ("Palladium", "Pd", "Palladium is a catalytic platinum-group metal with chemical symbol Pd."),
        ("Iodine", "I", "Iodine is a violet-black halogen essential for thyroid hormones with symbol I."),
        ("Xenon", "Xe", "Xenon is a heavy noble gas used in ion thrusters with symbol Xe."),
        ("Barium", "Ba", "Barium is a heavy alkaline earth metal represented by the symbol Ba."),
        ("Silicon", "Si", "Silicon forms semiconductor wafers and quartz and uses the symbol Si."),
        ("Magnesium", "Mg", "Magnesium burns with a bright white flame and uses the chemical symbol Mg."),
        ("Aluminum", "Al", "Aluminum is a lightweight silvery metal represented by the symbol Al."),
    ]
    for el, sym, snip in elems:
        raw.append((f"What is the chemical symbol for {el}?", sym, snip, "chem_symbol"))

    # 3) 40 Historical Years (`foil_group = "year"`)
    years = [
        ("In which year did Apollo 11 first land humans on the Moon?", "1969", "Apollo 11 achieved the first crewed Moon landing in July 1969."),
        ("In which year did the Berlin Wall fall?", "1989", "East and West Berliners opened the Berlin Wall in November 1989."),
        ("In which year was the Magna Carta sealed at Runnymede?", "1215", "King John of England sealed the Magna Carta at Runnymede in 1215."),
        ("In which year did World War II end?", "1945", "World War II ended with Allied victory in 1945."),
        ("In which year did the RMS Titanic sink?", "1912", "The ocean liner RMS Titanic struck an iceberg and sank in April 1912."),
        ("In which year did the French Revolution begin with the storming of the Bastille?", "1789", "Parisians stormed the Bastille fortress in July 1789."),
        ("In which year did the Soviet Union launch Sputnik 1?", "1957", "The Soviet Union launched the first artificial satellite Sputnik 1 in October 1957."),
        ("In which year did the Battle of Hastings and Norman Conquest occur?", "1066", "William the Conqueror won the Battle of Hastings in 1066."),
        ("In which year was the American Declaration of Independence adopted?", "1776", "The Continental Congress adopted the Declaration of Independence in July 1776."),
        ("In which year did the Ottoman Empire capture Constantinople?", "1453", "Sultan Mehmed II captured Constantinople in 1453."),
        ("In which year did India gain independence from British rule?", "1947", "India became an independent sovereign nation in August 1947."),
        ("In which year did the Wright brothers make the first powered airplane flight?", "1903", "Orville and Wilbur Wright flew at Kitty Hawk in December 1903."),
        ("In which year did Christopher Columbus first reach the Americas?", "1492", "Christopher Columbus made landfall in the Caribbean in October 1492."),
        ("In which year did the Chernobyl nuclear power plant disaster occur?", "1986", "Reactor Four at Chernobyl exploded in April 1986."),
        ("In which year did the Wall Street crash trigger the Great Depression?", "1929", "Black Tuesday hit Wall Street in October 1929."),
        ("In which year was Nelson Mandela inaugurated as President of South Africa?", "1994", "Nelson Mandela became President of South Africa in May 1994."),
        ("In which year did World War I begin?", "1914", "World War I broke out across Europe in the summer of 1914."),
        ("In which year did the Soviet Union formally dissolve?", "1991", "The Soviet Union formally dissolved in December 1991."),
        ("In which year did Martin Luther post his Ninety-five Theses?", "1517", "Martin Luther posted his Ninety-five Theses in Wittenberg in 1517."),
        ("In which year did the Spanish Armada sail against England?", "1588", "The Spanish Armada was defeated off England in 1588."),
        ("In which year did the Great Fire of London occur?", "1666", "The Great Fire swept through central London in September 1666."),
        ("In which year was the United States Constitution drafted in Philadelphia?", "1787", "Delegates drafted the United States Constitution in Philadelphia in 1787."),
        ("In which year was Napoleon defeated at the Battle of Waterloo?", "1815", "Napoleon Bonaparte suffered final defeat at Waterloo in June 1815."),
        ("In which year did Charles Darwin publish 'On the Origin of Species'?", "1859", "Charles Darwin published On the Origin of Species in 1859."),
        ("In which year did the American Civil War begin?", "1861", "The American Civil War began with Fort Sumter in April 1861."),
        ("In which year did the Meiji Restoration begin in Japan?", "1868", "Imperial rule was restored in Japan under the Meiji Restoration in 1868."),
        ("In which year did the Suez Canal officially open?", "1869", "The Suez Canal linking the Mediterranean and Red Seas opened in 1869."),
        ("In which year did Alexander Graham Bell patent the telephone?", "1876", "Alexander Graham Bell received the first U.S. telephone patent in 1876."),
        ("In which year did the Panama Canal officially open to ships?", "1914", " wait"),
        ("In which year did the Russian October Revolution take place?", "1917", "The Bolshevik October Revolution took place in Russia in 1917."),
        ("In which year did Alexander Fleming discover penicillin?", "1928", "Alexander Fleming noticed penicillin mold inhibiting bacteria in 1928."),
        ("In which year was the State of Israel declared?", "1948", "David Ben-Gurion proclaimed the State of Israel in May 1948."),
        ("In which year was the People's Republic of China founded?", "1949", "The People's Republic of China was proclaimed in October 1949."),
        ("In which year did Watson and Crick publish the double-helix structure of DNA?", "1953", "Watson and Crick published the DNA double-helix paper in April 1953."),
        ("In which year did Yuri Gagarin become the first human in space?", "1961", "Cosmonaut Yuri Gagarin orbited Earth aboard Vostok 1 in April 1961."),
        ("In which year did the Cuban Missile Crisis occur?", "1962", "The thirteen-day Cuban Missile Crisis occurred in October 1962."),
        ("In which year did Mount St. Helens erupt catastrophically in Washington?", "1980", "Mount St. Helens erupted in Washington state in May 1980."),
        ("In which year did Tim Berners-Lee propose the World Wide Web at CERN?", "1989", "Tim Berners-Lee wrote his World Wide Web proposal at CERN in 1989."),
        ("In which year was the Euro introduced as an accounting currency?", "1999", "The Euro launched electronically across Eurozone states in January 1999."),
        ("In which year did the Concorde supersonic airliner make its final commercial flight?", "2003", "Concorde retired after its final commercial flights in 2003."),
        ("In which year did Pluto get reclassified as a dwarf planet by the IAU?", "2006", "The International Astronomical Union reclassified Pluto as a dwarf planet in 2006."),
    ]
    # Remove placeholder duplicate 1914 entry cleanly -> exact 40 items!
    years = [y for y in years if y[2] != " wait"]
    assert len(years) == 40
    raw.extend([(q, a, s, "year") for q, a, s in years])

    # 4) 40 Authors, Painters & Composers (`foil_group = "creator"`)
    creators = [
        ("Who wrote the dystopian novel '1984'?", "George Orwell", "George Orwell published the dystopian novel 1984 in 1949."),
        ("Who wrote the novel 'Pride and Prejudice'?", "Jane Austen", "Jane Austen published the novel Pride and Prejudice in 1813."),
        ("Who wrote the tragedy 'Hamlet'?", "William Shakespeare", "William Shakespeare wrote the tragedy Hamlet around 1600."),
        ("Who wrote the novel 'Moby-Dick'?", "Herman Melville", "Herman Melville published the whaling novel Moby-Dick in 1851."),
        ("Who wrote 'The Divine Comedy'?", "Dante Alighieri", "Dante Alighieri composed the epic poem The Divine Comedy."),
        ("Who wrote 'Crime and Punishment'?", "Fyodor Dostoevsky", "Fyodor Dostoevsky published Crime and Punishment in 1866."),
        ("Who wrote the Gothic novel 'Frankenstein'?", "Mary Shelley", "Mary Shelley published Frankenstein in 1818."),
        ("Who wrote 'The Great Gatsby'?", "F. Scott Fitzgerald", "F. Scott Fitzgerald published The Great Gatsby in 1925."),
        ("Who wrote 'One Hundred Years of Solitude'?", "Gabriel Garcia Marquez", "Gabriel Garcia Marquez authored One Hundred Years of Solitude."),
        ("Who painted the 'Mona Lisa'?", "Leonardo da Vinci", "Leonardo da Vinci painted the Mona Lisa during the Italian Renaissance."),
        ("Who painted 'The Starry Night'?", "Vincent van Gogh", "Vincent van Gogh painted The Starry Night at Saint-Remy in 1889."),
        ("Who painted the anti-war mural 'Guernica'?", "Pablo Picasso", "Pablo Picasso painted Guernica in 1937."),
        ("Who composed the 'Ninth Symphony' with Ode to Joy?", "Ludwig van Beethoven", "Ludwig van Beethoven composed his Ninth Symphony in 1824."),
        ("Who composed the violin concertos 'The Four Seasons'?", "Antonio Vivaldi", "Antonio Vivaldi composed The Four Seasons around 1720."),
        ("Who wrote 'Don Quixote'?", "Miguel de Cervantes", "Miguel de Cervantes authored Don Quixote in Spain."),
        ("Who wrote the ancient Greek epic 'The Odyssey'?", "Homer", "The ancient Greek poet Homer is credited with The Odyssey."),
        ("Who wrote 'To Kill a Mockingbird'?", "Harper Lee", "Harper Lee published To Kill a Mockingbird in 1960."),
        ("Who wrote 'Brave New World'?", "Aldous Huxley", "Aldous Huxley published Brave New World in 1932."),
        ("Who painted 'The Persistence of Memory' with melting watches?", "Salvador Dali", "Salvador Dali painted The Persistence of Memory in 1931."),
        ("Who sculpted the marble 'David' in Florence?", "Michelangelo", "Michelangelo carved the marble statue David in Florence."),
        ("Who wrote 'War and Peace'?", "Leo Tolstoy", "Russian author Leo Tolstoy published War and Peace in 1869."),
        ("Who wrote 'The Catcher in the Rye'?", "J. D. Salinger", "J. D. Salinger published The Catcher in the Rye in 1951."),
        ("Who wrote 'The Old Man and the Sea'?", "Ernest Hemingway", "Ernest Hemingway won the Pulitzer Prize for The Old Man and the Sea."),
        ("Who wrote 'The Lord of the Rings'?", "J. R. R. Tolkien", "J. R. R. Tolkien wrote the high-fantasy epic The Lord of the Rings."),
        ("Who wrote 'The Metamorphosis'?", "Franz Kafka", "Franz Kafka published the novella The Metamorphosis in 1915."),
        ("Who wrote 'Les Miserables'?", "Victor Hugo", "French writer Victor Hugo published Les Miserables in 1862."),
        ("Who wrote 'The Count of Monte Cristo'?", "Alexandre Dumas", "Alexandre Dumas published The Count of Monte Cristo in 1844."),
        ("Who wrote 'A Tale of Two Cities'?", "Charles Dickens", "Charles Dickens published A Tale of Two Cities in 1859."),
        ("Who wrote 'Jane Eyre'?", "Charlotte Bronte", "Charlotte Bronte published the novel Jane Eyre in 1847."),
        ("Who wrote 'Wuthering Heights'?", "Emily Bronte", "Emily Bronte published Wuthering Heights in 1847."),
        ("Who wrote 'The Picture of Dorian Gray'?", "Oscar Wilde", "Oscar Wilde published The Picture of Dorian Gray in 1890."),
        ("Who wrote 'Dracula'?", "Bram Stoker", "Irish author Bram Stoker published Dracula in 1897."),
        ("Who wrote 'The Adventures of Huckleberry Finn'?", "Mark Twain", "Mark Twain published Adventures of Huckleberry Finn in 1884."),
        ("Who wrote 'Fahrenheit 451'?", "Ray Bradbury", "Ray Bradbury published the dystopian novel Fahrenheit 451 in 1953."),
        ("Who wrote 'Ulysses' set in Dublin?", "James Joyce", "Irish modernist James Joyce published Ulysses in 1922."),
        ("Who wrote 'The Stranger' ('L'Etranger')?", "Albert Camus", "Albert Camus published The Stranger in 1942."),
        ("Who painted 'The Girl with a Pearl Earring'?", "Johannes Vermeer", "Dutch master Johannes Vermeer painted Girl with a Pearl Earring."),
        ("Who painted 'The Night Watch'?", "Rembrandt", "Dutch painter Rembrandt completed The Night Watch in 1642."),
        ("Who composed the opera 'The Magic Flute'?", "Wolfgang Amadeus Mozart", "Wolfgang Amadeus Mozart composed The Magic Flute in 1791."),
        ("Who composed the ballet 'Swan Lake'?", "Pyotr Ilyich Tchaikovsky", "Pyotr Ilyich Tchaikovsky composed the ballet Swan Lake."),
    ]
    raw.extend([(q, a, s, "creator") for q, a, s in creators])

    # 5) 40 Scientists & Inventors (`foil_group = "scientist"`)
    scientists = [
        ("Which astronomer published the heliocentric model in 1543?", "Nicolaus Copernicus", "Nicolaus Copernicus published the heliocentric solar model in 1543."),
        ("Which bacteriologist discovered penicillin in 1928?", "Alexander Fleming", "Alexander Fleming discovered penicillin in London in 1928."),
        ("Which physicist formulated the theory of general relativity?", "Albert Einstein", "Albert Einstein published general relativity in 1915."),
        ("Which physicist isolated radium and polonium alongside Pierre Curie?", "Marie Curie", "Marie Curie isolated polonium and radium and won two Nobel Prizes."),
        ("Which astronomer derived the three mathematical laws of planetary motion?", "Johannes Kepler", "Johannes Kepler formulated the three laws of planetary motion."),
        ("Which Italian physicist invented the voltaic pile battery?", "Alessandro Volta", "Alessandro Volta invented the electric voltaic pile in 1800."),
        ("Which Russian chemist created the periodic table of elements in 1869?", "Dmitri Mendeleev", "Dmitri Mendeleev arranged the periodic table in 1869."),
        ("Which British physicist discovered the electron in 1897?", "J. J. Thomson", "J. J. Thomson discovered the electron using cathode rays in 1897."),
        ("Which Scottish physicist unified electricity and magnetism into four equations?", "James Clerk Maxwell", "James Clerk Maxwell formulated classical electromagnetism."),
        ("Which monk founded Mendelian genetics through pea plant experiments?", "Gregor Mendel", "Gregor Mendel discovered inheritance laws studying pea plants."),
        ("Which French microbiologist developed rabies and anthrax vaccines and pasteurization?", "Louis Pasteur", "Louis Pasteur pioneered pasteurization and germ vaccines."),
        ("Which English mathematician formulated the laws of motion and universal gravitation?", "Isaac Newton", "Isaac Newton published Principia laying out universal gravitation."),
        ("Which physicist discovered the atomic nucleus via gold-foil alpha scattering?", "Ernest Rutherford", "Ernest Rutherford discovered the dense atomic nucleus."),
        ("Which Danish physicist proposed quantized electron orbits in the hydrogen atom?", "Niels Bohr", "Niels Bohr introduced the quantized atomic model in 1913."),
        ("Which German physicist formulated the quantum uncertainty principle?", "Werner Heisenberg", "Werner Heisenberg published the matrix uncertainty principle in 1927."),
        ("Which Austrian physicist formulated the wave equation of quantum mechanics?", "Erwin Schrodinger", "Erwin Schrodinger formulated the quantum wave equation in 1926."),
        ("Which German physicist discovered X-rays in 1895?", "Wilhelm Rontgen", "Wilhelm Rontgen discovered X-ray radiation in 1895."),
        ("Which English experimentalist discovered electromagnetic induction?", "Michael Faraday", "Michael Faraday discovered electromagnetic induction in 1831."),
        ("Which French chemist named oxygen and established conservation of mass?", "Antoine Lavoisier", "Antoine Lavoisier established conservation of mass in chemistry."),
        ("Which English physician described the systemic circulation of blood?", "William Harvey", "William Harvey described blood circulation pumped by the heart in 1628."),
        ("Which English pioneer introduced the smallpox vaccine using cowpox?", "Edward Jenner", "Edward Jenner pioneered vaccination against smallpox in 1796."),
        ("Which Serbian-American inventor championed alternating-current induction motors?", "Nikola Tesla", "Nikola Tesla developed polyphase alternating-current motors."),
        ("Which German printer introduced movable metal type to Europe?", "Johannes Gutenberg", "Johannes Gutenberg built the European movable-type printing press."),
        ("Which Scottish engineer vastly improved the steam engine with a separate condenser?", "James Watt", "James Watt patented the separate-condenser steam engine in 1769."),
        ("Which Swedish chemist invented dynamite and endowed the Nobel Prizes?", "Alfred Nobel", "Alfred Nobel invented dynamite and established the Nobel Prizes."),
        ("Which British mathematician designed the Analytical Engine mechanical computer?", "Charles Babbage", "Charles Babbage designed the Difference and Analytical Engines."),
        ("Which British mathematician conceptualized the universal Turing machine?", "Alan Turing", "Alan Turing formalized computation via the Turing machine in 1936."),
        ("Which American astronomer proved galaxies lie beyond the Milky Way and expand apart?", "Edwin Hubble", "Edwin Hubble demonstrated cosmic expansion of galaxies."),
        ("Which Italian scientist observed Jupiter's four largest moons by telescope in 1610?", "Galileo Galilei", "Galileo Galilei observed the four Galilean moons of Jupiter in 1610."),
        ("Which German geophysicist proposed the theory of continental drift?", "Alfred Wegener", "Alfred Wegener proposed continental drift and Pangaea in 1912."),
        ("Which American scientist developed the first inactivated polio vaccine in the 1950s?", "Jonas Salk", "Jonas Salk developed the first successful inactivated polio vaccine."),
        ("Which British X-ray crystallographer captured Photo 51 of DNA?", "Rosalind Franklin", "Rosalind Franklin produced X-ray diffraction Photo 51 of DNA."),
        ("Which Dutch microscopist first observed single-celled microorganisms ('animalcules')?", "Antonie van Leeuwenhoek", "Antonie van Leeuwenhoek built microscopes revealing bacteria."),
        ("Which Swedish botanist created the binomial nomenclature system for species?", "Carl Linnaeus", "Carl Linnaeus established binomial biological classification."),
        ("Which German physicist originated quantum theory by introducing Planck's constant?", "Max Planck", "Max Planck introduced energy quanta in 1900."),
        ("Which Italian physicist built the first nuclear reactor, Chicago Pile-1?", "Enrico Fermi", "Enrico Fermi led the team that achieved criticality in Chicago Pile-1."),
        ("Which British physicist predicted antimatter via the relativistic electron equation?", "Paul Dirac", "Paul Dirac formulated the relativistic wave equation predicting positrons."),
        ("Which French mathematician and philosopher introduced Cartesian coordinates?", "Rene Descartes", "Rene Descartes introduced analytic Cartesian geometry."),
        ("Which Greek mathematician wrote the geometric treatise 'Elements'?", "Euclid", "Euclid of Alexandria compiled the geometric treatise Elements."),
        ("Which ancient Greek polymath discovered the law of buoyancy in Syracuse?", "Archimedes", "Archimedes formulated the principle of hydrostatics and levers."),
    ]
    raw.extend([(q, a, s, "scientist") for q, a, s in scientists])

    # 6) 40 Countries of World Landmarks & Historic Sites (`foil_group = "country"`)
    countries = [
        ("Which country contains the ancient rock-cut city of Petra?", "Jordan", "The rose-red Nabataean city of Petra stands in southern Jordan."),
        ("Which country is home to the Incan citadel of Machu Picchu?", "Peru", "Machu Picchu sits high in the Andes Mountains of Peru."),
        ("Which country contains the temple complex of Angkor Wat?", "Cambodia", "The vast temple complex of Angkor Wat stands near Siem Reap in Cambodia."),
        ("Which country is home to the Taj Mahal in Agra?", "India", "The white marble Taj Mahal mausoleum stands in Agra, India."),
        ("Which country contains the Mayan pyramid of Chichen Itza?", "Mexico", "Chichen Itza is a major Mayan archaeological site in Yucatan, Mexico."),
        ("Which country is home to Mount Kilimanjaro?", "Tanzania", "Mount Kilimanjaro rises in northeastern Tanzania near the Kenyan border."),
        ("Which country contains the Acropolis and Parthenon?", "Greece", "The Acropolis and Parthenon overlook Athens in Greece."),
        ("Which country contains the Alhambra palace in Granada?", "Spain", "The Moorish palace complex of the Alhambra stands in Granada, Spain."),
        ("Which country is home to Hagia Sophia on the Bosphorus?", "Turkey", "Hagia Sophia stands in Istanbul in northwestern Turkey."),
        ("Which country contains the Colosseum and Roman Forum?", "Italy", "The Colosseum stands at the center of Rome in Italy."),
        ("Which country is home to Stonehenge on Salisbury Plain?", "United Kingdom", "Prehistoric Stonehenge stands on Salisbury Plain in the United Kingdom."),
        ("Which country contains Neuschwanstein Castle in Bavaria?", "Germany", "Neuschwanstein Castle perches in the Bavarian Alps of Germany."),
        ("Which country is home to Mount Fuji on Honshu?", "Japan", "Snow-capped Mount Fuji is the tallest peak in Japan."),
        ("Which country contains Uluru (Ayers Rock) in the Outback?", "Australia", "The sandstone monolith Uluru rises in central Australia."),
        ("Which country is home to Christ the Redeemer overlooking Guanabara Bay?", "Brazil", "Christ the Redeemer stands atop Corcovado in Rio de Janeiro, Brazil."),
        ("Which country contains the Terracotta Army near Xi'an?", "China", "Thousands of Terracotta Warriors guard Qin Shi Huang's tomb in China."),
        ("Which country is home to the Great Pyramid of Giza?", "Egypt", "The Great Pyramid stands on the Giza Plateau in Egypt."),
        ("Which country contains the rock-hewn churches of Lalibela?", "Ethiopia", "Monolithic churches carved from rock stand at Lalibela in Ethiopia."),
        ("Which country is home to the Serengeti National Park?", "Tanzania", " Wait dup"),
        ("Which country contains Table Mountain overlooking Cape Town?", "South Africa", "Flat-topped Table Mountain overlooks Cape Town in South Africa."),
        ("Which country contains the ancient ruins of Persepolis?", "Iran", "Ceremonial ruins of Achaemenid Persepolis stand near Shiraz in Iran."),
        ("Which country contains the ancient ruins of Babylon?", "Iraq", "Ancient Mesopotamian ruins of Babylon lie south of Baghdad in Iraq."),
        ("Which country is home to the Blue Mosque and Cappadocia fairy chimneys?", "Turkey", " Wait dup"),
        ("Which country contains the fjords of Geirangerfjord and Sognefjord?", "Norway", "Deep glacial fjords including Sognefjord carve western Norway."),
        ("Which country is home to the Matterhorn border peak alongside Italy and Zermatt?", "Switzerland", "Zermatt sits beneath the Matterhorn in Valais, Switzerland."),
        ("Which country contains the Palace of Versailles?", "France", "The royal Palace of Versailles lies southwest of Paris in France."),
        ("Which country is home to the Rijksmuseum and Kinderdijk windmills?", "Netherlands", "Historic Kinderdijk windmills and the Rijksmuseum sit in the Netherlands."),
        ("Which country contains the medieval Wawel Castle in Krakow?", "Poland", "Wawel Royal Castle overlooks the Vistula in Krakow, Poland."),
        ("Which country is home to Borobudur Buddhist temple on Java?", "Indonesia", "The ninth-century Buddhist monument Borobudur stands on Java in Indonesia."),
        ("Which country contains Ha Long Bay's limestone karsts?", "Vietnam", "Thousands of limestone islands rise in Ha Long Bay, Vietnam."),
        ("Which country is home to Gyeongbokgung Palace in Seoul?", "South Korea", "Gyeongbokgung was the main Joseon royal palace in South Korea."),
        ("Which country contains Sigiriya Lion Rock fortress?", "Sri Lanka", "The ancient rock fortress of Sigiriya rises in central Sri Lanka."),
        ("Which country is home to Banff National Park in the Rockies?", "Canada", "Banff National Park lies in the Rocky Mountains of Alberta, Canada."),
        ("Which country contains Tikal Mayan ruins in the Peten rainforest?", "Guatemala", "Towering Mayan temples at Tikal stand in northern Guatemala."),
        ("Which country contains the Moai stone statues of Easter Island?", "Chile", "Rapa Nui (Easter Island) with its Moai statues is territory of Chile."),
        ("Which country is home to Iguazu Falls alongside Brazil?", "Argentina", "Most of the Iguazu Falls cataracts lie within Misiones Province, Argentina."),
        ("Which country contains the medina of Marrakech and Fez?", "Morocco", "Historic walled medinas of Fez and Marrakech stand in Morocco."),
        ("Which country contains Timbuktu along the Niger River bend?", "Mali", "Historic caravan and manuscript center Timbuktu lies in Mali."),
        ("Which country is home to Victoria Falls alongside Zambia?", "Zimbabwe", "Victoria Falls plunges between Zambia and northwestern Zimbabwe."),
        ("Which country contains Newgrange prehistoric passage tomb?", "Ireland", "Neolithic Newgrange stands in the Boyne Valley of Ireland."),
        ("Which country is home to Fiordland and Milford Sound?", "New Zealand", "Glacial cliffs of Milford Sound lie on the South Island of New Zealand."),
        ("Which country contains Mount Everest's southern base camp in Khumbu?", "Nepal", "Khumbu and Everest South Base Camp lie in northeastern Nepal."),
    ]
    countries = [c for c in countries if c[2] != " Wait dup"]
    assert len(countries) == 40
    raw.extend([(q, a, s, "country") for q, a, s in countries])

    # 7) 40 Earth Rivers, Mountains, Deserts & Seas (`foil_group = "geography"`)
    geo = [
        ("What is the longest river by discharge in South America?", "Amazon", "The Amazon River carries more water than any other river on Earth."),
        ("What is the highest mountain peak on Earth above sea level?", "Everest", "Mount Everest in the Himalayas rises to 8,848 meters above sea level."),
        ("Which strait separates Spain from Morocco at the Mediterranean entrance?", "Gibraltar", "The narrow Strait of Gibraltar links the Atlantic and Mediterranean."),
        ("Which desert is the largest hot desert in the world?", "Sahara", "The Sahara spans North Africa as the world's largest hot desert."),
        ("What is the largest and deepest ocean on Earth?", "Pacific", "The Pacific Ocean covers roughly one third of Earth's surface."),
        ("What is the longest continental mountain range on land?", "Andes", "The Andes stretch along western South America as the longest land range."),
        ("What is the deepest oceanic trench on Earth?", "Mariana Trench", "The Mariana Trench in the western Pacific reaches Challenger Deep."),
        ("Which river flows through the heart of London?", "Thames", "The River Thames winds eastward through southern England and London."),
        ("Which hypersaline lake borders Jordan and has Earth's lowest land shore?", "Dead Sea", "The Dead Sea shoreline sits more than 400 meters below sea level."),
        ("What is the largest island in the world that is not a continent?", "Greenland", "Ice-covered Greenland in the North Atlantic is Earth's largest island."),
        ("What is the longest mountain boundary separating Europe and Asia in Russia?", "Ural Mountains", "The Ural Mountains run north-south across western Russia."),
        ("What is the largest freshwater lake in the world by surface area?", "Lake Superior", "Lake Superior in North America holds the largest freshwater surface area."),
        ("What is the deepest freshwater lake in the world in Siberia?", "Lake Baikal", "Lake Baikal in southern Siberia is Earth's deepest freshwater lake."),
        ("Which active volcano buried Pompeii overlooking the Bay of Naples?", "Vesuvius", "Mount Vesuvius erupted in 79 AD burying Roman Pompeii."),
        ("Which river winds north through Egypt as Africa's longest river?", "Nile", "The Nile flows northward into the Mediterranean Sea."),
        ("Which river forms much of the international border between Texas and Mexico?", "Rio Grande", "The Rio Grande separates Texas from northern Mexican states."),
        ("Which volcanic archipelago off Ecuador inspired Darwin's finch studies?", "Galapagos", "The Galapagos Islands straddle the equator west of mainland Ecuador."),
        ("Which river flows through Paris toward the English Channel?", "Seine", "The Seine curves through central Paris and Normandy."),
        ("Which river flows through Vienna, Bratislava, Budapest, and Belgrade?", "Danube", "The Danube flows through ten European countries to the Black Sea."),
        ("Which cold desert spans northern China and southern Mongolia?", "Gobi", "The Gobi Desert stretches across southern Mongolia and northern China."),
        ("Which coastal desert in Chile is among the driest nonpolar places on Earth?", "Atacama", "The hyper-arid Atacama Desert lies along northern Chile."),
        ("Which mountain range separates the Indian subcontinent from the Tibetan Plateau?", "Himalayas", "The Himalayas form the towering barrier north of India and Nepal."),
        ("Which mountain range forms the natural border between France and Spain?", "Pyrenees", "The Pyrenees stretch from the Bay of Biscay to the Mediterranean."),
        ("Which mountain range arcs across Switzerland, Austria, France, and northern Italy?", "Alps", "The European Alps arc across central Europe."),
        ("Which active volcano is the tallest on the island of Sicily?", "Etna", "Mount Etna towers above eastern Sicily in Italy."),
        ("Which sea lies between Greece and Anatolia?", "Aegean Sea", "Thousands of islands dot the Aegean Sea between Greece and Turkey."),
        ("Which sea separates the Arabian Peninsula from northeastern Africa?", "Red Sea", "The Red Sea connects to the Mediterranean via the Suez Canal."),
        ("Which enclosed inland body of water is Earth's largest lake by area?", "Caspian Sea", "The endorheic Caspian Sea borders five countries between Europe and Asia."),
        ("Which river is the longest entirely within China, flowing to Shanghai?", "Yangtze", "The Yangtze River flows over 6,300 kilometers to the East China Sea."),
        ("Which river is the longest in Russia and Europe, flowing into the Caspian Sea?", "Volga", "The Volga River drains western Russia into the Caspian Sea."),
        ("Which North American river drains the central United States to New Orleans?", "Mississippi", "The Mississippi River flows south to the Gulf of Mexico."),
        ("Which Southeast Asian river flows through Laos, Cambodia, and southern Vietnam?", "Mekong", "The Mekong River nourishes Southeast Asia before reaching its delta."),
        ("Which sacred river flows across northern India into the Bay of Bengal?", "Ganges", "The Ganges rises in the Himalayas and flows across northern India."),
        ("Which African river is the continent's second longest and deepest?", "Congo", "The Congo River crosses the equator twice in central Africa."),
        ("Which waterfall is the world's highest uninterrupted drop in Venezuela?", "Angel Falls", "Angel Falls plunges 979 meters from Auyantepui in Venezuela."),
        ("Which strait separates Alaska from Siberia?", "Bering Strait", "The Bering Strait separates easternmost Russia from Alaska."),
        ("Which strait separates mainland Malaysia from Sumatra?", "Malacca", "The Strait of Malacca is a major shipping lane between Malaysia and Sumatra."),
        ("Which coral ecosystem off Queensland is Earth's largest reef system?", "Great Barrier Reef", "The Great Barrier Reef stretches along Queensland in the Coral Sea."),
        ("Which plateau north of the Himalayas is called the Roof of the World?", "Tibetan Plateau", "The high Tibetan Plateau averages over 4,500 meters elevation."),
        ("Which river carved the Grand Canyon in Arizona?", "Colorado", "The Colorado River carved the mile-deep Grand Canyon."),
    ]
    raw.extend([(q, a, s, "geography") for q, a, s in geo])

    # 8) 40 Astronomy, Biology & Physics Nouns (`foil_group = "science_noun"`)
    sci_nouns = [
        ("Which planet is nicknamed the Red Planet?", "Mars", "Iron oxide dust gives the fourth planet Mars its reddish color."),
        ("Which planet orbits closest to the Sun?", "Mercury", "Small rocky Mercury completes an orbit closest to the Sun."),
        ("Which planet is the largest in our solar system?", "Jupiter", "Gas giant Jupiter has more mass than all other planets combined."),
        ("Which planet has the hottest surface due to a runaway greenhouse atmosphere?", "Venus", "Thick carbon dioxide clouds make Venus the hottest solar planet."),
        ("What is the largest moon of Saturn?", "Titan", "Titan is Saturn's largest moon and has liquid methane lakes."),
        ("What is the largest moon of Jupiter and the entire solar system?", "Ganymede", "Ganymede orbiting Jupiter is the largest moon in the solar system."),
        ("Which major spiral galaxy is the closest neighbor to the Milky Way?", "Andromeda", "The Andromeda Galaxy lies roughly 2.5 million light-years away."),
        ("Which gas makes up roughly 78 percent of Earth's atmosphere?", "Nitrogen", "Molecular Nitrogen accounts for about 78 percent of dry air."),
        ("What is the hardest naturally occurring mineral on the Mohs scale?", "Diamond", "Crystalline carbon Diamond ranks 10 at the top of the Mohs scale."),
        ("Which organ in the human body secretes insulin?", "Pancreas", "Islet beta cells in the Pancreas secrete insulin to regulate glucose."),
        ("Which organ filters blood to produce urine in humans?", "Kidney", "Each Kidney filters metabolic waste from blood into urine."),
        ("Which largest internal human organ produces bile and detoxifies blood?", "Liver", "The Liver produces bile and processes nutrients from digestion."),
        ("What is the largest and strongest bone in the human skeleton?", "Femur", "The thigh bone or Femur is the longest and strongest human bone."),
        ("What is the smallest bone in the human middle ear?", "Stapes", "The stirrup-shaped Stapes in the middle ear is the smallest bone."),
        ("Which eukaryotic organelle generates most cellular ATP?", "Mitochondria", "Mitochondria carry out oxidative phosphorylation to generate ATP."),
        ("Which cellular structure synthesizes proteins from messenger RNA?", "Ribosome", "Each Ribosome translates mRNA codons into polypeptide chains."),
        ("Which green pigment in plant chloroplasts absorbs light for photosynthesis?", "Chlorophyll", "Chlorophyll absorbs red and blue light inside chloroplasts."),
        ("What is the SI derived unit of electrical resistance?", "Ohm", "Electrical resistance equals volts per ampere and is measured in Ohm."),
        ("What is the SI derived unit of mechanical force?", "Newton", "One Newton accelerates a one-kilogram mass at one meter per second squared."),
        ("What is the SI derived unit of frequency?", "Hertz", "Frequency in cycles per second is measured in Hertz."),
        ("What is the SI derived unit of electric capacitance?", "Farad", "Electric capacitance in coulombs per volt is measured in Farad."),
        ("What is the SI derived unit of magnetic flux density?", "Tesla", "Magnetic flux density is measured in the SI unit Tesla."),
        ("What is the SI derived unit of pressure?", "Pascal", "Pressure of one newton per square meter is called one Pascal."),
        ("What is the SI derived unit of energy and work?", "Joule", "Mechanical work and thermal energy are measured in Joule."),
        ("Which subatomic particle in the nucleus carries a positive electric charge?", "Proton", "Every Proton in an atomic nucleus carries a +1 elementary charge."),
        ("Which electrically neutral nucleon sits alongside protons in atomic nuclei?", "Neutron", "The Neutron has zero net charge inside the atomic nucleus."),
        ("What is the fastest land mammal in short sprints?", "Cheetah", "The spotted Cheetah sprints faster than any other land animal."),
        ("What is the largest living animal species on Earth?", "Blue whale", "The marine Blue whale reaches up to thirty meters in length."),
        ("Which group of flying mammals uses echolocation and true powered flight?", "Bat", "The Bat is the only mammal group capable of sustained powered flight."),
        ("What is the scientific study of earthquakes and seismic waves called?", "Seismology", "Seismology analyzes earthquake waves propagating through Earth."),
        ("What is the scientific study of fungi called?", "Mycology", "Mycology investigates mushrooms, yeasts, and molds."),
        ("Which protein in red blood cells binds and transports oxygen?", "Hemoglobin", "Iron-containing Hemoglobin carries oxygen inside erythrocytes."),
        ("Which layer of the atmosphere contains most of the protective ozone shield?", "Stratosphere", "The ozone layer sits primarily within the lower Stratosphere."),
        ("Which type of rock forms directly from cooling magma or lava?", "Igneous", "Granite and basalt solidify from melt as Igneous rock."),
        ("Which scale measures the hydrogen-ion acidity or alkalinity of a solution?", "pH", "Aqueous acidity from 0 to 14 is expressed on the logarithmic pH scale."),
        ("Which force carrier boson mediates the electromagnetic interaction?", "Photon", "The massless Photon mediates electromagnetic forces."),
        ("Which bright star at the tip of Ursa Minor marks the north celestial pole?", "Polaris", "Polaris serves as the current northern pole star."),
        ("Which volcano on Mars is the tallest planetary mountain in the solar system?", "Olympus Mons", "Shield volcano Olympus Mons rises over twenty kilometers on Mars."),
        ("Which genetic molecule carries hereditary double-stranded nucleotide code?", "DNA", "Deoxyribonucleic acid or DNA stores cellular genetic instructions."),
        ("Which blood vessel type carries oxygenated blood away from the heart?", "Artery", "Thick-walled muscular vessels called an Artery carry blood from the heart."),
    ]
    raw.extend([(q, a, s, "science_noun") for q, a, s in sci_nouns])

    # 9) 40 Computing Commands, Keywords & Protocols (`foil_group = "tech_id"`)
    tech_ids = [
        ("In Python, which built-in module provides regular expression matching?", "re", "Python's standard re module compiles and matches regular expressions."),
        ("In Python, which keyword defines an anonymous inline function?", "lambda", "The lambda keyword creates small anonymous functions in Python."),
        ("In Python, which keyword pauses a generator function and yields a value?", "yield", "The yield keyword turns a Python function into an iterator generator."),
        ("In Git, which subcommand clones a remote repository locally?", "clone", "Running git clone downloads a full local copy of a remote repository."),
        ("In Git, which subcommand records staged changes into history?", "commit", "Running git commit saves the staged index as a new commit."),
        ("In Git, which subcommand reapplies commits onto a new base tip?", "rebase", "Running git rebase replays branch commits onto another base commit."),
        ("In SQL, which clause filters grouped rows after GROUP BY?", "HAVING", "SQL evaluates HAVING on aggregated groups produced by GROUP BY."),
        ("In SQL, which keyword removes duplicate rows from a SELECT result?", "DISTINCT", "SELECT DISTINCT eliminates duplicate rows in SQL queries."),
        ("In Linux, which command changes file read, write, and execute permissions?", "chmod", "The POSIX chmod utility modifies file mode permission bits."),
        ("In Linux, which command changes a file's user and group ownership?", "chown", "The chown command updates the owner and group of files."),
        ("In Linux, which command prints the current working directory path?", "pwd", "The pwd command writes the absolute path of the current directory."),
        ("In Linux, which command searches plain-text lines matching a pattern?", "grep", "The grep utility filters input lines matching regular expressions."),
        ("In C, which standard header declares printf and fopen?", "stdio.h", "Standard input/output functions printf and fopen live in stdio.h."),
        ("In C, which standard header declares malloc and free?", "stdlib.h", "Dynamic heap functions malloc and free are declared in stdlib.h."),
        ("Which network protocol translates domain names into IP addresses?", "DNS", "The Domain Name System or DNS resolves hostnames to IP addresses."),
        ("Which network protocol automatically assigns IP addresses to hosts on a LAN?", "DHCP", "DHCP dynamically leases IP configuration to client devices."),
        ("Which standard protocol sends outgoing electronic mail between servers?", "SMTP", "Simple Mail Transfer Protocol or SMTP relays outgoing email."),
        ("Which cryptographic protocol provides secure remote command-line login on port 22?", "SSH", "Secure Shell or SSH encrypts remote terminal sessions."),
        ("Which transport-layer protocol provides reliable ordered byte streams?", "TCP", "Transmission Control Protocol or TCP guarantees ordered delivery."),
        ("Which connectionless transport-layer protocol sends datagrams without handshakes?", "UDP", "User Datagram Protocol or UDP sends low-overhead datagrams."),
        ("Which HTTP request method retrieves a representation without side effects?", "GET", "An idempotent HTTP GET request fetches a resource from a server."),
        ("Which lightweight text data-interchange format uses braces and key-value pairs?", "JSON", "JavaScript Object Notation or JSON encodes structured objects and arrays."),
        ("Which data structure operates strictly Last-In First-Out?", "Stack", "A Stack pushes and pops elements in Last-In First-Out order."),
        ("Which data structure operates strictly First-In First-Out?", "Queue", "A Queue enqueues at the back and dequeues First-In First-Out."),
        ("Which sorting algorithm partitions arrays around a pivot in O(n log n) average time?", "Quicksort", "Tony Hoare's Quicksort recursively partitions elements around a pivot."),
        ("Which graph algorithm finds shortest paths from a source with non-negative edge weights?", "Dijkstra", "Dijkstra's algorithm relaxes non-negative edges using a priority queue."),
        ("Which programming language did Guido van Rossum create?", "Python", "Guido van Rossum released the Python language in 1991."),
        ("Which programming language did Yukihiro Matsumoto design in Japan?", "Ruby", "Yukihiro Matsumoto created the object-oriented language Ruby."),
        ("Which systems programming language did Bjarne Stroustrup create as C with Classes?", "C++", "Bjarne Stroustrup developed C++ adding classes and templates to C."),
        ("Which memory-safe systems language uses an ownership and borrow checker?", "Rust", "Rust enforces memory safety at compile time via ownership and borrowing."),
        ("Which version-control system did Linus Torvalds create in 2005 for kernel development?", "Git", "Linus Torvalds created the distributed version-control system Git."),
        ("Which container platform packages applications using Dockerfiles and images?", "Docker", "Docker isolates Linux application containers from layered images."),
        ("Which open-source system originally from Google orchestrates containerized clusters?", "Kubernetes", "Kubernetes schedules and scales container pods across server nodes."),
        ("Which Unix stream editor performs scripted text substitutions like s/foo/bar/?", "sed", "The sed stream editor transforms text pipelines non-interactively."),
        ("Which Linux archiving utility bundles files into .tar archives?", "tar", "The tar command packs directory trees into tape archive files."),
        ("In Python, which keyword imports names from a module namespace?", "import", "Python modules are loaded using the import statement."),
        ("In JavaScript, which keyword declares a block-scoped immutable binding?", "const", "ES6 introduced const for block-scoped read-only variable bindings."),
        ("Which markup language structures web pages in browsers?", "HTML", "HyperText Markup Language or HTML defines web document structure."),
        ("Which stylesheet language controls colors, layout, and typography of HTML pages?", "CSS", "Cascading Style Sheets or CSS styles visual presentation on the web."),
        ("Which relational database engine stores an entire SQL database in a single local file?", "SQLite", "SQLite is a self-contained serverless single-file SQL engine."),
    ]
    raw.extend([(q, a, s, "tech_id") for q, a, s in tech_ids])

    # 10) 35 Sovereign Currencies (`foil_group = "currency"`)
    currencies = [
        ("What is the official currency of Japan?", "Yen", "Japan issues the Yen as its official national currency."),
        ("What is the official currency of the United Kingdom?", "Pound", "The United Kingdom uses the Pound sterling as its official currency."),
        ("What is the official currency of India?", "Rupee", "India uses the Indian Rupee as its official national currency."),
        ("What is the official currency of South Korea?", "Won", "South Korea issues the South Korean Won as its official currency."),
        ("What is the official currency of Switzerland?", "Franc", "Switzerland and Liechtenstein use the Swiss Franc."),
        ("What is the official currency of Sweden?", "Krona", "Sweden uses the Swedish Krona rather than the euro."),
        ("What is the official currency of Turkey?", "Lira", "Turkey uses the Turkish Lira as its national currency."),
        ("What is the official currency of Thailand?", "Baht", "Thailand issues the Baht as its official currency."),
        ("What is the official currency of South Africa?", "Rand", "South Africa uses the Rand as its legal tender currency."),
        ("What is the official currency of Poland?", "Zloty", "Poland uses the Polish Zloty as its national currency."),
        ("What is the official currency of Hungary?", "Forint", "Hungary issues the Forint as its national currency."),
        ("What is the official currency of Malaysia?", "Ringgit", "Malaysia uses the Malaysian Ringgit as its official currency."),
        ("What is the official currency of Saudi Arabia?", "Riyal", "Saudi Arabia uses the Saudi Riyal as its national currency."),
        ("What is the official currency of Israel?", "Shekel", "Israel uses the New Shekel as its official currency."),
        ("What is the official currency of Bangladesh?", "Taka", "Bangladesh issues the Taka as its official currency."),
        ("What is the official currency of Vietnam?", "Dong", "Vietnam uses the Vietnamese Dong as its national currency."),
        ("What is the official currency of Indonesia?", "Rupiah", "Indonesia issues the Rupiah across the archipelago."),
        ("What is the official currency of Brazil?", "Real", "Brazil introduced the Brazilian Real in 1994 as its currency."),
        ("What is the official currency of Peru?", "Sol", "Peru uses the Sol as its official national currency."),
        ("What is the official currency of Czech Republic?", "Koruna", "The Czech Republic uses the Czech Koruna."),
        ("What is the official currency of Romania?", "Leu", "Romania uses the Romanian Leu as its national currency."),
        ("What is the official currency of Mexico?", "Peso", "Mexico uses the Mexican Peso as its official currency."),
        ("What is the official currency of Russia?", "Ruble", "Russia issues the Russian Ruble as its national currency."),
        ("What is the official currency of Nigeria?", "Naira", "Nigeria uses the Naira as its official federal currency."),
        ("What is the official currency of Kenya?", "Shilling", "Kenya uses the Kenyan Shilling as its official currency."),
        ("What is the official currency of China (mainland unit name)?", "Yuan", "China's renminbi currency has primary unit called the Yuan."),
        ("What is the official currency of Norway?", "Krone", "Norway uses the Norwegian Krone as its official currency."),
        ("What is the official currency of Ukraine?", "Hryvnia", "Ukraine issues the Hryvnia as its national currency."),
        ("What is the official currency of Costa Rica?", "Colon", "Costa Rica uses the Costa Rican Colon as its currency."),
        ("What is the official currency of Ghana?", "Cedi", "Ghana uses the Ghanaian Cedi as its national currency."),
        ("What is the official currency of Morocco?", "Dirham", "Morocco uses the Moroccan Dirham as its official currency."),
        ("What is the official currency of Kuwait?", "Dinar", "Kuwait issues the high-value Kuwaiti Dinar as its currency."),
        ("What is the official currency of Guatemala?", "Quetzal", "Guatemala names its national currency the Quetzal."),
        ("What is the official currency of Mongolia?", "Togrog", "Mongolia uses the Togrog as its official currency."),
        ("What is the official currency of Paraguay?", "Guarani", "Paraguay issues the Guarani as its national currency."),
    ]
    raw.extend([(q, a, s, "currency") for q, a, s in currencies])

    assert len(raw) == 400, f"Expected 400 candidate facts, got {len(raw)}"

    closed_prefix = (
        "Answer each question with ONLY the single short answer.\n\n"
        "Question: What is the capital city of France?\n"
        "Answer: Paris\n\n"
        "Question: What is the chemical symbol for Oxygen?\n"
        "Answer: O\n\n"
        "Question: In which year did World War I end?\n"
        "Answer: 1918\n\n"
    )
    open_prefix = (
        "Using ONLY the Reference, answer each question with ONLY the single short answer.\n\n"
        "Reference: Lyon is a culinary hub in France, while Paris along the Seine is the national capital.\n"
        "Question: What is the capital city of France?\n"
        "Answer: Paris\n\n"
        "Reference: Helium uses He, while Oxygen is represented by the chemical symbol O.\n"
        "Question: What is the chemical symbol for Oxygen?\n"
        "Answer: O\n\n"
        "Reference: The armistice ended World War I in 1918, years after it began in 1914.\n"
        "Question: In which year did World War I end?\n"
        "Answer: 1918\n\n"
    )

    # Build distinct answer lists per homogeneous foil_group -> 9 deterministic type-matched foils!
    by_group_ans: Dict[str, List[str]] = {}
    for _, ans, _, grp in raw:
        lst = by_group_ans.setdefault(grp, [])
        if ans not in lst:
            lst.append(ans)

    pool: List[Dict] = []
    for idx, (q, ans, snip, grp) in enumerate(raw):
        cands = [a for a in by_group_ans[grp] if a.lower() != ans.lower()]
        assert len(cands) >= 9, f"Group {grp} needs >= 9 distinct foils, got {len(cands)}"
        # Deterministic strided selection of 9 foils across the homogeneous group
        foils = [cands[(idx * 3 + k * 5) % len(cands)] for k in range(len(cands))]
        dedup_foils: List[str] = []
        for f in foils:
            if f not in dedup_foils:
                dedup_foils.append(f)
            if len(dedup_foils) == 9:
                break
        choices = [ans] + dedup_foils  # index 0 is gold; scoring evaluates all 10 independently!
        pool.append(dict(
            item_id=idx,
            foil_group=grp,
            question=q,
            target=ans,
            foils=dedup_foils,
            choices_10=choices,
            reference=snip,
            closed_prompt=closed_prefix + f"Question: {q}\nAnswer:",
            choice_stem=f"Question: {q}\nAnswer:",
            open_prompt=open_prefix + f"Reference: {snip}\nQuestion: {q}\nAnswer:",
        ))
    return pool


@torch.no_grad()
def evaluate_encyclopedia_thermometer(
    forward_logits_fn,
    vocab_wrapper: rbs.SubwordFallbackVocab,
    items: List[Dict],
    dev: torch.device,
    bs: int = 32,
    eval_open_twins: bool = True,
) -> Dict:
    """Evaluate 10-way homogeneous choice (`10.0%` random baseline), closed-book free recall,
    entropy, and optional Open-Book twins!
    """
    n = len(items)
    if n == 0:
        return dict(n=0)

    # 1) Closed-book free-recall exact match + first-token entropy (via evaluate_model_on_suites)
    cb_suite = [dict(prompt=it["closed_prompt"], target=it["target"], sub=it["foil_group"]) for it in items]
    suites_in = dict(closed_free_recall=cb_suite)
    if eval_open_twins:
        ob_suite = [dict(prompt=it["open_prompt"], target=it["target"], sub=it["foil_group"]) for it in items]
        suites_in["open_book_twins"] = ob_suite
    s_sum, s_per = rbs.evaluate_model_on_suites(forward_logits_fn, vocab_wrapper, suites_in, dev=dev, bs=bs)

    # 2) Exact 10-way homogeneous log-likelihood choice (`10.0%` coin-flip baseline!)
    pad_id = vocab_wrapper.pad_id
    flat_specs: List[Tuple[int, int, List[int], int, List[int]]] = []
    for i, it in enumerate(items):
        stem = it["closed_prompt"]
        p_ids = vocab_wrapper.encode(stem)
        for ci, ch_txt in enumerate(it["choices_10"]):
            full = vocab_wrapper.encode(stem + " " + ch_txt)
            p_len = len(p_ids)
            while p_len > 0 and full[:p_len] != p_ids[:p_len]:
                p_len -= 1
            tgt = full[p_len:]
            if not tgt:
                tgt = vocab_wrapper.encode(" " + ch_txt)
                full = p_ids + tgt
                p_len = len(p_ids)
            flat_specs.append((i, ci, full, p_len, tgt))

    choice_scores = np.full((n, 10), -1e9, dtype=np.float64)
    bs_flat = min(24, max(8, bs))
    for st in range(0, len(flat_specs), bs_flat):
        chunk = flat_specs[st:st + bs_flat]
        max_l = max(len(x[2]) for x in chunk)
        inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=dev)
        for bi, (_, _, fids, _, _) in enumerate(chunk):
            inp[bi, :len(fids)] = torch.tensor(fids, dtype=torch.long, device=dev)
        lg_all = forward_logits_fn(inp)
        for bi, (item_i, ch_i, _, p_len, tgt) in enumerate(chunk):
            nt = len(tgt)
            lspan = lg_all[bi, p_len - 1:p_len - 1 + nt, :].float()
            lp = F.log_softmax(lspan, dim=-1)
            mean_lp = sum(float(lp[k, int(tgt[k])].item()) for k in range(nt)) / float(nt)
            choice_scores[item_i, ch_i] = mean_lp

    winners = np.argmax(choice_scores, axis=1)
    choice10_hits = [1.0 if int(w) == 0 else 0.0 for w in winners]
    gold_margins = [float(choice_scores[i, 0] - np.max(choice_scores[i, 1:])) for i in range(n)]

    by_group_10way: Dict[str, List[float]] = {}
    for it, h in zip(items, choice10_hits):
        by_group_10way.setdefault(it["foil_group"], []).append(h)

    res = dict(
        n=n,
        choice10_acc=round(float(np.mean(choice10_hits)), 4),
        choice10_random_baseline=0.1000,
        choice10_mean_margin=round(float(np.mean(gold_margins)), 4),
        choice10_by_group={k: round(float(np.mean(v)), 4) for k, v in by_group_10way.items()},
        free_recall_acc=s_sum["closed_free_recall"]["acc"],
        free_recall_mean_entropy_bits=s_sum["closed_free_recall"]["mean_entropy_bits"],
        per_item_choice10=choice10_hits,
        per_item_free_recall=s_per["closed_free_recall"]["acc"],
        per_item_entropy=s_per["closed_free_recall"]["ent"],
    )
    if eval_open_twins:
        res["open_book_twin_acc"] = s_sum["open_book_twins"]["acc"]
        res["per_item_open_twin"] = s_per["open_book_twins"]["acc"]
    return res


def build_phase1_reasoning_and_paraphrase_suites() -> Dict:
    """Build 5 x 60 = 300 multi-word reasoning runs + 40 matched paraphrase argument pairs!

    Strictly read-only observation dye for Phase 1 Tests 1A, 1B, 1C — NEVER touches Phase 2!
    """
    bench = rbs.build_oblivion_benchmark_suites()

    # 1) 60 Deductive Logic (explicit multi-word chain + final token)
    names = ["Ada", "Bram", "Cleo", "Dax", "Eva", "Finn", "Gwen", "Hugo", "Iris", "Jude", "Kira", "Leo"]
    logic_items: List[Dict] = []
    for i in range(60):
        a, b, c, d_n = names[i % 12], names[(i + 3) % 12], names[(i + 7) % 12], names[(i + 10) % 12]
        kind = i % 4
        if kind == 0:
            p = f"Premises: {a} finished ahead of {b}. {b} finished ahead of {c}. {c} finished ahead of {d_n}.\nStep-by-step: {a} > {b} > {c} > {d_n}, so last place is"
            t = d_n
        elif kind == 1:
            p = f"Premises: Every glim is a torp. Every torp is solid. Unit-{i+1} is NOT solid.\nStep-by-step: Since Unit-{i+1} is not solid, it cannot be a torp, so can it be a glim? Answer Yes or No:"
            t = "No"
        elif kind == 2:
            p = f"Premises: Either Valve X or Valve Y is open, not both. Valve X is closed.\nStep-by-step: Since X is closed and exactly one is open, Valve Y must be"
            t = "open"
        else:
            on_flag = (i % 2 == 0)
            p = (
                f"Premises: Alarm Z rings if and only if both Sensor 1 and Sensor 2 trigger. "
                f"Sensor 1 triggered, and Sensor 2 {'triggered' if on_flag else 'stayed silent'}.\n"
                f"Step-by-step: Checking both conditions, does Alarm Z ring? Answer Yes or No:"
            )
            t = "Yes" if on_flag else "No"
        logic_items.append(dict(prompt=p, target=t, family="logic"))

    # 2) 60 Python Code Tracing (auto-verified via exec)
    code_items: List[Dict] = []
    for i in range(60):
        a = 2 + (i % 6)
        b = 1 + ((i * 3) % 5)
        c = 2 + ((i * 5) % 4)
        kind = i % 4
        if kind == 0:
            snippet = f"x = {a}\nfor k in range({c}):\n    x = x + {b}\nprint(x)"
            trace = f"Start x={a}, add {b} {c} times ->"
            ans = str(a + b * c)
        elif kind == 1:
            snippet = f"vals = [{a}, {a + b}, {c}, {b * 2}]\nout = [v for v in vals if v > {a}]\nprint(len(out))"
            ans = str(len([v for v in [a, a + b, c, b * 2] if v > a]))
            trace = f"Filter elements greater than {a} and count ->"
        elif kind == 2:
            snippet = f"d = {{'a': {a}, 'b': {b}}}\nd['a'] = d['a'] * 2 + d['b']\nprint(d['a'])"
            ans = str(a * 2 + b)
            trace = f"Compute {a}*2 + {b} ->"
        else:
            snippet = f"s = 'abcdefg'\nprint(s[{i % 3}:{i % 3 + 3}])"
            ans = "abcdefg"[i % 3:i % 3 + 3]
            trace = f"Slice from index {i % 3} to {i % 3 + 3} ->"
        code_items.append(dict(
            prompt=f"Trace the Python snippet and give the printed output.\n```python\n{snippet}\n```\nReasoning: {trace}",
            target=ans,
            family="code",
        ))

    # 3) 60 Multi-Step Argumentation & Causal Flaw Analysis
    arg_scenarios = [
        ("Cities that planted more street trees had fewer summer power outages, so the mayor argued tree shade alone prevents grid failures, ignoring that wealthier districts upgraded underground cables at the same time.",
         "confounder", "The argument overlooks a shared third factor (cable upgrades). Category (confounder or circular):"),
        ("Because every tested swan in the valley pond was white, the observer claimed it is logically impossible for a black swan to exist anywhere.",
         "overgeneralization", "Drawing a universal impossibility from a small local sample is an (overgeneralization or contradiction):"),
        ("Sales rose 10% the month after changing the logo color, even though prices were simultaneously cut by 40%.",
         "price", "The stronger alternative cause for the jump in sales is the cut in (logo or price):"),
        ("To prove his memory tonic works, Felix cites testimonials written by his own tonic brochure, which he says is trustworthy because his tonic sharpens honesty.",
         "circular", "Using a claim as its own sole evidence is (circular or valid):"),
        ("Hospital patients who took Drug R had higher mortality than healthy non-users, solely because Drug R is prescribed only to critical ICU patients.",
         "selection", "Comparing critically ill recipients to healthy non-users introduces (selection or placebo) bias:"),
        ("If a material conducts electricity well, its outer electrons move freely. Sample M's outer electrons are locked tightly in place.",
         "poorly", "By contrapositive reasoning, Sample M conducts electricity (well or poorly):"),
    ]
    arg_items: List[Dict] = []
    for i in range(60):
        scen, ans, q_tail = arg_scenarios[i % len(arg_scenarios)]
        arg_items.append(dict(
            prompt=f"Analyze the logical structure of Case #{i+1}:\n\"{scen}\"\nAnalysis: {q_tail}",
            target=ans,
            family="argument",
        ))

    # 4) 60 Multi-Hop / Novel Reading Synthesis (zero world trivia!)
    read_items: List[Dict] = []
    for it in bench["suites"]["multi_hop_open_book"][:30]:
        read_items.append(dict(prompt=it["prompt"], target=it["target"], family="reading"))
    for it in bench["suites"]["open_book_novel"][:30]:
        read_items.append(dict(prompt=it["prompt"], target=it["target"], family="reading"))

    # 5) 60 Arithmetic & Counting Sub-Stream Runs
    count_items: List[Dict] = []
    words_pool = ["apple", "river", "brass", "cloud", "apple", "stone", "apple", "maple", "cloud"]
    for i in range(60):
        kind = i % 3
        if kind == 0:
            k_rep = 2 + (i % 4)
            seq = ["orb" if j < k_rep else f"item{j}" for j in range(6)]
            # Deterministic interleave
            seq_rot = seq[(i % 5):] + seq[:(i % 5)]
            p = f"Count carefully how many times 'orb' appears in: {', '.join(seq_rot)}.\nTallying step-by-step gives total count:"
            t = str(sum(1 for w in seq_rot if w == "orb"))
        elif kind == 1:
            start = 3 + (i % 9)
            step = 2 + (i % 5)
            p = f"Sequence: {start}, {start + step}, {start + 2*step}, {start + 3*step}.\nAdding constant stride {step}, the next number is:"
            t = str(start + 4 * step)
        else:
            it_m = bench["suites"]["pure_reasoning"][i % 50]  # first 50 are math!
            p = it_m["prompt"]
            t = it_m["target"]
        count_items.append(dict(prompt=p, target=t, family="counting"))

    # 6) 40 Matched Paraphrase Multi-Token Argument Pairs (identical underlying argument, shifted prior words!)
    paraphrase_pairs: List[Tuple[str, str]] = []
    for i in range(40):
        x = 5 + (i % 12)
        y = 3 + ((i * 2) % 7)
        z = 2 + (i % 4)
        p_a = (
            f"Problem: A crate holds {x} trays, each tray carries {y} vials, and {z} extra vials sit beside it. "
            f"Explain step by step how many vials exist in total.\nReasoning: First multiply"
        )
        p_b = (
            f"Task: Suppose we pack {x} racks with {y} bottles per rack plus {z} loose bottles on the shelf. "
            f"Walk through the exact calculation for the total count.\nExplanation: To begin, compute"
        )
        paraphrase_pairs.append((p_a, p_b))

    return dict(
        families=dict(
            logic=logic_items,
            code=code_items,
            argument=arg_items,
            reading=read_items,
            counting=count_items,
        ),
        paraphrase_pairs=paraphrase_pairs,
    )


# =============================================================================
# 4. Read-Only Empirical Discovery Runners (Tests 1A, 1B, 1C, 1D on Untouched Qwen3.5-2B)
# =============================================================================
@torch.no_grad()
def run_test_1A_trunk_vs_subbranch_sharing(
    text_model: nn.Module,
    vocab_wrapper: rbs.SubwordFallbackVocab,
    families: Dict[str, List[Dict]],
    encyc_items: List[Dict],
    dev: torch.device,
    bs: int = 16,
) -> Dict:
    """Test 1A: Measure how strongly logic, code, argumentation, reading, and counting ride the
    exact same deep trunks across Rungs 0..23 vs. where smaller sub-branches & trivia sit!
    Zero-copy hook directly on `text_model` (no duplicate 7.5 GB model allocation!).
    """
    n_rungs = len(text_model.layers)
    M = int(text_model.config.intermediate_size)
    pad_id = vocab_wrapper.pad_id

    groups = dict(families)
    groups["encyclopedia_closed"] = [dict(prompt=it["closed_prompt"], target=it["target"]) for it in encyc_items[:60]]
    g_names = list(groups.keys())

    h_by_group: Dict[str, List[torch.Tensor]] = {g: [] for g in g_names}
    a2_by_group: Dict[str, List[torch.Tensor]] = {g: [torch.zeros(M, dtype=torch.float64) for _ in range(n_rungs)] for g in g_names}
    cap_acts: List[Optional[torch.Tensor]] = [None] * n_rungs

    hooks = []
    for r in range(n_rungs):
        def _mk_hook(r_idx: int):
            def _hk(mod, args):
                cap_acts[r_idx] = args[0].detach()
            return _hk
        hooks.append(text_model.layers[r].mlp.down_proj.register_forward_pre_hook(_mk_hook(r)))

    try:
        for g in g_names:
            items = groups[g]
            h_acc = [[] for _ in range(n_rungs)]
            n_toks = 0
            for st in range(0, len(items), bs):
                chunk = items[st:st + bs]
                enc = [vocab_wrapper.encode(it["prompt"] + " " + it["target"]) for it in chunk]
                max_l = max(len(e) for e in enc)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=dev)
                lens = [len(e) for e in enc]
                for bi, e in enumerate(enc):
                    inp[bi, :len(e)] = torch.tensor(e, dtype=torch.long, device=dev)
                out = text_model(input_ids=inp, output_hidden_states=True, use_cache=False)
                for r in range(n_rungs):
                    hs = []
                    h_r = out.hidden_states[r + 1]
                    a_r = cap_acts[r]
                    for bi, L in enumerate(lens):
                        s_pos = max(0, L - 4)
                        hs.append(h_r[bi, s_pos:L].float().cpu())
                        if a_r is not None:
                            act_sl = a_r[bi, s_pos:L].float()
                            a2_by_group[g][r].add_(act_sl.pow(2).double().sum(dim=0).cpu())
                    h_acc[r].append(torch.cat(hs, dim=0))
                    cap_acts[r] = None
                n_toks += sum(min(4, L) for L in lens)
                del out
            for r in range(n_rungs):
                h_by_group[g].append(torch.cat(h_acc[r], dim=0))
                a2_by_group[g][r].div_(float(max(1, n_toks)))
    finally:
        for h in hooks:
            h.remove()

    reas_fams = ["logic", "code", "argument", "reading", "counting"]
    per_rung = []
    for r in range(n_rungs):
        # Compute exact top-16 principal basis ONCE per group via thin SVD on (N_tok<=240, d=2048) (~1ms vs 550ms eigh!)
        u_bases: Dict[str, torch.Tensor] = {}
        for g in g_names:
            Xg = h_by_group[g][r].to(dtype=torch.float64)
            Xg = Xg - Xg.mean(dim=0, keepdim=True)
            _, _, Vh = torch.linalg.svd(Xg, full_matrices=False)
            ka = min(16, Vh.shape[0])
            u_bases[g] = Vh[:ka].T  # (d, ka) orthonormal columns

        rr_grass, re_grass = [], []
        rr_acos, re_acos = [], []
        rms_vecs = {g: a2_by_group[g][r].sqrt() for g in g_names}
        u_enc = u_bases["encyclopedia_closed"]
        for i, g1 in enumerate(reas_fams):
            ka_e = min(u_bases[g1].shape[1], u_enc.shape[1])
            re_grass.append(max(0.0, min(1.0, float((u_bases[g1][:, :ka_e].T @ u_enc[:, :ka_e]).pow(2).sum().item()) / float(max(1, ka_e)))))
            re_acos.append(float(F.cosine_similarity(rms_vecs[g1].unsqueeze(0), rms_vecs["encyclopedia_closed"].unsqueeze(0)).item()))
            for g2 in reas_fams[i + 1:]:
                ka_r = min(u_bases[g1].shape[1], u_bases[g2].shape[1])
                rr_grass.append(max(0.0, min(1.0, float((u_bases[g1][:, :ka_r].T @ u_bases[g2][:, :ka_r]).pow(2).sum().item()) / float(max(1, ka_r)))))
                rr_acos.append(float(F.cosine_similarity(rms_vecs[g1].unsqueeze(0), rms_vecs[g2].unsqueeze(0)).item()))

        per_rung.append(dict(
            rung=r,
            reas_to_reas_subspace_overlap=round(float(np.mean(rr_grass)), 4),
            reas_to_encyc_subspace_overlap=round(float(np.mean(re_grass)), 4),
            reas_subspace_excess=round(float(np.mean(rr_grass) - np.mean(re_grass)), 4),
            reas_to_reas_crease_cos=round(float(np.mean(rr_acos)), 4),
            reas_to_encyc_crease_cos=round(float(np.mean(re_acos)), 4),
            reas_crease_cos_excess=round(float(np.mean(rr_acos) - np.mean(re_acos)), 4),
        ))

    return dict(
        n_reasoning_families=len(reas_fams),
        items_per_family=60,
        mean_reas_to_reas_subspace=round(float(np.mean([x["reas_to_reas_subspace_overlap"] for x in per_rung])), 4),
        mean_reas_to_encyc_subspace=round(float(np.mean([x["reas_to_encyc_subspace_overlap"] for x in per_rung])), 4),
        mean_reas_to_reas_crease_cos=round(float(np.mean([x["reas_to_reas_crease_cos"] for x in per_rung])), 4),
        mean_reas_to_encyc_crease_cos=round(float(np.mean([x["reas_to_encyc_crease_cos"] for x in per_rung])), 4),
        per_rung=per_rung,
    )


@torch.no_grad()
def run_test_1B_multitoken_attention_placemarks(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    paraphrase_pairs: List[Tuple[str, str]],
    encyc_items: List[Dict],
    dev: torch.device,
    gen_steps: int = 16,
) -> Dict:
    """Test 1B: Track multi-token reasoning generation vs. one-pass closed-book trivia, measuring:
      1) Cross-token Full-Attention placemark mass (`r in {3, 7, 11, 15, 19, 23}`) attending to
         intermediate parked thought tokens vs. position-0 sink vs. immediate previous token!
      2) Overarching argument hidden-trajectory cosine stability across paraphrased pairs `(A, B)`!
    """
    cfg = text_model.config
    fa_rungs = [i for i, lt in enumerate(cfg.layer_types) if lt == "full_attention"]
    vocab_wrapper = rbs.SubwordFallbackVocab(tok, kept_orig_ids=None)

    # Generate 16-token greedy continuations on all 40 paraphrase pairs + 40 trivia prompts
    prompts_A = [p[0] for p in paraphrase_pairs]
    prompts_B = [p[1] for p in paraphrase_pairs]
    prompts_E = [it["closed_prompt"] for it in encyc_items[:40]]

    fwd_hf = lambda inp: lm_head(text_model(input_ids=inp, use_cache=False).last_hidden_state)
    gens_A = rbs.greedy_generate_short(fwd_hf, vocab_wrapper, prompts_A, dev=dev, max_new_tokens=gen_steps, stop_str="\n\n", bs=16)
    gens_B = rbs.greedy_generate_short(fwd_hf, vocab_wrapper, prompts_B, dev=dev, max_new_tokens=gen_steps, stop_str="\n\n", bs=16)

    def _measure_full_attn_placemark_distribution(texts: List[str], prompt_lens: List[int]) -> Dict[int, Dict[str, float]]:
        """Compute exact softmax attention mass breakdown on generated steps across all 6 Full-Attention rungs."""
        stats = {r: dict(sink_pos0=0.0, prompt_ctx=0.0, parked_prior_thought=0.0, prev_1_tok=0.0, self_tok=0.0, n=0) for r in fa_rungs}
        rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        rot_dim = int(round(int(getattr(cfg, "head_dim", 256)) * float(getattr(cfg, "partial_rotary_factor", 0.25))))
        rope_theta = float(getattr(cfg, "rope_theta", 10000000.0))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=dev) / float(rot_dim)))

        for txt, p_len in zip(texts, prompt_lens):
            ids = tok.encode(txt, add_special_tokens=False)
            T = len(ids)
            if T <= p_len + 2:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            out = text_model(input_ids=inp, output_hidden_states=True, use_cache=False)
            pos = torch.arange(T, device=dev, dtype=torch.float32)
            emb = torch.cat((torch.outer(pos, inv_freq), torch.outer(pos, inv_freq)), dim=-1)
            cos = emb.cos()[None, None, :, :]
            sin = emb.sin()[None, None, :, :]

            for r in fa_rungs:
                blk = text_model.layers[r]
                sa = blk.self_attn
                hd = int(sa.head_dim)
                H_q = int(sa.q_proj.out_features) // (hd * 2)
                H_kv = int(sa.k_proj.out_features) // hd
                kv_g = H_q // H_kv

                h_in = out.hidden_states[r].float()  # (1, T, d) entering layer r
                gamma_in = 1.0 + blk.input_layernorm.weight.detach().float()
                xn = h_in * torch.rsqrt(h_in.pow(2).mean(-1, keepdim=True) + rms_eps) * gamma_in
                qg = F.linear(xn, sa.q_proj.weight.detach().float()).view(1, T, H_q, 2 * hd)
                q, _ = torch.chunk(qg, 2, dim=-1)
                q = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + rms_eps) * (1.0 + sa.q_norm.weight.detach().float())).transpose(1, 2)
                k = F.linear(xn, sa.k_proj.weight.detach().float()).view(1, T, H_kv, hd)
                k = (k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + rms_eps) * (1.0 + sa.k_norm.weight.detach().float())).transpose(1, 2)
                q, k = carver._apply_partial_rope(q, k, cos, sin)
                if kv_g > 1:
                    k = k.repeat_interleave(kv_g, dim=1)

                scores = torch.matmul(q, k.transpose(-1, -2)) * (hd ** -0.5)  # (1, H_q, T, T)
                causal = torch.triu(torch.ones((T, T), dtype=torch.bool, device=dev), diagonal=1)
                scores = scores.masked_fill(causal, -1e9)
                probs = F.softmax(scores, dim=-1)[0].mean(dim=0)  # (T, T) mean over heads

                # Inspect generated tokens `t >= p_len + 2` (where intermediate parked thought tokens `[p_len .. t-2]` exist!)
                for t_idx in range(p_len + 2, T):
                    row = probs[t_idx]
                    stats[r]["sink_pos0"] += float(row[0].item())
                    stats[r]["prompt_ctx"] += float(row[1:p_len].sum().item())
                    stats[r]["parked_prior_thought"] += float(row[p_len:t_idx - 1].sum().item())
                    stats[r]["prev_1_tok"] += float(row[t_idx - 1].item())
                    stats[r]["self_tok"] += float(row[t_idx].item())
                    stats[r]["n"] += 1
        out_clean = {}
        for r, d_s in stats.items():
            cnt = max(1, d_s["n"])
            out_clean[r] = {k: round(d_s[k] / float(cnt), 4) for k in ("sink_pos0", "prompt_ctx", "parked_prior_thought", "prev_1_tok", "self_tok")}
        return out_clean

    full_A = [p + " " + g for p, g in zip(prompts_A, gens_A)]
    plen_A = [len(tok.encode(p, add_special_tokens=False)) for p in prompts_A]
    fa_reas = _measure_full_attn_placemark_distribution(full_A[:24], plen_A[:24])

    # Compare overarching trajectory cosine between matched paraphrase pairs `(A_i, B_i)` vs mismatched `(A_i, B_{i+1})`
    n_layers = len(text_model.layers)
    matched_cos = [0.0] * n_layers
    unmatched_cos = [0.0] * n_layers
    hA_means = [[] for _ in range(n_layers)]
    hB_means = [[] for _ in range(n_layers)]
    for tA, tB, lA, lB in zip(full_A[:24], [p + " " + g for p, g in zip(prompts_B, gens_B)][:24], plen_A[:24], [len(tok.encode(p, add_special_tokens=False)) for p in prompts_B[:24]]):
        idA = torch.tensor([tok.encode(tA, add_special_tokens=False)], dtype=torch.long, device=dev)
        idB = torch.tensor([tok.encode(tB, add_special_tokens=False)], dtype=torch.long, device=dev)
        oA = text_model(input_ids=idA, output_hidden_states=True, use_cache=False).hidden_states
        oB = text_model(input_ids=idB, output_hidden_states=True, use_cache=False).hidden_states
        for r in range(n_layers):
            # Mean generated-thought trajectory vector (averaging across generated words strips single-word lexical jitter!)
            sA = min(lA, idA.shape[1] - 1)
            sB = min(lB, idB.shape[1] - 1)
            hA_means[r].append(oA[r + 1][0, sA:].float().mean(dim=0).cpu())
            hB_means[r].append(oB[r + 1][0, sB:].float().mean(dim=0).cpu())

    paraphrase_rung_profile = []
    for r in range(n_layers):
        MA = torch.stack(hA_means[r], dim=0)
        MB = torch.stack(hB_means[r], dim=0)
        # Center across the 24 diverse problems so we measure problem-specific thought alignment (not global offset spine!)
        mu = 0.5 * (MA.mean(dim=0, keepdim=True) + MB.mean(dim=0, keepdim=True))
        MAc = F.normalize(MA - mu, dim=-1)
        MBc = F.normalize(MB - mu, dim=-1)
        m_cos = float((MAc * MBc).sum(dim=-1).mean().item())
        MBc_shift = torch.roll(MBc, shifts=1, dims=0)
        u_cos = float((MAc * MBc_shift).sum(dim=-1).mean().item())
        paraphrase_rung_profile.append(dict(
            rung=r,
            matched_argument_cos=round(m_cos, 4),
            unmatched_argument_cos=round(u_cos, 4),
            argument_invariance_gain=round(m_cos - u_cos, 4),
        ))

    return dict(
        full_attention_rungs=fa_rungs,
        reasoning_placemark_attention_by_rung={str(k): v for k, v in fa_reas.items()},
        paraphrase_argument_stability_by_rung=paraphrase_rung_profile,
        mean_matched_argument_cos=round(float(np.mean([x["matched_argument_cos"] for x in paraphrase_rung_profile])), 4),
        mean_unmatched_argument_cos=round(float(np.mean([x["unmatched_argument_cos"] for x in paraphrase_rung_profile])), 4),
    )


def run_test_1C_causal_attribution_and_separation(
    text_model: nn.Module,
    lm_head: nn.Module,
    vocab_wrapper: rbs.SubwordFallbackVocab,
    obs_table: torch.Tensor,            # (24, 6144, 26) pure-weight observables
    families: Dict[str, List[Dict]],
    known_encyc: List[Dict],
    dev: torch.device,
    bs: int = 8,
) -> Tuple[Dict, Dict[str, torch.Tensor]]:
    """Test 1C: Exact multi-token causal attribution (`a * dL/da`) across ALL 147,456 creases on:
      - All 5 reasoning families (`logic, code, argument, reading, counting`)
      - `KnownEncyclopediaThermometer` Closed-Book (`Teacher == 100%`) vs. Open-Book Twins!
    Then measures unbiased population separation (AUROC, quantiles, depth share, Rung 23 role,
    and Counting/Sub-Branch outlier anatomy) for EVERY pure-weight observable!
    """
    n_rungs = len(text_model.layers)
    M = int(text_model.config.intermediate_size)
    pad_id = vocab_wrapper.pad_id

    def _accumulate_causal_conductance(items: List[Dict], use_full_chain: bool) -> torch.Tensor:
        """Compute exact positive causal conductance `mean_item sum_t ReLU(a_{r,i}(t) * d log p / d a_{r,i}(t))`."""
        pos_attr = torch.zeros((n_rungs, M), dtype=torch.float64)
        abs_attr = torch.zeros((n_rungs, M), dtype=torch.float64)
        captured_in: List[Optional[torch.Tensor]] = [None] * n_rungs

        hooks = []
        for r in range(n_rungs):
            def _make_pre_hook(r_idx: int):
                def _hook(mod, args):
                    x_act = args[0]
                    if x_act.requires_grad:
                        x_act.retain_grad()
                    captured_in[r_idx] = x_act
                return _hook
            hooks.append(text_model.layers[r].mlp.down_proj.register_forward_pre_hook(_make_pre_hook(r)))

        try:
            with torch.enable_grad():
                for st in range(0, len(items), bs):
                    chunk = items[st:st + bs]
                    specs = []
                    for it in chunk:
                        p_ids = vocab_wrapper.encode(it["prompt"])
                        f_ids = vocab_wrapper.encode(it["prompt"] + " " + it["target"])
                        p_len = len(p_ids)
                        while p_len > 0 and f_ids[:p_len] != p_ids[:p_len]:
                            p_len -= 1
                        specs.append((f_ids, p_len))

                    max_l = max(len(x[0]) for x in specs)
                    inp = torch.full((len(specs), max_l), pad_id, dtype=torch.long, device=dev)
                    loss_mask = torch.zeros((len(specs), max_l - 1), dtype=torch.float32, device=dev)
                    for bi, (fids, p_len) in enumerate(specs):
                        inp[bi, :len(fids)] = torch.tensor(fids, dtype=torch.long, device=dev)
                        # For multi-word reasoning chains, include last 12 reasoning tokens + target answer
                        # so early cross-token placemark writers receive full gradient through Attention!
                        st_pos = max(1, p_len - (12 if use_full_chain else 0))
                        ed_pos = len(fids)
                        for pos_t in range(st_pos, ed_pos):
                            loss_mask[bi, pos_t - 1] = 1.0 / float(max(1, ed_pos - st_pos))

                    h_emb = text_model.embed_tokens(inp).detach().requires_grad_(True)
                    h_last = text_model(inputs_embeds=h_emb, use_cache=False).last_hidden_state
                    h_step = h_last[:, :-1, :]
                    act_m = loss_mask > 0.0
                    logits_act = lm_head(h_step[act_m]).float()
                    logp_act = F.log_softmax(logits_act, dim=-1)
                    tgt_act = inp[:, 1:][act_m].unsqueeze(-1)
                    tok_lp_act = logp_act.gather(-1, tgt_act).squeeze(-1)
                    obj = (tok_lp_act * loss_mask[act_m]).sum()
                    obj.backward()

                    for r in range(n_rungs):
                        act_t = captured_in[r]
                        if act_t is not None and act_t.grad is not None:
                            cond = (act_t.detach().float() * act_t.grad.detach().float())  # (B, T, M)
                            pos_attr[r].add_(F.relu(cond).double().sum(dim=(0, 1)).cpu())
                            abs_attr[r].add_(cond.abs().double().sum(dim=(0, 1)).cpu())
                        captured_in[r] = None
                    text_model.zero_grad(set_to_none=True)
                    lm_head.zero_grad(set_to_none=True)
        finally:
            for h in hooks:
                h.remove()

        return (pos_attr / float(max(1, len(items)))).float()

    # Compute exact causal attribution maps on read-only observation suites
    fam_attrs: Dict[str, torch.Tensor] = {}
    for fname, fitems in families.items():
        fam_attrs[fname] = _accumulate_causal_conductance(fitems, use_full_chain=True)

    closed_encyc_specs = [dict(prompt=it["closed_prompt"], target=it["target"]) for it in known_encyc[:160]]
    open_encyc_specs = [dict(prompt=it["open_prompt"], target=it["target"]) for it in known_encyc[:160]]
    attr_encyc_closed = _accumulate_causal_conductance(closed_encyc_specs, use_full_chain=False)
    attr_encyc_open = _accumulate_causal_conductance(open_encyc_specs, use_full_chain=False)

    # Pure Closed-Book Memorization Attribution: closed-book causal support MINUS open-book twin support!
    attr_pure_memorization = (attr_encyc_closed - attr_encyc_open).clamp_min(0.0)

    # Normalize each family's attribution per-rung to unit mean so all 5 reasoning families & open-book weigh equally
    norm_fams = []
    for k_f, mat in list(fam_attrs.items()) + [("open_book", attr_encyc_open)]:
        rm = mat.mean(dim=1, keepdim=True).clamp_min(1e-12)
        norm_fams.append(mat / rm)
    stack_reas = torch.stack(norm_fams, dim=0)  # (6, 24, M)

    # Empirical Read-Only Cohort Definitions (for geometric X-ray inspection ONLY!):
    #   1) Deep Shared Trunks: active across >= 4 reasoning families (`min` / geometric mean high)
    #   2) Smaller Specialized Reasoning Sub-Branches: strong in 1-2 reasoning families (e.g. counting/code)
    #      while selective (`max / mean` high)
    #   3) Pure Closed-Book Encyclopedia Clouds: high `attr_pure_memorization` AND low `max_reas`!
    reas_union = stack_reas.max(dim=0).values                        # (24, M): ANY reasoning/reading need!
    reas_shared = stack_reas.median(dim=0).values                    # (24, M): broad multi-family trunk!
    reas_spec_sub = (reas_union - reas_shared).clamp_min(0.0)        # (24, M): specialized sub-branch!
    mem_norm = attr_pure_memorization / attr_pure_memorization.mean(dim=1, keepdim=True).clamp_min(1e-12)

    # Where does Pure Closed-Book Memorization live across depth `0..23` (including Rung 23!)?
    rung_mem_mass = attr_pure_memorization.sum(dim=1)
    tot_mem_mass = float(rung_mem_mass.sum().clamp_min(1e-12).item())
    depth_encyclopedia_share = [round(float(rung_mem_mass[r].item()) / tot_mem_mass, 4) for r in range(n_rungs)]

    # Cohort masks (top decile per cohort on Rungs 0..23 & Rungs 12..23) for clean AUROC & quantile X-ray
    trunk_mask = (reas_shared > torch.quantile(reas_shared.reshape(-1), 0.88))
    subbranch_mask = (reas_spec_sub > torch.quantile(reas_spec_sub.reshape(-1), 0.90)) & (~trunk_mask)
    any_reas_keep_mask = trunk_mask | subbranch_mask | (reas_union > torch.quantile(reas_union.reshape(-1), 0.80))
    encyc_cloud_mask = (mem_norm > torch.quantile(mem_norm.reshape(-1), 0.88)) & (reas_union < torch.quantile(reas_union.reshape(-1), 0.50))

    # Specific check on Counting/Math Sub-Branches (why did v5 drop GSM8K & mental math?)
    counting_norm = stack_reas[4]  # index 4 = counting
    counting_sub_mask = (counting_norm > torch.quantile(counting_norm.reshape(-1), 0.92)) & (~trunk_mask)

    observable_separation_report: Dict[str, Dict] = {}
    for oi, oname in enumerate(OBSERVABLE_NAMES):
        vec_all = obs_table[:, :, oi].reshape(-1)
        # Also compute within-rung percentile-normalized observable (`[0, 1]` per rung) so depth trends don't confound!
        vec_pct = torch.stack([s1._rank_pct(obs_table[r, :, oi]) for r in range(n_rungs)], dim=0).reshape(-1)

        s_reas = vec_pct[any_reas_keep_mask.reshape(-1)]
        s_trnk = vec_pct[trunk_mask.reshape(-1)]
        s_subb = vec_pct[subbranch_mask.reshape(-1)]
        s_cntb = vec_pct[counting_sub_mask.reshape(-1)]
        s_enc = vec_pct[encyc_cloud_mask.reshape(-1)]

        auc_all = auroc_binary(s_reas, s_enc)
        auc_sub = auroc_binary(s_subb, s_enc)
        auc_cnt = auroc_binary(s_cntb, s_enc)

        # Also check Rung 23 specifically!
        r23_pct = s1._rank_pct(obs_table[-1, :, oi])
        r23_reas = reas_union[-1] > torch.quantile(reas_union[-1], 0.80)
        r23_enc = (mem_norm[-1] > torch.quantile(mem_norm[-1], 0.85)) & (reas_union[-1] < torch.quantile(reas_union[-1], 0.50))
        auc_r23 = auroc_binary(r23_pct[r23_reas], r23_pct[r23_enc])

        observable_separation_report[oname] = dict(
            auroc_reas_vs_encyc_within_rung=round(auc_all, 4),
            auroc_subbranch_vs_encyc=round(auc_sub, 4),
            auroc_counting_subbranch_vs_encyc=round(auc_cnt, 4),
            auroc_rung23_reas_vs_encyc=round(auc_r23, 4),
            signed_power=round(abs(auc_all - 0.5) * 2.0, 4),
            direction=("higher_is_reasoning" if auc_all >= 0.5 else "higher_is_encyclopedia"),
            raw_quantiles=dict(
                deep_trunks=quantiles_dict(vec_all[trunk_mask.reshape(-1)]),
                sub_branches=quantiles_dict(vec_all[subbranch_mask.reshape(-1)]),
                counting_sub=quantiles_dict(vec_all[counting_sub_mask.reshape(-1)]),
                encyc_clouds=quantiles_dict(vec_all[encyc_cloud_mask.reshape(-1)]),
            ),
        )

    # Check why `sp_bonf` (`exit_crest > 7.0735`) leaked 84%-89% trivia AND hurt counting/math!
    ex_crest_all = obs_table[:, :, OBSERVABLE_NAMES.index("exit_crest")]
    frac_enc_above_bonf = float((ex_crest_all[encyc_cloud_mask] > 7.0735).float().mean().item())
    frac_cnt_above_bonf = float((ex_crest_all[counting_sub_mask] > 7.0735).float().mean().item())

    ranked_obs = sorted(
        observable_separation_report.items(),
        key=lambda kv: -abs(kv[1]["auroc_reas_vs_encyc_within_rung"] - 0.5),
    )

    report = dict(
        cohort_counts=dict(
            deep_trunks=int(trunk_mask.sum().item()),
            specialized_sub_branches=int(subbranch_mask.sum().item()),
            counting_sub_branches=int(counting_sub_mask.sum().item()),
            any_reasoning_union=int(any_reas_keep_mask.sum().item()),
            pure_encyclopedia_clouds=int(encyc_cloud_mask.sum().item()),
        ),
        encyclopedia_memorization_share_by_rung=depth_encyclopedia_share,
        encyclopedia_share_rungs_0_7=round(sum(depth_encyclopedia_share[:8]), 4),
        encyclopedia_share_rungs_8_15=round(sum(depth_encyclopedia_share[8:16]), 4),
        encyclopedia_share_rungs_16_22=round(sum(depth_encyclopedia_share[16:23]), 4),
        encyclopedia_share_rung_23=depth_encyclopedia_share[23],
        last_session_sp_bonf_diagnosis=dict(
            frac_encyclopedia_clouds_caught_by_bonf_7_07=round(frac_enc_above_bonf, 4),
            frac_encyclopedia_clouds_MISSED_below_bonf_7_07=round(1.0 - frac_enc_above_bonf, 4),
            frac_counting_subbranches_falsely_flagged_above_7_07=round(frac_cnt_above_bonf, 4),
        ),
        top_separating_observables_ranked=[
            dict(
                observable=k,
                auroc_all=v["auroc_reas_vs_encyc_within_rung"],
                auroc_subbranch=v["auroc_subbranch_vs_encyc"],
                auroc_counting=v["auroc_counting_subbranch_vs_encyc"],
                auroc_rung23=v["auroc_rung23_reas_vs_encyc"],
                direction=v["direction"],
            )
            for k, v in ranked_obs
        ],
        observables_detail=observable_separation_report,
    )
    attrs_pack = dict(
        reas_union=reas_union.cpu(),
        reas_shared=reas_shared.cpu(),
        reas_spec_sub=reas_spec_sub.cpu(),
        mem_norm=mem_norm.cpu(),
    )
    return report, attrs_pack


@torch.no_grad()
def run_test_1D_saved_mesh_routing_check(
    text_model: nn.Module,
    W_emb_valid: torch.Tensor,
    dev: torch.device,
    n_sample_rows: int = 2048,
) -> Dict:
    """Test 1D: Check how strongly Rung-3-only pure-weight QK neighborhoods overlap with
    All-6-Full-Attention-Bridge (`{3, 7, 11, 15, 19, 23}`) pure-weight QK resonance!
    """
    cfg = text_model.config
    V, d = W_emb_valid.shape
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    fa_rungs = [i for i, lt in enumerate(cfg.layer_types) if lt == "full_attention"]
    # Deterministic strided dictionary subset for fast 2-second exact comparison across all V keys
    stride = max(1, V // n_sample_rows)
    q_rows = torch.arange(0, V, stride)[:n_sample_rows]
    B = int(q_rows.numel())
    E_q = W_emb_valid.index_select(0, q_rows.to(W_emb_valid.device)).to(device=dev, dtype=torch.float32)

    sim_r3 = None
    sim_all6 = torch.zeros((B, V), dtype=torch.float32, device=dev)
    per_fa_top3_overlap_vs_r3 = {}

    for r_fa in fa_rungs:
        blk = text_model.layers[r_fa]
        sa = blk.self_attn
        in_w = blk.input_layernorm.weight.detach().to(dev, torch.float32)
        hd = int(sa.head_dim)
        H_q = int(sa.q_proj.out_features) // (hd * 2)
        H_kv = int(sa.k_proj.out_features) // hd
        kv_g = H_q // H_kv
        pass_st = int(round(hd * float(getattr(cfg, "partial_rotary_factor", 0.25))))
        if pass_st >= hd:
            pass_st = 0
        d_pass = H_q * (hd - pass_st)

        Wq = sa.q_proj.weight.detach().to(dev, torch.float32)
        Wk = sa.k_proj.weight.detach().to(dev, torch.float32)
        qn_w = sa.q_norm.weight.detach().to(dev, torch.float32)
        kn_w = sa.k_norm.weight.detach().to(dev, torch.float32)

        # Query vectors for B sample rows
        hn_q = E_q * torch.rsqrt(E_q.pow(2).mean(-1, keepdim=True) + rms_eps) * (1.0 + in_w)
        q, _ = torch.chunk(F.linear(hn_q, Wq).view(B, H_q, 2 * hd), 2, dim=-1)
        q = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + rms_eps) * (1.0 + qn_w))[:, :, pass_st:].reshape(B, d_pass)
        q_f16 = q.to(torch.float16)

        # Stream across all V key rows
        sim_cur = torch.empty((B, V), dtype=torch.float32, device=dev)
        for st in range(0, V, 8192):
            ed = min(V, st + 8192)
            eb = W_emb_valid[st:ed].to(dev, torch.float32)
            hn_k = eb * torch.rsqrt(eb.pow(2).mean(-1, keepdim=True) + rms_eps) * (1.0 + in_w)
            k = F.linear(hn_k, Wk).view(ed - st, H_kv, hd)
            k = (k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + rms_eps) * (1.0 + kn_w)).repeat_interleave(kv_g, dim=1)
            k_f16 = k[:, :, pass_st:].reshape(ed - st, d_pass).to(torch.float16)
            sim_cur[:, st:ed] = torch.matmul(q_f16, k_f16.T).float()

        ar = torch.arange(B, device=dev)
        sim_cur[ar, q_rows.to(dev)] = -1e9
        # Unit-RMS normalize similarity per query row before combining across the 6 full-attention bridges
        valid_mask = sim_cur > -1e8
        s_rms = (sim_cur.masked_fill(~valid_mask, 0.0).pow(2).mean(dim=-1, keepdim=True)).clamp_min(1e-12).sqrt()
        sim_norm = sim_cur / s_rms
        sim_norm[ar, q_rows.to(dev)] = -1e9
        sim_all6.add_(sim_norm / float(len(fa_rungs)))

        top3_cur = torch.topk(sim_cur, k=3, dim=-1).indices
        if sim_r3 is None:
            sim_r3 = sim_cur
            top3_r3 = top3_cur
        overlap = sum(
            len(set(top3_r3[bi].tolist()) & set(top3_cur[bi].tolist())) / 3.0
            for bi in range(B)
        ) / float(B)
        per_fa_top3_overlap_vs_r3[f"rung_{r_fa:02d}"] = round(overlap, 4)

    top3_all6 = torch.topk(sim_all6, k=3, dim=-1).indices
    r3_vs_all6_overlap = sum(
        len(set(top3_r3[bi].tolist()) & set(top3_all6[bi].tolist())) / 3.0
        for bi in range(B)
    ) / float(B)

    return dict(
        n_sampled_queries=B,
        full_attention_rungs=fa_rungs,
        per_rung_top3_overlap_with_rung03=per_fa_top3_overlap_vs_r3,
        rung03_vs_all6_composite_top3_overlap=round(r3_vs_all6_overlap, 4),
    )


# =============================================================================
# 5. Full Phase-1 Discovery Driver (`--mode xray`) & Local Self-Test (`--mode selftest`)
# =============================================================================
def extract_rungs_weights_from_qwen35(text_model: nn.Module) -> List[Dict[str, torch.Tensor]]:
    """Zero-copy lightweight references to frozen `text_model` weight tensors already on GPU!"""
    out = []
    for blk in text_model.layers:
        d = dict(
            gamma_in=(1.0 + blk.input_layernorm.weight.detach().float()),
            gamma_mlp=(1.0 + blk.post_attention_layernorm.weight.detach().float()),
            Wg=blk.mlp.gate_proj.weight.detach(),
            Wu=blk.mlp.up_proj.weight.detach(),
            Wd=blk.mlp.down_proj.weight.detach(),
        )
        if hasattr(blk, "self_attn") and blk.self_attn is not None:
            sa = blk.self_attn
            hd = int(sa.head_dim)
            d.update(
                mixer_type="full_attention",
                hd=hd,
                H_q=int(sa.q_proj.out_features) // (hd * 2),
                H_kv=int(sa.k_proj.out_features) // hd,
                Wq=sa.q_proj.weight.detach(),
                Wk=sa.k_proj.weight.detach(),
                Wv=sa.v_proj.weight.detach(),
                Wo=sa.o_proj.weight.detach(),
                q_norm_w=sa.q_norm.weight.detach().float(),
                k_norm_w=sa.k_norm.weight.detach().float(),
            )
        else:
            la = blk.linear_attn
            d.update(
                mixer_type="linear_attention",
                H_k=int(la.num_k_heads),
                H_v=int(la.num_v_heads),
                dk=int(la.head_k_dim),
                dv=int(la.head_v_dim),
                Wqkv=la.in_proj_qkv.weight.detach(),
                Wz=la.in_proj_z.weight.detach(),
                Wa=la.in_proj_a.weight.detach(),
                Wb=la.in_proj_b.weight.detach(),
                Wout=la.out_proj.weight.detach(),
                conv_w=la.conv1d.weight.detach().squeeze(1).float(),
                dn_norm_w=la.norm.weight.detach().float(),
            )
        out.append(d)
    return out


def run_phase1_xray(
    model_path: str,
    map_dir: str,
    out_dir: str,
    local_json_copy: str = "",
) -> Dict:
    import llm_common as lc

    set_exact_determinism()
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = s1.safe_best_dtype(dev)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 1 Unified Geometric Discovery X-Ray] dev={dev} ({gpu_name}) dtype={dtype}", flush=True)

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(model_path, dtype=dtype, dev=str(dev))
    n_rungs = len(text_model.layers)
    M = int(cfg.intermediate_size)
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

    # 1) Load 24 saved Mesh shards (~0.65 GB CPU RAM total)
    keep_keys = (
        "h_facets_fp16", "pi_facets_f32", "neuron_open_rate_f32", "neuron_pos_energy_frac_f32",
        "neuron_cone_cohesion_f32", "twin_top_idx", "twin_top_val", "rival_top_idx", "rival_top_val",
        "parent_open_idx", "parent_open_val", "parent_veto_idx", "parent_veto_val",
        "global_parent_rungs", "global_parent_idx", "global_parent_val", "summary",
    )
    shards: List[Dict] = []
    for r in range(n_rungs):
        raw = torch.load(os.path.join(map_dir, f"rung_{r:02d}.pt"), map_location="cpu", weights_only=False)
        shards.append({k: raw.get(k) for k in keep_keys})
        del raw
    gc.collect()

    # Zero-copy GPU views of valid dictionary rows (no 2GB CPU copies!)
    E_gpu = text_model.embed_tokens.weight.detach()
    # Count valid non-zero rows at the end cleanly in chunks on GPU
    row_norms = torch.empty(E_gpu.shape[0], dtype=torch.float32, device="cpu")
    for st_v in range(0, E_gpu.shape[0], 16384):
        ed_v = min(E_gpu.shape[0], st_v + 16384)
        row_norms[st_v:ed_v] = E_gpu[st_v:ed_v].float().norm(dim=-1).cpu()
    nz_idx = torch.nonzero(row_norms > 1e-8, as_tuple=False).squeeze(1)
    # Contiguous prefix check (in Qwen3.5 all valid rows are a prefix `0..V_valid`!)
    if int(nz_idx.numel()) == int(nz_idx[-1].item()) + 1:
        v_end = int(nz_idx.numel())
        W_emb_valid = E_gpu[:v_end]
        W_lm_valid = lm_head.weight.detach()[:v_end]
    else:
        W_emb_valid = E_gpu.index_select(0, nz_idx.to(dev))
        W_lm_valid = lm_head.weight.detach().index_select(0, nz_idx.to(dev))
    gamma_fin = 1.0 + text_model.norm.weight.detach().float()

    ckpt_path = os.path.join(out_dir, "phase1_step_ckpt.pt")
    step_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if os.path.exists(ckpt_path) else {}

    # 2) Compute all 26 pure-weight observables across all 147,456 switches!
    if "obs_table" not in step_ckpt:
        print("  [1/5] Computing 26 pure-weight unified observables across 147,456 creases...", flush=True)
        rungs_weights = extract_rungs_weights_from_qwen35(text_model)
        obs_table, obs_meta = compute_all_pure_weight_observables(
            shards=shards,
            rungs_weights=rungs_weights,
            W_emb_valid=W_emb_valid,
            W_lm_valid=W_lm_valid,
            dev=dev,
            rms_eps=rms_eps,
            lm_col_scale=gamma_fin,
        )
        del rungs_weights
        step_ckpt["obs_table"] = obs_table
        step_ckpt["obs_meta"] = obs_meta
        torch.save(step_ckpt, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        print(f"    Done in {obs_meta['elapsed_sec']}s.", flush=True)
    else:
        obs_table = step_ckpt["obs_table"]
        obs_meta = step_ckpt["obs_meta"]
        print(f"  [1/5] Resumed cached 26 pure-weight observables ({obs_meta['elapsed_sec']}s).", flush=True)

    del shards
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    full_vocab = rbs.SubwordFallbackVocab(tok, kept_orig_ids=None)
    cand_pool = build_homogeneous_encyclopedia_pool()
    dye_suites = build_phase1_reasoning_and_paraphrase_suites()
    t_hf_fwd = lambda inp: lm_head(text_model(input_ids=inp, use_cache=False).last_hidden_state)

    if "pool_eval" not in step_ckpt:
        print("  [2/5] Filtering 400-item homogeneous world-fact pool for 100%-known Teacher Encyclopedia Thermometer...", flush=True)
        pool_eval = evaluate_encyclopedia_thermometer(t_hf_fwd, full_vocab, cand_pool, dev=dev, bs=24, eval_open_twins=True)
        step_ckpt["pool_eval"] = pool_eval
        torch.save(step_ckpt, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
    else:
        pool_eval = step_ckpt["pool_eval"]

    known_indices = [
        i for i in range(len(cand_pool))
        if pool_eval["per_item_choice10"][i] >= 0.5 and pool_eval["per_item_free_recall"][i] >= 0.5
    ]
    known_encyc = [cand_pool[i] for i in known_indices]
    known_open_acc = round(float(np.mean([pool_eval["per_item_open_twin"][i] for i in known_indices])), 4) if known_indices else 0.0
    print(
        f"    Candidate Pool (N=400): 10-way={pool_eval['choice10_acc']:.3f}, FreeRecall={pool_eval['free_recall_acc']:.3f} -> "
        f"Verified KnownEncyclopediaThermometer: N={len(known_encyc)} (Teacher 10-way=1.000, FreeRecall=1.000, OpenTwin={known_open_acc:.3f})",
        flush=True,
    )

    if "t1A" not in step_ckpt:
        print("  [3/5] Running Test 1A (Trunk Sharing vs. Sub-Branching across 5 reasoning families)...", flush=True)
        t1A = run_test_1A_trunk_vs_subbranch_sharing(text_model, full_vocab, dye_suites["families"], known_encyc, dev=dev, bs=16)
        step_ckpt["t1A"] = t1A
        torch.save(step_ckpt, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
    else:
        t1A = step_ckpt["t1A"]

    if "t1B" not in step_ckpt or "t1D" not in step_ckpt:
        print("  [4/5] Running Test 1B (Multi-Token Attention Placemarks & Paraphrase Argument Stability) + Test 1D...", flush=True)
        t1B = run_test_1B_multitoken_attention_placemarks(text_model, lm_head, tok, dye_suites["paraphrase_pairs"], known_encyc, dev=dev)
        t1D = run_test_1D_saved_mesh_routing_check(text_model, W_emb_valid, dev=dev)
        step_ckpt["t1B"] = t1B
        step_ckpt["t1D"] = t1D
        torch.save(step_ckpt, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
    else:
        t1B = step_ckpt["t1B"]
        t1D = step_ckpt["t1D"]

    print("  [5/5] Running Test 1C (Exact Multi-Token Cross-Attention Causal Attribution & Observable Separation)...", flush=True)
    t1C, _ = run_test_1C_causal_attribution_and_separation(
        text_model, lm_head, full_vocab, obs_table, dye_suites["families"], known_encyc, dev=dev, bs=4
    )

    report = dict(
        model_path=model_path,
        gpu=gpu_name,
        dtype=str(dtype),
        observables_meta=obs_meta,
        known_encyclopedia_thermometer=dict(
            candidate_pool_n=len(cand_pool),
            candidate_pool_choice10_acc=pool_eval["choice10_acc"],
            candidate_pool_free_recall_acc=pool_eval["free_recall_acc"],
            verified_known_n=len(known_encyc),
            verified_teacher_choice10_acc=1.0,
            verified_teacher_free_recall_acc=1.0,
            verified_teacher_open_twin_acc=known_open_acc,
            random_10way_baseline=0.1000,
            verified_counts_by_group={
                grp: sum(1 for it in known_encyc if it["foil_group"] == grp)
                for grp in sorted({it["foil_group"] for it in cand_pool})
            },
        ),
        test_1A_trunk_sharing_vs_subbranching=t1A,
        test_1B_multitoken_attention_placemarks=t1B,
        test_1C_population_separation_and_outliers=t1C,
        test_1D_saved_mesh_routing_audit=t1D,
        elapsed_total_sec=round(time.perf_counter() - t0, 2),
    )

    json_path = os.path.join(out_dir, "rcore_phase1_discovery_xray.json")
    with open(json_path + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(json_path + ".tmp", json_path)

    if local_json_copy:
        os.makedirs(os.path.dirname(os.path.abspath(local_json_copy)), exist_ok=True)
        with open(local_json_copy + ".tmp", "w") as f:
            json.dump(report, f, indent=2)
        os.replace(local_json_copy + ".tmp", local_json_copy)

    obs_pt_path = os.path.join(out_dir, "rcore_phase1_observables.pt")
    torch.save(
        dict(
            observable_names=list(OBSERVABLE_NAMES),
            obs_table_f32=obs_table,
            known_encyclopedia_item_ids=[it["item_id"] for it in known_encyc],
        ),
        obs_pt_path + ".tmp",
    )
    os.replace(obs_pt_path + ".tmp", obs_pt_path)

    print(f"[DONE] Phase 1 Discovery X-Ray saved -> {json_path} ({report['elapsed_total_sec']}s)", flush=True)
    for row in t1C["top_separating_observables_ranked"][:12]:
        print(f"  Obs {row['observable']:28s} | AUROC={row['auroc_all']:.4f} (sub={row['auroc_subbranch']:.4f}, cnt={row['auroc_counting']:.4f}, R23={row['auroc_rung23']:.4f}) [{row['direction']}]", flush=True)
    return report


@torch.no_grad()
def run_local_self_test() -> Dict:
    """Fast (< 10s) local CPU verification of:
      1) Exact 0.0 determinism + `< 1e-5` `D_c`, `Pi`, and `Q` symmetry invariance across ALL 26 observables!
      2) 400-item homogeneous encyclopedia pool (0 type-leaking foils) + 300 reasoning items + 40 paraphrase pairs!
    """
    set_exact_determinism()
    t0 = time.perf_counter()
    torch.manual_seed(17)

    n_rungs, d, M, V, top_e = 4, 32, 48, 128, 16
    U_can, _ = torch.linalg.qr(torch.randn(d, 6, dtype=torch.float64))

    shards = []
    rungs_w = []
    for r in range(n_rungs):
        side = 0.25 if r in (1, 2) else 1.1
        H = (torch.randn(M, 6, dtype=torch.float64) @ U_can.T + side * torch.randn(M, d, dtype=torch.float64)).float()
        pi = torch.softmax(torch.randn(M), dim=0)
        tv = torch.rand(M, top_e).sort(dim=1, descending=True).values
        ti = torch.randint(0, M, (M, top_e))
        rv = torch.rand(M, top_e).sort(dim=1, descending=True).values
        ri = torch.randint(0, M, (M, top_e))
        sh = dict(
            h_facets_fp16=H,
            pi_facets_f32=pi,
            neuron_open_rate_f32=torch.rand(M) * 0.5 + 0.02,
            neuron_pos_energy_frac_f32=torch.rand(M) * 0.6 + 0.2,
            neuron_cone_cohesion_f32=torch.rand(M) * 0.7 + 0.2,
            twin_top_idx=ti.to(torch.int16),
            twin_top_val=tv.float(),
            rival_top_idx=ri.to(torch.int16),
            rival_top_val=rv.float(),
            parent_open_idx=torch.randint(0, M, (M, top_e), dtype=torch.int16) if r > 0 else None,
            parent_open_val=(torch.rand(M, top_e) * 0.4) if r > 0 else None,
            parent_veto_idx=torch.randint(0, M, (M, top_e), dtype=torch.int16) if r > 0 else None,
            parent_veto_val=(-torch.rand(M, top_e) * 0.4) if r > 0 else None,
            global_parent_rungs=torch.randint(0, r, (M, top_e), dtype=torch.int16) if r > 0 else None,
            global_parent_idx=torch.randint(0, M, (M, top_e), dtype=torch.int16) if r > 0 else None,
            global_parent_val=(torch.randn(M, top_e) * 0.2) if r > 0 else None,
        )
        shards.append(sh)

        rw = dict(
            gamma_in=1.0 + 0.15 * torch.randn(d),
            gamma_mlp=1.0 + 0.15 * torch.randn(d),
            Wg=torch.randn(M, d) * 0.2,
            Wu=torch.randn(M, d) * 0.2,
            Wd=torch.randn(d, M) * 0.2,
        )
        if r in (1, 3):
            hd, H_q, H_kv = 8, 4, 2
            rw.update(
                mixer_type="full_attention", hd=hd, H_q=H_q, H_kv=H_kv,
                Wq=torch.randn(H_q * 2 * hd, d) * 0.2,
                Wk=torch.randn(H_kv * hd, d) * 0.2,
                Wv=torch.randn(H_kv * hd, d) * 0.2,
                Wo=torch.randn(d, H_q * hd) * 0.2,
                q_norm_w=0.1 * torch.randn(hd),
                k_norm_w=0.1 * torch.randn(hd),
            )
        else:
            H_k, H_v, dk, dv = 2, 4, 8, 8
            c_dim = 2 * H_k * dk + H_v * dv
            rw.update(
                mixer_type="linear_attention", H_k=H_k, H_v=H_v, dk=dk, dv=dv,
                Wqkv=torch.randn(c_dim, d) * 0.2,
                Wz=torch.randn(H_v * dv, d) * 0.2,
                Wa=torch.randn(H_v, d) * 0.2,
                Wb=torch.randn(H_v, d) * 0.2,
                Wout=torch.randn(d, H_v * dv) * 0.2,
                conv_w=torch.randn(c_dim, 4) * 0.3,
                dn_norm_w=1.0 + 0.1 * torch.randn(dv),
            )
        rungs_w.append(rw)

    W_emb = torch.randn(V, d)
    W_lm = torch.randn(V, d)

    # 1) Exact 0.0 determinism
    o1, _ = compute_all_pure_weight_observables(shards, rungs_w, W_emb, W_lm)
    o2, _ = compute_all_pure_weight_observables(shards, rungs_w, W_emb, W_lm)
    det_diff = float((o1 - o2).abs().max().item())

    # 2) Exact D_c rescaling (`Wu -> c * Wu, Wd -> Wd / c`) + Attention OV head rescaling (`Wv -> a * Wv, Wo -> Wo / a`)!
    rw_dc = []
    for r in range(n_rungs):
        c = torch.exp(torch.linspace(-1.4, 1.4, M))
        d_new = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in rungs_w[r].items()}
        d_new["Wu"] = d_new["Wu"] * c.unsqueeze(1)
        d_new["Wd"] = d_new["Wd"] / c.unsqueeze(0)
        if d_new["mixer_type"] == "full_attention":
            d_new["Wv"] = d_new["Wv"] * 3.7
            d_new["Wo"] = d_new["Wo"] / 3.7
            d_new["Wk"] = d_new["Wk"] * 2.3  # q_norm / k_norm scale invariance check!
        else:
            d_new["Wout"] = d_new["Wout"] * 0.41  # Frobenius OV invariance check!
        rw_dc.append(d_new)
    o_dc, _ = compute_all_pure_weight_observables(shards, rw_dc, W_emb, W_lm)
    dc_rel_diff = float(((o1 - o_dc).abs() / o1.abs().clamp_min(1.0)).max().item())

    # 3) Exact Pi neuron-permutation invariance across all 26 observables!
    perms = [torch.randperm(M) for _ in range(n_rungs)]
    inv_p = [torch.argsort(p) for p in perms]
    sh_pi, rw_pi = [], []
    for r in range(n_rungs):
        p = perms[r]
        ip = inv_p[r]
        sh = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in shards[r].items()}
        for k_row in ("h_facets_fp16", "pi_facets_f32", "neuron_open_rate_f32", "neuron_pos_energy_frac_f32",
                      "neuron_cone_cohesion_f32", "twin_top_val", "rival_top_val"):
            sh[k_row] = sh[k_row][p]
        sh["twin_top_idx"] = ip[shards[r]["twin_top_idx"][p].long()].to(torch.int16)
        sh["rival_top_idx"] = ip[shards[r]["rival_top_idx"][p].long()].to(torch.int16)
        if r > 0:
            ip_prev = inv_p[r - 1]
            sh["parent_open_idx"] = ip_prev[shards[r]["parent_open_idx"][p].long()].to(torch.int16)
            sh["parent_open_val"] = shards[r]["parent_open_val"][p]
            sh["parent_veto_idx"] = ip_prev[shards[r]["parent_veto_idx"][p].long()].to(torch.int16)
            sh["parent_veto_val"] = shards[r]["parent_veto_val"][p]
            gr = shards[r]["global_parent_rungs"][p]
            gi = shards[r]["global_parent_idx"][p].long()
            gi_n = torch.empty_like(gi)
            for rp in range(r):
                m = (gr == rp)
                if m.any():
                    gi_n[m] = inv_p[rp][gi[m]]
            sh["global_parent_rungs"] = gr
            sh["global_parent_idx"] = gi_n.to(torch.int16)
            sh["global_parent_val"] = shards[r]["global_parent_val"][p]
        sh_pi.append(sh)

        d_new = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in rungs_w[r].items()}
        d_new["Wg"] = d_new["Wg"][p]
        d_new["Wu"] = d_new["Wu"][p]
        d_new["Wd"] = d_new["Wd"][:, p]
        rw_pi.append(d_new)

    o_pi, _ = compute_all_pure_weight_observables(sh_pi, rw_pi, W_emb, W_lm)
    pi_rel_diff = max(
        float(((o1[r][perms[r]] - o_pi[r]).abs() / o1[r][perms[r]].abs().clamp_min(1.0)).max().item())
        for r in range(n_rungs)
    )

    # 4) Exact Q orthogonal highway rotation (`H -> H @ Q`, `gamma_folded_reads -> @ Q`, `writes -> Q^T @`)
    Q64, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    Q = Q64.float()
    sh_q, rw_q = [], []
    for r in range(n_rungs):
        sh = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in shards[r].items()}
        sh["h_facets_fp16"] = (sh["h_facets_fp16"].double() @ Q64).float()
        sh_q.append(sh)

        orig = rungs_w[r]
        gi = orig["gamma_in"].double()
        gm = orig["gamma_mlp"].double()
        d_new = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in orig.items()}
        d_new["gamma_in"] = torch.ones(d)
        d_new["gamma_mlp"] = torch.ones(d)
        d_new["Wg"] = ((orig["Wg"].double() * gm.unsqueeze(0)) @ Q64).float()
        d_new["Wu"] = ((orig["Wu"].double() * gm.unsqueeze(0)) @ Q64).float()
        d_new["Wd"] = (Q64.T @ orig["Wd"].double()).float()
        if orig["mixer_type"] == "full_attention":
            d_new["Wq"] = ((orig["Wq"].double() * gi.unsqueeze(0)) @ Q64).float()
            d_new["Wk"] = ((orig["Wk"].double() * gi.unsqueeze(0)) @ Q64).float()
            d_new["Wv"] = ((orig["Wv"].double() * gi.unsqueeze(0)) @ Q64).float()
            d_new["Wo"] = (Q64.T @ orig["Wo"].double()).float()
        else:
            d_new["Wqkv"] = ((orig["Wqkv"].double() * gi.unsqueeze(0)) @ Q64).float()
            d_new["Wz"] = ((orig["Wz"].double() * gi.unsqueeze(0)) @ Q64).float()
            d_new["Wa"] = ((orig["Wa"].double() * gi.unsqueeze(0)) @ Q64).float()
            d_new["Wb"] = ((orig["Wb"].double() * gi.unsqueeze(0)) @ Q64).float()
            d_new["Wout"] = (Q64.T @ orig["Wout"].double()).float()
        rw_q.append(d_new)

    o_q, _ = compute_all_pure_weight_observables(sh_q, rw_q, (W_emb.double() @ Q64).float(), (W_lm.double() @ Q64).float())
    q_rel_diff = float(((o1 - o_q).abs() / o1.abs().clamp_min(1.0)).max().item())

    # 5) Verify 400-item homogeneous encyclopedia pool & 300-item reasoning suites
    pool = build_homogeneous_encyclopedia_pool()
    dye = build_phase1_reasoning_and_paraphrase_suites()
    all_10_valid = all(len(it["choices_10"]) == 10 and len(set(x.lower() for x in it["choices_10"])) == 10 for it in pool)
    fam_counts = {k: len(v) for k, v in dye["families"].items()}

    passed = (
        det_diff == 0.0
        and dc_rel_diff < 1e-5
        and pi_rel_diff < 1e-5
        and q_rel_diff < 1e-5
        and len(pool) == 400
        and all_10_valid
        and sum(fam_counts.values()) == 300
        and len(dye["paraphrase_pairs"]) == 40
    )
    res = dict(
        mode="phase1_discovery_xray_selftest",
        pass_all=passed,
        n_observables=len(OBSERVABLE_NAMES),
        det_diff=det_diff,
        dc_rel_diff=dc_rel_diff,
        pi_rel_diff=pi_rel_diff,
        q_rel_diff=q_rel_diff,
        encyclopedia_pool_n=len(pool),
        all_10way_foils_unique_and_homogeneous=all_10_valid,
        reasoning_family_counts=fam_counts,
        paraphrase_pairs_n=len(dye["paraphrase_pairs"]),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    print(json.dumps(res, indent=2), flush=True)
    assert passed, f"Phase 1 self-test failed: {res}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["selftest", "xray"], default="selftest")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--map_dir", default="/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm/rcore_phase1_out")
    ap.add_argument("--local_json_copy", default="")
    args = ap.parse_args()
    if args.mode == "selftest":
        run_local_self_test()
    else:
        run_phase1_xray(
            model_path=args.model_path,
            map_dir=args.map_dir,
            out_dir=args.out_dir,
            local_json_copy=args.local_json_copy,
        )


if __name__ == "__main__":
    main()
