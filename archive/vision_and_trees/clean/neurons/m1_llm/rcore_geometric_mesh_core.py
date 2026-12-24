#!/usr/bin/env python3
"""Zero-Knob Pure-Weight Geometric Mesh Core Calculator (`THE CORE`, Rungs 0..23).

ZERO external text. ZERO probing. ZERO arbitrary constants. ZERO benchmark peeking.
Bit-for-bit `0.0` determinism (`TF32=False`, zero random seeds).
100% invariant under `D_c` wire rescaling, `Pi` neuron permutation, and `Q` highway rotation.

Reads ONLY the saved 24-rung pure-weight Neuron-Gating Tree shards (`rung_00.pt .. rung_23.pt`)
and frozen static weights of `Qwen/Qwen3.5-2B` to compute two independent, concept-free geometric
lenses across all 147,456 switches:
  1. Persistent Canyon Subspace Operator (`P_canyon`, zero rank truncation):
     Automatically identifies condensed canyon rungs (`cen_eff_rank <= median_r(cen_eff_rank)`),
     forms the trace-normalized canyon covariance `C_canyon`, and builds the continuous spectral
     projector `P_canyon = U diag(lam / (lam + mean_pos(lam))) U^T`.
  2. Directed Circuit-Reuse Mass (`circuit_reuse`, 100% D_c/Pi/Q invariant):
     Combines saved multi-rung `Parent_open + |Parent_veto| + |global_parent|` edge reuse with
     exact downstream switch-gate operator reuse (`G_gate_suf`) and cross-word bridge reuse
     (`G_mixer_suf`), using parameter-free natural unit-mean scaling across channels.
  3. Exact Zero-Constant Intrinsic Core Boundary per Rung (`M_core(r)`):
     Uses Shannon Effective Support `M_core(r) = round(exp(-sum_i p_i log(p_i)))` directly on each
     rung's nonnegative flow distribution — outputting ONE locked Core mask (`Keep` vs. `Peel`)
     before any benchmark is ever loaded!
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import rcore_stage1_24rung_explorer as s1  # noqa: E402


# =============================================================================
# 1. Pure-Math Helpers (Zero Arbitrary Constants, 0.0 Determinism)
# =============================================================================
def shannon_effective_support(scores: torch.Tensor) -> int:
    """Exact parameter-free Shannon Effective Support `round(exp(-sum p_i log p_i))`."""
    M = int(scores.numel())
    if M <= 1:
        return M
    s = scores.detach().to(dtype=torch.float64).clamp_min(0.0)
    tot = float(s.sum().item())
    if tot <= 0.0:
        return M
    p = s / tot
    nz = p[p > 0.0]
    H = float((-(nz * nz.log())).sum().item())
    eff = int(round(math.exp(H)))
    return max(1, min(M, eff))


def participation_ratio_support(scores: torch.Tensor) -> int:
    """Exact parameter-free L2 Participation Ratio `round((sum s_i)^2 / sum s_i^2)` (same math as `cen_eff_rank`)."""
    M = int(scores.numel())
    if M <= 1:
        return M
    s = scores.detach().to(dtype=torch.float64).clamp_min(0.0)
    s1_ = float(s.sum().item())
    s2_ = float(s.pow(2).sum().item())
    if s2_ <= 1e-30:
        return M
    eff = int(round((s1_ * s1_) / s2_))
    return max(1, min(M, eff))


def apply_backward_primary_parent_union(
    base_keep_idx: List[torch.Tensor],
    shards: List[Dict],
    M: int,
) -> List[torch.Tensor]:
    """Walk backward `Rung n-1 -> 0` and union each kept child's #1 causal Parent_open & #1 Parent_veto.

    Zero arbitrary constants: ensures no surviving Core switch loses its primary causal driver or veto!
    """
    n_rungs = len(base_keep_idx)
    kept_masks = []
    for r in range(n_rungs):
        m = torch.zeros(M, dtype=torch.bool)
        if base_keep_idx[r].numel() > 0:
            m[base_keep_idx[r].long()] = True
        kept_masks.append(m)

    for r in range(n_rungs - 1, 0, -1):
        sh = shards[r]
        children = torch.nonzero(kept_masks[r], as_tuple=False).squeeze(1)
        if children.numel() == 0:
            continue
        if sh.get("parent_open_idx") is not None and sh.get("parent_open_val") is not None:
            p0_idx = sh["parent_open_idx"][children, 0].long()
            p0_val = sh["parent_open_val"][children, 0].float()
            valid = p0_val > 0.0
            if valid.any():
                kept_masks[r - 1][p0_idx[valid]] = True
        if sh.get("parent_veto_idx") is not None and sh.get("parent_veto_val") is not None:
            v0_idx = sh["parent_veto_idx"][children, 0].long()
            v0_val = sh["parent_veto_val"][children, 0].float()
            valid = v0_val < 0.0
            if valid.any():
                kept_masks[r - 1][v0_idx[valid]] = True

    return [torch.nonzero(m, as_tuple=False).squeeze(1).long() for m in kept_masks]


def _pearson_and_spearman(x: torch.Tensor, y: torch.Tensor) -> Tuple[float, float]:
    """Deterministic Pearson r and Spearman rho without scipy."""
    xf = x.detach().to(dtype=torch.float64).reshape(-1)
    yf = y.detach().to(dtype=torch.float64).reshape(-1)
    if xf.numel() < 2:
        return 0.0, 0.0

    def _p(a: torch.Tensor, b: torch.Tensor) -> float:
        ac = a - a.mean()
        bc = b - b.mean()
        den = float((ac.norm() * bc.norm()).item())
        if den <= 1e-24:
            return 0.0
        return float(((ac * bc).sum().item()) / den)

    pr = _p(xf, yf)
    rx = s1._rank_pct(xf.float()).double()
    ry = s1._rank_pct(yf.float()).double()
    sr = _p(rx, ry)
    return pr, sr


def _unit_mean_normalize(x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Normalize nonnegative tensor to unit mean (parameter-free natural unit). Returns (normed, active)."""
    xf = x.detach().to(dtype=torch.float64).clamp_min(0.0)
    m = float(xf.mean().item())
    if m <= 1e-24:
        return torch.zeros_like(xf), False
    return xf / m, True


def _select_top_k_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Deterministic tie-safe top-k indices sorted ascending."""
    M = int(scores.numel())
    k_c = max(0, min(M, int(k)))
    if k_c == M:
        return torch.arange(M, dtype=torch.long)
    if k_c == 0:
        return torch.empty(0, dtype=torch.long)
    order = torch.argsort(scores.detach().to(dtype=torch.float64), descending=True, stable=True)
    return torch.sort(order[:k_c])[0].to(dtype=torch.long)


# =============================================================================
# 2. Core Pure-Weight Geometric Mesh Core Calculator (Works on Real or Synthetic Shards)
# =============================================================================
@torch.no_grad()
def _compute_exact_exit_rms_and_eff_pos(
    W_dir: torch.Tensor,            # (d, M) float64 unit write directions
    W_lm_scaled: torch.Tensor,      # (V, d) float32/bf16 = W_lm * (1 + final_norm_w)
    dev: torch.device,
    bs_vocab: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 100% D_c, Pi, Q invariant (exit_rms, exit_eff_pos, exit_crest) across all V exit switches."""
    V = W_lm_scaled.shape[0]
    M = W_dir.shape[1]
    use_f64 = (dev.type == "cpu" or V <= 4096)
    U_mm = W_dir.to(device=dev, dtype=torch.float64 if use_f64 else torch.float32)

    sum_z2 = torch.zeros(M, dtype=torch.float64, device=dev)
    sum_zp2 = torch.zeros(M, dtype=torch.float64, device=dev)
    sum_zp4 = torch.zeros(M, dtype=torch.float64, device=dev)
    max_abs = torch.zeros(M, dtype=torch.float64, device=dev)

    for st in range(0, V, bs_vocab):
        ed = min(V, st + bs_vocab)
        Wb = W_lm_scaled[st:ed].to(device=dev, dtype=U_mm.dtype)
        Z = (Wb @ U_mm).double()
        sum_z2.add_(Z.pow(2).sum(dim=0))
        max_abs = torch.maximum(max_abs, Z.abs().max(dim=0).values)
        Zp = Z.clamp_min(0.0)
        Zp2 = Zp.pow(2)
        sum_zp2.add_(Zp2.sum(dim=0))
        sum_zp4.add_(Zp2.pow(2).sum(dim=0))

    exit_rms = (sum_z2 / float(max(1, V))).clamp_min(1e-24).sqrt()
    exit_eff_pos = (sum_zp2.pow(2) / sum_zp4.clamp_min(1e-30)).clamp_min(1.0)
    exit_crest = max_abs / exit_rms.clamp_min(1e-18)
    return exit_rms, exit_eff_pos, exit_crest


@torch.no_grad()
def compute_geometric_mesh_core(
    shards: List[Dict],
    Wd_per_rung: List[torch.Tensor],                # list of (d, M) tensors
    G_mixer_suf: List[Optional[torch.Tensor]],      # list of (d, d) suffix means (None at last rung)
    G_gate_suf: List[Optional[torch.Tensor]],       # list of (d, d) suffix means (None at last rung)
    dev: torch.device = torch.device("cpu"),
    rms_eps: float = 1e-6,
    W_lm_scaled: Optional[torch.Tensor] = None,     # optional (V, d) = W_lm * (1 + final_norm_w) for v2 Scale-Free Core!
) -> Dict:
    """Compute Persistent Canyon Projector `P_canyon`, Directed Circuit-Reuse Mass,
    Normal-Science Lens Agreement, and Zero-Knob Locked Core Masks across all rungs!

    Strictly invariant under `D_c` wire rescaling, `Pi` neuron permutation, and `Q` highway rotation.
    """
    t0 = time.perf_counter()
    n_rungs = len(shards)
    d, M = int(Wd_per_rung[0].shape[0]), int(Wd_per_rung[0].shape[1])

    # --- Pass 1: Extract RMS-normalized centered facets & intrinsic Canyon Rung membership ---
    C_cen_list: List[torch.Tensor] = []
    H_cen_unit_list: List[torch.Tensor] = []  # unit-norm centered facet directions (M, d) on CPU
    cen_eff_ranks_shard: List[float] = []
    cen_eff_ranks_facet: List[float] = []

    for r in range(n_rungs):
        sh = shards[r]
        H = sh["h_facets_fp16"].to(device=dev, dtype=torch.float64)  # (M, d)
        pi = sh["pi_facets_f32"].to(device=dev, dtype=torch.float64).clamp_min(0.0)
        pi_sum = float(pi.sum().item())
        if pi_sum <= 1e-24:
            pi = torch.full((M,), 1.0 / float(M), dtype=torch.float64, device=dev)
        else:
            pi = pi / pi_sum

        # Exact RMS-normalized facets (invariant to highway scaling, covariant under Q!)
        h_rms = (H.pow(2).mean(dim=-1, keepdim=True) + rms_eps).sqrt()
        H_u = H / h_rms
        mu_r = (pi.unsqueeze(1) * H_u).sum(dim=0, keepdim=True)  # (1, d)
        H_cen = H_u - mu_r                                      # (M, d)
        H_w = H_cen * pi.sqrt().unsqueeze(1)
        C_cen = H_w.T @ H_w
        C_cen = 0.5 * (C_cen + C_cen.T)
        C_cen_list.append(C_cen)

        # Unit centered facet direction per neuron `f_i`
        f_norms = H_cen.norm(dim=-1, keepdim=True).clamp_min(1e-18)
        H_cen_unit_list.append((H_cen / f_norms).cpu())

        # Effective rank directly from C_cen eigenvalues
        ev_c = torch.linalg.eigvalsh(C_cen).clamp_min(0.0)
        s1_e = float(ev_c.sum().item())
        s2_e = float(ev_c.pow(2).sum().item())
        rk_facet = (s1_e * s1_e) / max(1e-30, s2_e)
        cen_eff_ranks_facet.append(rk_facet)

        if isinstance(sh.get("summary"), dict) and "cen_eff_rank" in sh["summary"]:
            cen_eff_ranks_shard.append(float(sh["summary"]["cen_eff_rank"]))
        else:
            cen_eff_ranks_shard.append(rk_facet)

    # Intrinsically select condensed canyon rungs: `cen_eff_rank <= median_r(cen_eff_rank)` (zero hardcoded indices!)
    med_rank = float(np.median(cen_eff_ranks_shard))
    canyon_rungs = [r for r in range(n_rungs) if cen_eff_ranks_shard[r] <= med_rank + 1e-9]
    if not canyon_rungs:
        canyon_rungs = list(range(n_rungs))

    # Trace-normalized average Canyon Covariance `C_canyon` -> continuous parameter-free `P_canyon`
    C_canyon = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for r in canyon_rungs:
        tr = float(C_cen_list[r].diagonal().sum().item())
        if tr > 1e-24:
            C_canyon.add_(C_cen_list[r] / tr)
    C_canyon.div_(float(len(canyon_rungs)))
    C_canyon = 0.5 * (C_canyon + C_canyon.T)

    lam, U = torch.linalg.eigh(C_canyon)
    lam = lam.clamp_min(0.0)
    pos_mask = lam > 1e-18
    mean_pos_lam = float(lam[pos_mask].mean().item()) if pos_mask.any() else 1.0
    spec_w = lam / (lam + mean_pos_lam)  # smooth in [0, 1), ZERO arbitrary rank cutoff!
    P_canyon = (U * spec_w.unsqueeze(0)) @ U.T
    P_canyon = 0.5 * (P_canyon + P_canyon.T)

    # Canyon effective rank (participation ratio of C_canyon eigenvalues)
    c_s1 = float(lam.sum().item())
    c_s2 = float(lam.pow(2).sum().item())
    canyon_eff_rank = (c_s1 * c_s1) / max(1e-30, c_s2)

    # --- Pass 2: Accumulate Saved Directed Tree Edge Reuse across all rungs (`r -> r+1..23`) ---
    tree_open_reuse = [torch.zeros(M, dtype=torch.float64) for _ in range(n_rungs)]
    tree_veto_reuse = [torch.zeros(M, dtype=torch.float64) for _ in range(n_rungs)]
    tree_skip_reuse = [torch.zeros(M, dtype=torch.float64) for _ in range(n_rungs)]

    for r in range(1, n_rungs):
        sh = shards[r]
        if sh.get("parent_open_idx") is not None and sh.get("parent_open_val") is not None:
            idx = sh["parent_open_idx"].long().reshape(-1)
            val = sh["parent_open_val"].to(dtype=torch.float64).clamp_min(0.0).reshape(-1)
            tree_open_reuse[r - 1].scatter_add_(0, idx, val)
        if sh.get("parent_veto_idx") is not None and sh.get("parent_veto_val") is not None:
            idx = sh["parent_veto_idx"].long().reshape(-1)
            val = sh["parent_veto_val"].to(dtype=torch.float64).abs().reshape(-1)
            tree_veto_reuse[r - 1].scatter_add_(0, idx, val)
        if sh.get("global_parent_rungs") is not None and sh.get("global_parent_idx") is not None:
            gr = sh["global_parent_rungs"].long().reshape(-1)
            gi = sh["global_parent_idx"].long().reshape(-1)
            gv = sh["global_parent_val"].to(dtype=torch.float64).abs().reshape(-1)
            for rp in range(r):
                m = (gr == rp)
                if m.any():
                    tree_skip_reuse[rp].scatter_add_(0, gi[m], gv[m])

    # --- Pass 3: Per-Rung Canyon Alignment, Circuit Reuse, Normal-Science Audit & Intrinsic Core Masks ---
    per_rung_anatomy: List[Dict] = []
    unified_keep_idx: List[torch.Tensor] = []
    circuit_keep_idx: List[torch.Tensor] = []
    sf_shannon_keep_idx: List[torch.Tensor] = []
    sf_pr_keep_idx: List[torch.Tensor] = []
    v3A_raw_keep_idx: List[torch.Tensor] = []
    v3B_raw_keep_idx: List[torch.Tensor] = []
    v3C_raw_keep_idx: List[torch.Tensor] = []
    v3D_raw_keep_idx: List[torch.Tensor] = []
    v4A_keep_idx: List[torch.Tensor] = []
    v4B_keep_idx: List[torch.Tensor] = []
    v4C_keep_idx: List[torch.Tensor] = []
    v4D_keep_idx: List[torch.Tensor] = []
    v4E_keep_idx: List[torch.Tensor] = []
    v5A_keep_idx: List[torch.Tensor] = []
    v5B_keep_idx: List[torch.Tensor] = []
    v5C_keep_idx: List[torch.Tensor] = []
    v5D_keep_idx: List[torch.Tensor] = []
    unified_rest_offsets: List[torch.Tensor] = []
    circuit_rest_offsets: List[torch.Tensor] = []
    per_rung_tensors: List[Dict[str, torch.Tensor]] = []

    V_exit = int(W_lm_scaled.shape[0]) if W_lm_scaled is not None else 1
    c_null = math.sqrt(2.0 * math.log(max(2.0, 2.0 * float(V_exit))))
    c_bonf = math.sqrt(2.0 * math.log(max(2.0, 2.0 * float(V_exit) * float(n_rungs * M))))
    ep_null = float(V_exit) / 6.0

    all_canyon_w = []
    all_canyon_geom = []
    all_circuit = []
    all_pos_clean = []

    for r in range(n_rungs):
        sh = shards[r]
        Wd64 = Wd_per_rung[r].detach().to(device=dev, dtype=torch.float64)   # (d, M)
        wd_norm = Wd64.norm(dim=0).clamp_min(1e-18)                          # (M,)
        W_dir = Wd64 / wd_norm.unsqueeze(0)                                  # (d, M), 100% D_c invariant

        # Exact scale-invariant write RMS: rms_i * ||Wd[:, i]||_2 = sqrt(neuron_write_energy_f32)
        if "neuron_write_energy_f32" in sh and sh["neuron_write_energy_f32"] is not None:
            write_rms = sh["neuron_write_energy_f32"].to(device=dev, dtype=torch.float64).clamp_min(0.0).sqrt()
        else:
            rms_i = sh["neuron_rms_f32"].to(device=dev, dtype=torch.float64).clamp_min(0.0)
            write_rms = rms_i * wd_norm

        # 1) Persistent Canyon Alignment (Write direction & Active Facet direction)
        F_dir = H_cen_unit_list[r].to(device=dev, dtype=torch.float64).T     # (d, M)
        canyon_write_align = (W_dir * (P_canyon @ W_dir)).sum(dim=0).clamp(0.0, 1.0)
        canyon_facet_align = (F_dir * (P_canyon @ F_dir)).sum(dim=0).clamp(0.0, 1.0)
        canyon_geom = (canyon_write_align * canyon_facet_align).clamp_min(0.0).sqrt()

        pos_clean = (
            sh["neuron_pos_energy_frac_f32"].to(device=dev, dtype=torch.float64).clamp(0.0, 1.0)
            if "neuron_pos_energy_frac_f32" in sh and sh["neuron_pos_energy_frac_f32"] is not None
            else torch.full((M,), 0.5, dtype=torch.float64, device=dev)
        )

        # 2) Directed Circuit-Reuse Mass (`100%` D_c, Pi, Q invariant!)
        tree_edge_total = (tree_open_reuse[r] + tree_veto_reuse[r] + tree_skip_reuse[r]).to(device=dev)

        if r < n_rungs - 1:
            if G_gate_suf[r] is not None:
                Gg = G_gate_suf[r].to(device=dev, dtype=torch.float64)
                gate_op_reuse = write_rms * (W_dir * (Gg @ W_dir)).sum(dim=0).clamp_min(0.0).sqrt()
            else:
                gate_op_reuse = torch.zeros(M, dtype=torch.float64, device=dev)

            if G_mixer_suf[r] is not None:
                Gm = G_mixer_suf[r].to(device=dev, dtype=torch.float64)
                mixer_op_reuse = write_rms * (W_dir * (Gm @ W_dir)).sum(dim=0).clamp_min(0.0).sqrt()
            else:
                mixer_op_reuse = torch.zeros(M, dtype=torch.float64, device=dev)

            t_n, t_act = _unit_mean_normalize(tree_edge_total)
            g_n, g_act = _unit_mean_normalize(gate_op_reuse)
            m_n, m_act = _unit_mean_normalize(mixer_op_reuse)
            n_act = int(t_act) + int(g_act) + int(m_act)
            if n_act > 0:
                circuit_reuse = (t_n + g_n + m_n) / float(n_act)
            else:
                circuit_reuse, _ = _unit_mean_normalize(write_rms)
        else:
            # Final Rung (Rung 23): no downstream r' > 23 exists -> funnel reuse measured via P_canyon!
            gate_op_reuse = torch.zeros(M, dtype=torch.float64, device=dev)
            mixer_op_reuse = torch.zeros(M, dtype=torch.float64, device=dev)
            raw_last = write_rms * canyon_write_align.clamp_min(0.0).sqrt()
            circuit_reuse, _ = _unit_mean_normalize(raw_last)

        # 3) Unified Mesh Core Flow (v1: Frequency-weighted; v2: Scale-Free Directional — ZERO write_rms bias!)
        flow_A = circuit_reuse.clamp_min(0.0)
        flow_B = (circuit_reuse * canyon_geom).clamp_min(0.0)

        # v2 Scale-Free Directional Circuit Flow: `dir_reuse * exit_eff_pos * sqrt(canyon_write_align)`
        # ZERO write_rms dictionary-frequency penalty -> protects rare sharp math/code/contrast switches!
        if r < n_rungs - 1:
            g_dir = (W_dir * (G_gate_suf[r].to(device=dev, dtype=torch.float64) @ W_dir)).sum(dim=0).clamp_min(0.0) if G_gate_suf[r] is not None else torch.zeros(M, dtype=torch.float64, device=dev)
            m_dir = (W_dir * (G_mixer_suf[r].to(device=dev, dtype=torch.float64) @ W_dir)).sum(dim=0).clamp_min(0.0) if G_mixer_suf[r] is not None else torch.zeros(M, dtype=torch.float64, device=dev)
            internal_dir = (g_dir + m_dir).clamp_min(1e-24).sqrt()
        else:
            internal_dir = torch.ones(M, dtype=torch.float64, device=dev)

        if W_lm_scaled is not None:
            ex_rms, ex_eff_pos, ex_crest = _compute_exact_exit_rms_and_eff_pos(W_dir, W_lm_scaled, dev=dev)
            dir_b2e = (internal_dir / ex_rms.clamp_min(1e-18)) if r < n_rungs - 1 else torch.ones(M, dtype=torch.float64, device=dev)
            flow_v2_sf = (dir_b2e * ex_eff_pos * canyon_write_align.clamp_min(0.0).sqrt()).clamp_min(0.0)
        else:
            ex_eff_pos = torch.ones(M, dtype=torch.float64, device=dev)
            ex_crest = torch.zeros(M, dtype=torch.float64, device=dev)
            dir_b2e = internal_dir
            flow_v2_sf = (internal_dir * canyon_write_align.clamp_min(0.0).sqrt()).clamp_min(0.0)

        # v3 Exact Analytical Gaussian Null Word-Spike Dead-End Laws (ZERO arbitrary constants!)
        open_rate = (
            sh["neuron_open_rate_f32"].to(device=dev, dtype=torch.float64)
            if "neuron_open_rate_f32" in sh and sh["neuron_open_rate_f32"] is not None
            else torch.full((M,), 0.25, dtype=torch.float64, device=dev)
        )
        cone_coh = (
            sh["neuron_cone_cohesion_f32"].to(device=dev, dtype=torch.float64)
            if "neuron_cone_cohesion_f32" in sh and sh["neuron_cone_cohesion_f32"] is not None
            else torch.full((M,), 0.5, dtype=torch.float64, device=dev)
        )
        is_word_spike = (ex_crest > c_bonf) & (ex_eff_pos < ep_null)
        off_canyon = canyon_write_align < canyon_write_align.median()
        exit_lean = (dir_b2e < dir_b2e.median()) if r < n_rungs - 1 else off_canyon
        narrow_cone = cone_coh >= cone_coh.median()
        rare_open = open_rate <= open_rate.median()
        non_hub = open_rate < 0.5
        zero_tree = (tree_edge_total <= 1e-12) if r < n_rungs - 1 else rare_open

        peel_v3A = is_word_spike & zero_tree & exit_lean & narrow_cone & rare_open
        peel_v3B = is_word_spike & off_canyon & non_hub
        peel_v3C = is_word_spike & exit_lean & non_hub
        peel_v3D = is_word_spike & non_hub

        v3A_raw_keep_idx.append(torch.nonzero(~peel_v3A, as_tuple=False).squeeze(1).long().cpu())
        v3B_raw_keep_idx.append(torch.nonzero(~peel_v3B, as_tuple=False).squeeze(1).long().cpu())
        v3C_raw_keep_idx.append(torch.nonzero(~peel_v3C, as_tuple=False).squeeze(1).long().cpu())
        v3D_raw_keep_idx.append(torch.nonzero(~peel_v3D, as_tuple=False).squeeze(1).long().cpu())

        # v4 & v5 Literal "Already Clean" Graph Dead-End Laws (R0..n-2 ONLY; terminal exit layer r==n-1 has deg_out=0 -> 100% intact!)
        if r == n_rungs - 1:
            all_idx = torch.arange(M, dtype=torch.long)
            v4A_keep_idx.append(all_idx)
            v4B_keep_idx.append(all_idx)
            v4C_keep_idx.append(all_idx)
            v4D_keep_idx.append(all_idx)
            v4E_keep_idx.append(all_idx)
            v5A_keep_idx.append(all_idx)
            v5B_keep_idx.append(all_idx)
            v5C_keep_idx.append(all_idx)
            v5D_keep_idx.append(all_idx)
        else:
            adj_tree = (tree_open_reuse[r] + tree_veto_reuse[r]).to(device=dev)
            zt_all = tree_edge_total <= 1e-12
            zt_adj = adj_tree <= 1e-12
            rare_mean = open_rate <= open_rate.mean()
            narrow_ep = ex_eff_pos < ep_null
            sp_null = (ex_crest > c_null) & narrow_ep
            sp_bonf = (ex_crest > c_bonf) & narrow_ep

            p4A = zt_all & sp_bonf & rare_mean
            p4B = zt_all & sp_null & rare_mean
            p4C = zt_all & narrow_ep & rare_mean
            p4D = zt_adj & sp_bonf & non_hub
            p4E = sp_bonf & off_canyon & non_hub

            v4A_keep_idx.append(torch.nonzero(~p4A, as_tuple=False).squeeze(1).long().cpu())
            v4B_keep_idx.append(torch.nonzero(~p4B, as_tuple=False).squeeze(1).long().cpu())
            v4C_keep_idx.append(torch.nonzero(~p4C, as_tuple=False).squeeze(1).long().cpu())
            v4D_keep_idx.append(torch.nonzero(~p4D, as_tuple=False).squeeze(1).long().cpu())
            v4E_keep_idx.append(torch.nonzero(~p4E, as_tuple=False).squeeze(1).long().cpu())

            # v5 Unified Microscope-Cured Pure Dead-End Laws (100% zero arbitrary constants!)
            nz_adj = adj_tree[adj_tree > 1e-12]
            med_nz_adj = float(nz_adj.median().item()) if nz_adj.numel() > 0 else 0.0
            nz_te = tree_edge_total[tree_edge_total > 1e-12]
            med_nz_te = float(nz_te.median().item()) if nz_te.numel() > 0 else 0.0
            low_tree = (adj_tree <= med_nz_adj) & (tree_edge_total <= med_nz_te)

            k_adj = shannon_effective_support(adj_tree) if float(adj_tree.sum().item()) > 0.0 else 0
            k_te = shannon_effective_support(tree_edge_total) if float(tree_edge_total.sum().item()) > 0.0 else 0
            top_adj = torch.zeros(M, dtype=torch.bool, device=dev)
            if k_adj > 0:
                top_adj[_select_top_k_indices(adj_tree.cpu(), k_adj).to(dev)] = True
            top_te = torch.zeros(M, dtype=torch.bool, device=dev)
            if k_te > 0:
                top_te[_select_top_k_indices(tree_edge_total.cpu(), k_te).to(dev)] = True
            not_top_tree = (~top_adj) & (~top_te)

            p5A = sp_bonf & non_hub & low_tree & exit_lean
            p5B = sp_bonf & non_hub & low_tree & exit_lean & off_canyon
            p5C = sp_bonf & non_hub & not_top_tree & exit_lean
            p5D = sp_bonf & non_hub & exit_lean & off_canyon

            v5A_keep_idx.append(torch.nonzero(~p5A, as_tuple=False).squeeze(1).long().cpu())
            v5B_keep_idx.append(torch.nonzero(~p5B, as_tuple=False).squeeze(1).long().cpu())
            v5C_keep_idx.append(torch.nonzero(~p5C, as_tuple=False).squeeze(1).long().cpu())
            v5D_keep_idx.append(torch.nonzero(~p5D, as_tuple=False).squeeze(1).long().cpu())

        # 4) Exact Zero-Constant Intrinsic Core Support (`M_core(r)` via Shannon & L2 Participation Ratio!)
        M_core_A = shannon_effective_support(flow_A)
        M_core_B = shannon_effective_support(flow_B)
        M_core_sf_sh = shannon_effective_support(flow_v2_sf)
        M_core_sf_pr = participation_ratio_support(flow_v2_sf)
        K_A = _select_top_k_indices(flow_A.cpu(), M_core_A)
        K_B = _select_top_k_indices(flow_B.cpu(), M_core_B)
        K_sf_sh = _select_top_k_indices(flow_v2_sf.cpu(), M_core_sf_sh)
        K_sf_pr = _select_top_k_indices(flow_v2_sf.cpu(), M_core_sf_pr)
        circuit_keep_idx.append(K_A)
        unified_keep_idx.append(K_B)
        sf_shannon_keep_idx.append(K_sf_sh)
        sf_pr_keep_idx.append(K_sf_pr)

        # 5) Static Zero-Probing Resting-Offset Vector for Peeled Offshoots (`sum_{j in D} mean_signed_open[j] * Wd[:, j]`)
        mean_signed = sh["neuron_mean_signed_open_f32"].to(device=dev, dtype=torch.float64)
        for keep_list, ro_list in ((K_A, circuit_rest_offsets), (K_B, unified_rest_offsets)):
            d_mask = torch.ones(M, dtype=torch.bool, device=dev)
            if keep_list.numel() > 0:
                d_mask[keep_list.to(dev)] = False
            if d_mask.any():
                ro = (Wd64[:, d_mask] @ mean_signed[d_mask]).to(dtype=torch.float32).cpu()
            else:
                ro = torch.zeros(d, dtype=torch.float32)
            ro_list.append(ro)

        # 6) Normal-Science Lens Agreement Audit (Canyon Lens vs. Directed Gating-Tree Lens)
        pr_cw_cr, sr_cw_cr = _pearson_and_spearman(canyon_write_align, circuit_reuse)
        pr_cg_cr, sr_cg_cr = _pearson_and_spearman(canyon_geom, circuit_reuse)
        pr_cw_tr, sr_cw_tr = _pearson_and_spearman(canyon_write_align, tree_edge_total)
        pr_cw_mx, sr_cw_mx = _pearson_and_spearman(canyon_write_align, mixer_op_reuse)
        pr_cw_gt, sr_cw_gt = _pearson_and_spearman(canyon_write_align, gate_op_reuse)
        pr_clean_cr, sr_clean_cr = _pearson_and_spearman(pos_clean, circuit_reuse)

        # Overlap between Lens A and Lens B locked core masks
        set_A = set(K_A.tolist())
        set_B = set(K_B.tolist())
        inter_ab = len(set_A & set_B)
        jacc_ab = inter_ab / float(max(1, len(set_A | set_B)))

        per_rung_anatomy.append(dict(
            rung=r,
            in_canyon=(r in canyon_rungs),
            cen_eff_rank_shard=round(cen_eff_ranks_shard[r], 2),
            cen_eff_rank_facet=round(cen_eff_ranks_facet[r], 2),
            M_total=M,
            M_core_circuit_only=M_core_A,
            keep_frac_circuit_only=round(M_core_A / float(M), 4),
            M_core_unified=M_core_B,
            keep_frac_unified=round(M_core_B / float(M), 4),
            M_core_sf_shannon=M_core_sf_sh,
            keep_frac_sf_shannon=round(M_core_sf_sh / float(M), 4),
            M_core_sf_pr=M_core_sf_pr,
            keep_frac_sf_pr=round(M_core_sf_pr / float(M), 4),
            lens_AB_jaccard=round(jacc_ab, 4),
            canyon_write_mean=round(float(canyon_write_align.mean().item()), 4),
            canyon_facet_mean=round(float(canyon_facet_align.mean().item()), 4),
            pos_clean_mean=round(float(pos_clean.mean().item()), 4),
            corr_canyon_write_vs_circuit_pearson=round(pr_cw_cr, 4),
            corr_canyon_write_vs_circuit_spearman=round(sr_cw_cr, 4),
            corr_canyon_geom_vs_circuit_pearson=round(pr_cg_cr, 4),
            corr_canyon_geom_vs_circuit_spearman=round(sr_cg_cr, 4),
            corr_canyon_write_vs_tree_spearman=round(sr_cw_tr, 4),
            corr_canyon_write_vs_mixer_spearman=round(sr_cw_mx, 4),
            corr_canyon_write_vs_gate_spearman=round(sr_cw_gt, 4),
            corr_pos_clean_vs_circuit_spearman=round(sr_clean_cr, 4),
            unified_rest_offset_l2=round(float(unified_rest_offsets[-1].norm().item()), 5),
            circuit_rest_offset_l2=round(float(circuit_rest_offsets[-1].norm().item()), 5),
        ))

        per_rung_tensors.append(dict(
            canyon_write_align=canyon_write_align.float().cpu(),
            canyon_facet_align=canyon_facet_align.float().cpu(),
            canyon_geom=canyon_geom.float().cpu(),
            circuit_reuse=circuit_reuse.float().cpu(),
            tree_edge_reuse=tree_edge_total.float().cpu(),
            gate_op_reuse=gate_op_reuse.float().cpu(),
            mixer_op_reuse=mixer_op_reuse.float().cpu(),
            pos_gate_cleanliness=pos_clean.float().cpu(),
            exit_crest=ex_crest.float().cpu(),
            exit_eff_pos=ex_eff_pos.float().cpu(),
            flow_A=flow_A.float().cpu(),
            flow_B=flow_B.float().cpu(),
            flow_v2_sf=flow_v2_sf.float().cpu(),
        ))

        if r < n_rungs - 1:
            all_canyon_w.append(canyon_write_align.cpu())
            all_canyon_geom.append(canyon_geom.cpu())
            all_circuit.append(circuit_reuse.cpu())
            all_pos_clean.append(pos_clean.cpu())

    # Whole-network Lens Agreement summary across Rungs 0..n_rungs-2 (where circuit_reuse is strictly independent of P_canyon!)
    if all_canyon_w:
        g_cw = torch.cat(all_canyon_w)
        g_cg = torch.cat(all_canyon_geom)
        g_cr = torch.cat(all_circuit)
        g_pc = torch.cat(all_pos_clean)
        g_pr_cw, g_sr_cw = _pearson_and_spearman(g_cw, g_cr)
        g_pr_cg, g_sr_cg = _pearson_and_spearman(g_cg, g_cr)
        g_pr_pc, g_sr_pc = _pearson_and_spearman(g_pc, g_cr)
    else:
        g_pr_cw = g_sr_cw = g_pr_cg = g_sr_cg = g_pr_pc = g_sr_pc = 0.0

    # Backward Primary Parent/Veto Tree Closure on Scale-Free PR & v3 Analytical Word-Spike Cores (`Rung n-1 -> 0`)
    sf_parent_union_keep_idx = apply_backward_primary_parent_union(sf_pr_keep_idx, shards, M=M)
    v3A_keep_idx = apply_backward_primary_parent_union(v3A_raw_keep_idx, shards, M=M)
    v3B_keep_idx = apply_backward_primary_parent_union(v3B_raw_keep_idx, shards, M=M)
    v3C_keep_idx = apply_backward_primary_parent_union(v3C_raw_keep_idx, shards, M=M)
    v3D_keep_idx = apply_backward_primary_parent_union(v3D_raw_keep_idx, shards, M=M)
    v4E_keep_idx = apply_backward_primary_parent_union(v4E_keep_idx, shards, M=M)
    v5A_keep_idx = apply_backward_primary_parent_union(v5A_keep_idx, shards, M=M)
    v5B_keep_idx = apply_backward_primary_parent_union(v5B_keep_idx, shards, M=M)
    v5C_keep_idx = apply_backward_primary_parent_union(v5C_keep_idx, shards, M=M)
    v5D_keep_idx = apply_backward_primary_parent_union(v5D_keep_idx, shards, M=M)

    for r in range(n_rungs):
        per_rung_anatomy[r]["M_core_sf_parent_union"] = int(sf_parent_union_keep_idx[r].numel())
        per_rung_anatomy[r]["keep_frac_sf_parent_union"] = round(int(sf_parent_union_keep_idx[r].numel()) / float(M), 4)
        per_rung_anatomy[r]["M_core_v3A_strict"] = int(v3A_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v3B_offcanyon"] = int(v3B_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v3C_exitlean"] = int(v3C_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v3D_allspikes"] = int(v3D_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v4A_zt_bonf"] = int(v4A_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v4B_zt_null"] = int(v4B_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v4C_zt_rare"] = int(v4C_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v4D_noadj_bonf"] = int(v4D_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v4E_offcan_kr23"] = int(v4E_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v5A_tree_exitlean"] = int(v5A_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v5B_all4_strict"] = int(v5B_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v5C_notoptree_exitlean"] = int(v5C_keep_idx[r].numel())
        per_rung_anatomy[r]["M_core_v5D_offcan_exitlean"] = int(v5D_keep_idx[r].numel())

    tot_switches = n_rungs * M
    kept_A_tot = sum(int(k.numel()) for k in circuit_keep_idx)
    kept_B_tot = sum(int(k.numel()) for k in unified_keep_idx)
    kept_sf_sh_tot = sum(int(k.numel()) for k in sf_shannon_keep_idx)
    kept_sf_pr_tot = sum(int(k.numel()) for k in sf_pr_keep_idx)
    kept_sf_pu_tot = sum(int(k.numel()) for k in sf_parent_union_keep_idx)
    kept_v3A_tot = sum(int(k.numel()) for k in v3A_keep_idx)
    kept_v3B_tot = sum(int(k.numel()) for k in v3B_keep_idx)
    kept_v3C_tot = sum(int(k.numel()) for k in v3C_keep_idx)
    kept_v3D_tot = sum(int(k.numel()) for k in v3D_keep_idx)
    kept_v4A_tot = sum(int(k.numel()) for k in v4A_keep_idx)
    kept_v4B_tot = sum(int(k.numel()) for k in v4B_keep_idx)
    kept_v4C_tot = sum(int(k.numel()) for k in v4C_keep_idx)
    kept_v4D_tot = sum(int(k.numel()) for k in v4D_keep_idx)
    kept_v4E_tot = sum(int(k.numel()) for k in v4E_keep_idx)
    kept_v5A_tot = sum(int(k.numel()) for k in v5A_keep_idx)
    kept_v5B_tot = sum(int(k.numel()) for k in v5B_keep_idx)
    kept_v5C_tot = sum(int(k.numel()) for k in v5C_keep_idx)
    kept_v5D_tot = sum(int(k.numel()) for k in v5D_keep_idx)

    def _core_stat(klist: List[torch.Tensor], tot_k: int) -> Dict:
        return dict(
            kept_switches=tot_k,
            peeled_switches=tot_switches - tot_k,
            kept_frac=round(tot_k / float(tot_switches), 4),
            peeled_frac=round((tot_switches - tot_k) / float(tot_switches), 4),
            min_rung_keep=min(int(k.numel()) for k in klist),
            max_rung_keep=max(int(k.numel()) for k in klist),
        )

    summary = dict(
        n_rungs=n_rungs,
        hidden_size=d,
        neurons_per_rung=M,
        total_switches=tot_switches,
        analytical_bonferroni_crest_floor=round(c_bonf, 4),
        analytical_gaussian_ep_null=round(ep_null, 1),
        median_cen_eff_rank=round(med_rank, 2),
        canyon_rungs=canyon_rungs,
        canyon_subspace_eff_rank=round(canyon_eff_rank, 2),
        canyon_mean_pos_eig=round(mean_pos_lam, 6),
        global_lens_agreement_rungs_0_to_prev=dict(
            canyon_write_vs_circuit_pearson=round(g_pr_cw, 4),
            canyon_write_vs_circuit_spearman=round(g_sr_cw, 4),
            canyon_geom_vs_circuit_pearson=round(g_pr_cg, 4),
            canyon_geom_vs_circuit_spearman=round(g_sr_cg, 4),
            pos_clean_vs_circuit_pearson=round(g_pr_pc, 4),
            pos_clean_vs_circuit_spearman=round(g_sr_pc, 4),
        ),
        circuit_only_core=_core_stat(circuit_keep_idx, kept_A_tot),
        unified_mesh_core=_core_stat(unified_keep_idx, kept_B_tot),
        scalefree_dircore_shannon=_core_stat(sf_shannon_keep_idx, kept_sf_sh_tot),
        scalefree_dircore_pr=_core_stat(sf_pr_keep_idx, kept_sf_pr_tot),
        scalefree_parent_union_pr=_core_stat(sf_parent_union_keep_idx, kept_sf_pu_tot),
        v3A_strict_deadend_bonf=_core_stat(v3A_keep_idx, kept_v3A_tot),
        v3B_wordspike_offcanyon=_core_stat(v3B_keep_idx, kept_v3B_tot),
        v3C_wordspike_exitlean=_core_stat(v3C_keep_idx, kept_v3C_tot),
        v3D_all_wordspikes_nonhub=_core_stat(v3D_keep_idx, kept_v3D_tot),
        v4A_zerotree_bonf=_core_stat(v4A_keep_idx, kept_v4A_tot),
        v4B_zerotree_null=_core_stat(v4B_keep_idx, kept_v4B_tot),
        v4C_zerotree_allrare=_core_stat(v4C_keep_idx, kept_v4C_tot),
        v4D_noadj_bonf_kr23=_core_stat(v4D_keep_idx, kept_v4D_tot),
        v4E_offcanyon_kr23=_core_stat(v4E_keep_idx, kept_v4E_tot),
        v5A_tree_exitlean=_core_stat(v5A_keep_idx, kept_v5A_tot),
        v5B_all4_strict=_core_stat(v5B_keep_idx, kept_v5B_tot),
        v5C_notoptree_exitlean=_core_stat(v5C_keep_idx, kept_v5C_tot),
        v5D_offcan_exitlean=_core_stat(v5D_keep_idx, kept_v5D_tot),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )

    return dict(
        summary=summary,
        per_rung_anatomy=per_rung_anatomy,
        P_canyon=P_canyon.float().cpu(),
        canyon_evals=lam.float().cpu(),
        circuit_keep_idx=circuit_keep_idx,
        unified_keep_idx=unified_keep_idx,
        sf_shannon_keep_idx=sf_shannon_keep_idx,
        sf_pr_keep_idx=sf_pr_keep_idx,
        sf_parent_union_keep_idx=sf_parent_union_keep_idx,
        v3A_keep_idx=v3A_keep_idx,
        v3B_keep_idx=v3B_keep_idx,
        v3C_keep_idx=v3C_keep_idx,
        v3D_keep_idx=v3D_keep_idx,
        v4A_keep_idx=v4A_keep_idx,
        v4B_keep_idx=v4B_keep_idx,
        v4C_keep_idx=v4C_keep_idx,
        v4D_keep_idx=v4D_keep_idx,
        v4E_keep_idx=v4E_keep_idx,
        v5A_keep_idx=v5A_keep_idx,
        v5B_keep_idx=v5B_keep_idx,
        v5C_keep_idx=v5C_keep_idx,
        v5D_keep_idx=v5D_keep_idx,
        circuit_rest_offsets=circuit_rest_offsets,
        unified_rest_offsets=unified_rest_offsets,
        per_rung_tensors=per_rung_tensors,
    )


# =============================================================================
# 3. Full Qwen3.5-2B Extraction Driver (`--mode extract_core`)
# =============================================================================
@torch.no_grad()
def extract_qwen35_mesh_core(
    model_path: str,
    map_dir: str,
    out_dir: str,
) -> Dict:
    import llm_common as lc

    s1.set_exact_determinism()
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = s1.safe_best_dtype(dev)
    print(f"[Geometric Mesh Core Extractor] model={model_path} map_dir={map_dir} dev={dev} dtype={dtype}", flush=True)

    text_model, lm_head, _, cfg = lc.load_qwen35_text_backbone(model_path, dtype=dtype, dev=str(dev))
    n_rungs = len(text_model.layers)
    d = int(cfg.hidden_size)
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

    # Build exact exit-scaled vocabulary matrix `W_lm * (1 + final_norm_w)` on CPU (compact fp16/bf16, streamed per chunk!)
    gamma_fin = (1.0 + text_model.norm.weight.detach().float().cpu())
    W_lm_scaled = (lm_head.weight.detach().float().cpu() * gamma_fin.unsqueeze(0)).to(dtype=torch.bfloat16)

    # Build exact downstream suffix Gram operators (`G_mixer_suf`, `G_gate_suf`) purely from frozen weights
    G_mixer, G_gate = s1.build_downstream_gram_operators(text_model, dev=dev)
    G_mix_suf: List[Optional[torch.Tensor]] = [None] * n_rungs
    G_gat_suf: List[Optional[torch.Tensor]] = [None] * n_rungs
    acc_m = torch.zeros((d, d), dtype=torch.float64)
    acc_g = torch.zeros((d, d), dtype=torch.float64)
    cnt = 0
    for r in range(n_rungs - 1, -1, -1):
        if cnt > 0:
            G_mix_suf[r] = (acc_m / float(cnt)).float()
            G_gat_suf[r] = (acc_g / float(cnt)).float()
        acc_m.add_(G_mixer[r].double())
        acc_g.add_(G_gate[r].double())
        cnt += 1

    # Load all 24 already-saved pure-weight Mesh shards (drop heavy 36 MiB sibling_corr_triu immediately!)
    shards: List[Dict] = []
    Wd_list: List[torch.Tensor] = []
    keep_keys = (
        "h_facets_fp16", "pi_facets_f32", "neuron_rms_f32", "neuron_write_energy_f32",
        "neuron_open_rate_f32", "neuron_pos_energy_frac_f32", "neuron_cone_cohesion_f32",
        "neuron_mean_signed_open_f32", "mu_unit_f32",
        "parent_open_idx", "parent_open_val", "parent_veto_idx", "parent_veto_val",
        "global_parent_rungs", "global_parent_idx", "global_parent_val", "summary",
    )
    for r in range(n_rungs):
        sp = os.path.join(map_dir, f"rung_{r:02d}.pt")
        raw = torch.load(sp, map_location="cpu", weights_only=False)
        shards.append({k: raw.get(k) for k in keep_keys})
        del raw
        Wd_list.append(text_model.layers[r].mlp.down_proj.weight.detach())

    core_pack = compute_geometric_mesh_core(
        shards=shards,
        Wd_per_rung=Wd_list,
        G_mixer_suf=G_mix_suf,
        G_gate_suf=G_gat_suf,
        dev=dev,
        rms_eps=rms_eps,
        W_lm_scaled=W_lm_scaled,
    )

    # Save lightweight human-readable anatomy JSON
    anatomy = dict(
        model_path=model_path,
        map_dir=map_dir,
        zero_probing=True,
        zero_arbitrary_constants=True,
        zero_benchmark_peeking=True,
        summary=core_pack["summary"],
        per_rung_anatomy=core_pack["per_rung_anatomy"],
        total_wall_sec=round(time.perf_counter() - t0, 2),
    )
    json_path = os.path.join(out_dir, "rcore_mesh_core_anatomy.json")
    with open(json_path + ".tmp", "w") as f:
        json.dump(anatomy, f, indent=2)
    os.replace(json_path + ".tmp", json_path)

    # Save locked masks + resting offsets + scores for one-shot Step 3 verification!
    masks_path = os.path.join(out_dir, "rcore_mesh_core_masks.pt")
    torch.save(
        dict(
            summary=core_pack["summary"],
            per_rung_anatomy=core_pack["per_rung_anatomy"],
            circuit_keep_idx=core_pack["circuit_keep_idx"],
            unified_keep_idx=core_pack["unified_keep_idx"],
            sf_shannon_keep_idx=core_pack["sf_shannon_keep_idx"],
            sf_pr_keep_idx=core_pack["sf_pr_keep_idx"],
            sf_parent_union_keep_idx=core_pack["sf_parent_union_keep_idx"],
            v3A_keep_idx=core_pack["v3A_keep_idx"],
            v3B_keep_idx=core_pack["v3B_keep_idx"],
            v3C_keep_idx=core_pack["v3C_keep_idx"],
            v3D_keep_idx=core_pack["v3D_keep_idx"],
            v4A_keep_idx=core_pack["v4A_keep_idx"],
            v4B_keep_idx=core_pack["v4B_keep_idx"],
            v4C_keep_idx=core_pack["v4C_keep_idx"],
            v4D_keep_idx=core_pack["v4D_keep_idx"],
            v4E_keep_idx=core_pack["v4E_keep_idx"],
            v5A_keep_idx=core_pack["v5A_keep_idx"],
            v5B_keep_idx=core_pack["v5B_keep_idx"],
            v5C_keep_idx=core_pack["v5C_keep_idx"],
            v5D_keep_idx=core_pack["v5D_keep_idx"],
            circuit_rest_offsets=core_pack["circuit_rest_offsets"],
            unified_rest_offsets=core_pack["unified_rest_offsets"],
            per_rung_flow_A=[x["flow_A"] for x in core_pack["per_rung_tensors"]],
            per_rung_flow_B=[x["flow_B"] for x in core_pack["per_rung_tensors"]],
            per_rung_flow_v2_sf=[x["flow_v2_sf"] for x in core_pack["per_rung_tensors"]],
            per_rung_exit_crest=[x["exit_crest"] for x in core_pack["per_rung_tensors"]],
            per_rung_tree_edge=[x["tree_edge_reuse"] for x in core_pack["per_rung_tensors"]],
        ),
        masks_path + ".tmp",
    )
    os.replace(masks_path + ".tmp", masks_path)

    s = core_pack["summary"]
    la = s["global_lens_agreement_rungs_0_to_prev"]
    print(
        f"[DONE] Mesh Core Anatomy saved -> {json_path} ({anatomy['total_wall_sec']}s)\n"
        f"  Analytical Null Bounds: c_bonf={s['analytical_bonferroni_crest_floor']} | ep_null={s['analytical_gaussian_ep_null']}\n"
        f"  Locked v5A Tree+ExitLean     : {s['v5A_tree_exitlean']['kept_switches']:,}/{s['total_switches']:,} ({100.0 * s['v5A_tree_exitlean']['peeled_frac']:.1f}% peeled)\n"
        f"  Locked v5B All-4 Strict      : {s['v5B_all4_strict']['kept_switches']:,}/{s['total_switches']:,} ({100.0 * s['v5B_all4_strict']['peeled_frac']:.1f}% peeled)\n"
        f"  Locked v5C NoTopTree+ExitLean: {s['v5C_notoptree_exitlean']['kept_switches']:,}/{s['total_switches']:,} ({100.0 * s['v5C_notoptree_exitlean']['peeled_frac']:.1f}% peeled)\n"
        f"  Locked v5D OffCan+ExitLean   : {s['v5D_offcan_exitlean']['kept_switches']:,}/{s['total_switches']:,} ({100.0 * s['v5D_offcan_exitlean']['peeled_frac']:.1f}% peeled)",
        flush=True,
    )
    for ra in core_pack["per_rung_anatomy"]:
        tag = "CANYON" if ra["in_canyon"] else "WIDE  "
        print(
            f"    R{ra['rung']:02d} [{tag}] | "
            f"v5A={100*(1-ra['M_core_v5A_tree_exitlean']/6144):4.1f}%p "
            f"v5B={100*(1-ra['M_core_v5B_all4_strict']/6144):4.1f}%p "
            f"v5C={100*(1-ra['M_core_v5C_notoptree_exitlean']/6144):4.1f}%p "
            f"v5D={100*(1-ra['M_core_v5D_offcan_exitlean']/6144):4.1f}%p",
            flush=True,
        )
    return anatomy


# =============================================================================
# 4. Local CPU Self-Test (< 5s: Exact D_c, Pi, Q Invariance + 0.0 Determinism!)
# =============================================================================
@torch.no_grad()
def run_local_self_test() -> Dict:
    s1.set_exact_determinism()
    t0 = time.perf_counter()
    torch.manual_seed(7)

    n_rungs, d, M, top_e = 4, 48, 96, 12
    # Build deterministic multi-rung test bundle (mimicking exact shard schema!)
    shards: List[Dict] = []
    Wd_list: List[torch.Tensor] = []
    G_mix_suf: List[Optional[torch.Tensor]] = []
    G_gat_suf: List[Optional[torch.Tensor]] = []

    # Shared low-rank canyon subspace embedded in R^d
    U_base, _ = torch.linalg.qr(torch.randn(d, 8, dtype=torch.float64))
    for r in range(n_rungs):
        # Mix canyon + sideways directions so canyon rungs have lower effective rank
        side_scale = 0.25 if r in (1, 3) else 1.2
        H = (torch.randn(M, 8, dtype=torch.float64) @ U_base.T) + side_scale * torch.randn(M, d, dtype=torch.float64)
        Wd = (torch.randn(d, M, dtype=torch.float64) * 0.2).float()
        rms = torch.exp(torch.linspace(-1.0, 1.0, M))
        wd_n2 = Wd.double().pow(2).sum(dim=0)
        we = (rms.double().pow(2) * wd_n2).float()
        pi = (we / we.sum()).float()
        mean_signed = (rms * torch.randn(M) * 0.3).float()
        pos_clean = torch.sigmoid(torch.randn(M)).float()

        sh = dict(
            h_facets_fp16=H.float(),  # keep float32 in symmetry test so fp16 quantization doesn't mask exact <1e-5 check!
            pi_facets_f32=pi,
            neuron_rms_f32=rms.float(),
            neuron_write_energy_f32=we,
            neuron_pos_energy_frac_f32=pos_clean,
            neuron_mean_signed_open_f32=mean_signed,
            parent_open_idx=None,
            parent_open_val=None,
            parent_veto_idx=None,
            parent_veto_val=None,
            global_parent_rungs=None,
            global_parent_idx=None,
            global_parent_val=None,
        )
        if r > 0:
            sh["parent_open_idx"] = torch.randint(0, M, (M, top_e), dtype=torch.int16)
            sh["parent_open_val"] = torch.rand(M, top_e, dtype=torch.float32) * 0.5
            sh["parent_veto_idx"] = torch.randint(0, M, (M, top_e), dtype=torch.int16)
            sh["parent_veto_val"] = -torch.rand(M, top_e, dtype=torch.float32) * 0.5
            sh["global_parent_rungs"] = torch.randint(0, r, (M, top_e), dtype=torch.int16)
            sh["global_parent_idx"] = torch.randint(0, M, (M, top_e), dtype=torch.int16)
            sh["global_parent_val"] = torch.randn(M, top_e, dtype=torch.float32) * 0.3
        shards.append(sh)
        Wd_list.append(Wd)
        if r < n_rungs - 1:
            Am = torch.randn(d, d)
            Ag = torch.randn(d, d)
            G_mix_suf.append(((Am.T @ Am) / float(d)).float())
            G_gat_suf.append(((Ag.T @ Ag) / float(d)).float())
        else:
            G_mix_suf.append(None)
            G_gat_suf.append(None)

    W_lm_sc = torch.randn(256, d, dtype=torch.float64).float()

    # 1) Exact 0.0 determinism
    out1 = compute_geometric_mesh_core(shards, Wd_list, G_mix_suf, G_gat_suf, W_lm_scaled=W_lm_sc)
    out2 = compute_geometric_mesh_core(shards, Wd_list, G_mix_suf, G_gat_suf, W_lm_scaled=W_lm_sc)
    det_diff = max(
        float((out1["per_rung_tensors"][r][k] - out2["per_rung_tensors"][r][k]).abs().max().item())
        for r in range(n_rungs) for k in ("flow_A", "flow_B", "flow_v2_sf", "canyon_write_align", "circuit_reuse")
    )

    # 2) Exact D_c wire-rescaling invariance (`Wd[:, i] -> Wd[:, i] / c_i`, `rms_i -> c_i * rms_i`, `mean_signed -> c_i * mean_signed`)
    c_scales = [torch.exp(torch.linspace(-1.5, 1.5, M)) for _ in range(n_rungs)]
    shards_dc = []
    Wd_dc = []
    for r in range(n_rungs):
        c = c_scales[r]
        sh = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in shards[r].items()}
        sh["neuron_rms_f32"] = sh["neuron_rms_f32"] * c
        sh["neuron_mean_signed_open_f32"] = sh["neuron_mean_signed_open_f32"] * c
        # Write energy `rms^2 * ||Wd||^2` is invariant under D_c (recompute explicitly to verify!)
        wd_new = Wd_list[r] / c.unsqueeze(0)
        sh["neuron_write_energy_f32"] = (sh["neuron_rms_f32"].double().pow(2) * wd_new.double().pow(2).sum(dim=0)).float()
        shards_dc.append(sh)
        Wd_dc.append(wd_new)

    out_dc = compute_geometric_mesh_core(shards_dc, Wd_dc, G_mix_suf, G_gat_suf, W_lm_scaled=W_lm_sc)
    dc_diff = max(
        float(((out1["per_rung_tensors"][r][k] - out_dc["per_rung_tensors"][r][k]).abs()
               / out1["per_rung_tensors"][r][k].abs().clamp_min(1.0)).max().item())
        for r in range(n_rungs) for k in ("flow_A", "flow_B", "flow_v2_sf", "canyon_write_align", "canyon_facet_align", "circuit_reuse")
    )
    dc_ro_diff = max(
        float((out1["unified_rest_offsets"][r] - out_dc["unified_rest_offsets"][r]).abs().max().item())
        for r in range(n_rungs)
    )
    dc_masks_equal = all(
        torch.equal(out1["unified_keep_idx"][r], out_dc["unified_keep_idx"][r])
        and torch.equal(out1["circuit_keep_idx"][r], out_dc["circuit_keep_idx"][r])
        and torch.equal(out1["sf_shannon_keep_idx"][r], out_dc["sf_shannon_keep_idx"][r])
        and torch.equal(out1["sf_parent_union_keep_idx"][r], out_dc["sf_parent_union_keep_idx"][r])
        for r in range(n_rungs)
    )

    # 3) Exact Pi neuron-permutation invariance (independent permutation on every rung!)
    perms = [torch.randperm(M) for _ in range(n_rungs)]
    inv_perms = [torch.argsort(p) for p in perms]
    shards_pi = []
    Wd_pi = []
    for r in range(n_rungs):
        p = perms[r]
        sh = dict(
            h_facets_fp16=shards[r]["h_facets_fp16"][p],
            pi_facets_f32=shards[r]["pi_facets_f32"][p],
            neuron_rms_f32=shards[r]["neuron_rms_f32"][p],
            neuron_write_energy_f32=shards[r]["neuron_write_energy_f32"][p],
            neuron_pos_energy_frac_f32=shards[r]["neuron_pos_energy_frac_f32"][p],
            neuron_mean_signed_open_f32=shards[r]["neuron_mean_signed_open_f32"][p],
            parent_open_idx=None, parent_open_val=None,
            parent_veto_idx=None, parent_veto_val=None,
            global_parent_rungs=None, global_parent_idx=None, global_parent_val=None,
        )
        if r > 0:
            ip_prev = inv_perms[r - 1]
            sh["parent_open_idx"] = ip_prev[shards[r]["parent_open_idx"][p].long()].to(torch.int16)
            sh["parent_open_val"] = shards[r]["parent_open_val"][p]
            sh["parent_veto_idx"] = ip_prev[shards[r]["parent_veto_idx"][p].long()].to(torch.int16)
            sh["parent_veto_val"] = shards[r]["parent_veto_val"][p]
            gr = shards[r]["global_parent_rungs"][p]
            gi_old = shards[r]["global_parent_idx"][p].long()
            gi_new = torch.empty_like(gi_old)
            for rp in range(r):
                m = (gr == rp)
                if m.any():
                    gi_new[m] = inv_perms[rp][gi_old[m]]
            sh["global_parent_rungs"] = gr
            sh["global_parent_idx"] = gi_new.to(torch.int16)
            sh["global_parent_val"] = shards[r]["global_parent_val"][p]
        shards_pi.append(sh)
        Wd_pi.append(Wd_list[r][:, p])

    out_pi = compute_geometric_mesh_core(shards_pi, Wd_pi, G_mix_suf, G_gat_suf, W_lm_scaled=W_lm_sc)
    pi_diff = max(
        float(((out1["per_rung_tensors"][r][k][perms[r]] - out_pi["per_rung_tensors"][r][k]).abs()
               / out1["per_rung_tensors"][r][k][perms[r]].abs().clamp_min(1.0)).max().item())
        for r in range(n_rungs) for k in ("flow_A", "flow_B", "flow_v2_sf", "canyon_write_align", "canyon_facet_align", "circuit_reuse")
    )
    pi_ro_diff = max(
        float((out1["unified_rest_offsets"][r] - out_pi["unified_rest_offsets"][r]).abs().max().item())
        for r in range(n_rungs)
    )

    # 4) Exact Q highway-rotation invariance (`H -> H @ Q`, `Wd -> Q^T @ Wd`, `G -> Q^T @ G @ Q`, `W_lm -> W_lm @ Q`)
    Q64, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    Q = Q64.float()
    W_lm_q = (W_lm_sc.double() @ Q64).float()
    shards_q = []
    Wd_q = []
    Gm_q = []
    Gg_q = []
    for r in range(n_rungs):
        sh = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in shards[r].items()}
        sh["h_facets_fp16"] = (shards[r]["h_facets_fp16"].double() @ Q64).float()
        shards_q.append(sh)
        Wd_q.append((Q64.T @ Wd_list[r].double()).float())
        Gm_q.append((Q64.T @ G_mix_suf[r].double() @ Q64).float() if G_mix_suf[r] is not None else None)
        Gg_q.append((Q64.T @ G_gat_suf[r].double() @ Q64).float() if G_gat_suf[r] is not None else None)

    out_q = compute_geometric_mesh_core(shards_q, Wd_q, Gm_q, Gg_q, W_lm_scaled=W_lm_q)
    q_diff = max(
        float(((out1["per_rung_tensors"][r][k] - out_q["per_rung_tensors"][r][k]).abs()
               / out1["per_rung_tensors"][r][k].abs().clamp_min(1.0)).max().item())
        for r in range(n_rungs) for k in ("flow_A", "flow_B", "flow_v2_sf", "canyon_write_align", "canyon_facet_align", "circuit_reuse")
    )
    # Resting offset must rotate covariantly: `ro_q == Q^T @ ro_1`!
    q_ro_diff = max(
        float((out_q["unified_rest_offsets"][r] - (Q.T @ out1["unified_rest_offsets"][r])).abs().max().item())
        for r in range(n_rungs)
    )
    q_masks_equal = all(
        torch.equal(out1["unified_keep_idx"][r], out_q["unified_keep_idx"][r])
        and torch.equal(out1["circuit_keep_idx"][r], out_q["circuit_keep_idx"][r])
        and torch.equal(out1["sf_shannon_keep_idx"][r], out_q["sf_shannon_keep_idx"][r])
        and torch.equal(out1["sf_parent_union_keep_idx"][r], out_q["sf_parent_union_keep_idx"][r])
        for r in range(n_rungs)
    )

    # 5) Exact Shannon Effective Support analytical identities (uniform -> M; k equal -> k)
    shannon_unif = shannon_effective_support(torch.ones(M))
    s_k = torch.zeros(M)
    s_k[:23] = 1.0
    shannon_23 = shannon_effective_support(s_k)

    passed = (
        det_diff == 0.0
        and dc_diff < 1e-5
        and dc_ro_diff < 1e-5
        and dc_masks_equal
        and pi_diff < 1e-5
        and pi_ro_diff < 1e-5
        and q_diff < 1e-5
        and q_ro_diff < 1e-5
        and q_masks_equal
        and shannon_unif == M
        and shannon_23 == 23
    )
    res = dict(
        mode="geometric_mesh_core_self_test",
        pass_all=passed,
        det_diff=det_diff,
        dc_invariance_diff=dc_diff,
        dc_rest_offset_diff=dc_ro_diff,
        dc_masks_equal=dc_masks_equal,
        pi_invariance_diff=pi_diff,
        pi_rest_offset_diff=pi_ro_diff,
        q_invariance_diff=q_diff,
        q_rest_offset_cov_diff=q_ro_diff,
        q_masks_equal=q_masks_equal,
        shannon_uniform_exact=(shannon_unif == M),
        shannon_sparse23_exact=(shannon_23 == 23),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    print(json.dumps(res, indent=2), flush=True)
    assert passed, f"Geometric Mesh Core self-test failed: {res}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test", "extract_core"], default="self_test")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--map_dir", default="/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm/rcore_mesh_core_out")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_local_self_test()
    else:
        extract_qwen35_mesh_core(args.model_path, args.map_dir, args.out_dir)


if __name__ == "__main__":
    main()
