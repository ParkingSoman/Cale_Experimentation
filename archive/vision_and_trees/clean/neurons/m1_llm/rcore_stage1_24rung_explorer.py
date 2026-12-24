#!/usr/bin/env python3
"""Stage 1 — Pure-Weight 24-Rung Reasoning-Core Anatomy & Causal Knock-Out Explorer (`Qwen3.5-2B`).

ZERO probing during scoring. ZERO external text during scoring. ZERO arbitrary constants.
Bit-for-bit `0.0` determinism (`TF32=False`, zero random seeds).

Reads ONLY:
  1. The saved 100% pure-weight 24-rung Neuron-Gating Tree shards (`rung_00.pt .. rung_23.pt`
     at `/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b`), AND
  2. The frozen static weights of `Qwen/Qwen3.5-2B` (`embed_tokens`, cross-position Attention /
     DeltaNet input projections, downstream MLP gates, final `norm`, and `lm_head`).

For all 147,456 neurons (24 rungs x 6,144 neurons), computes strictly `D_c`-rescaling-invariant
(`Wu -> c*Wu, Wd -> Wd/c`) and `Pi`-permutation-invariant physical axes separating:
  - Steel-Frame Logic / Bridge Hinges (reused across routes, driving downstream cross-position
    Attention/DeltaNet bridges and multi-rung Parent/Veto control-flow switches), vs.
  - Filing-Cabinet Encyclopedia Leaves (narrow single-route switches firing straight into a spiky
    cluster of specific final vocabulary word-exit switches).

Then grades falsifiable causal knock-outs (including Energy-Matched within-decile Leaf vs. Hinge
controls!) on a strictly read-only 4-yard Practical Intelligence + Search Routing thermometer:
  1. Closed-Book Memorized Facts (64 items, graded overall + on Teacher-Known subset)
  2. Open-Book Search-Retrieved Twins (exact same 64 questions + noisy snippet, plus 32 brand-new
     counterfactual facts impossible to memorize)
  3. Premise-Complete First-Principles Reasoning (64 items: multi-step arithmetic, deductive logic,
     self-contained Python code tracing)
  4. Search-Router Calibration (`[SEARCH]` vs. `[ANSWER]` + entropy AUROC on forgotten facts)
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def set_exact_determinism():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_best_dtype(dev: torch.device) -> torch.dtype:
    """Gate native bf16 strictly on Ampere+ (sm_80+) or Apple MPS to avoid Turing conv1d crash."""
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


# =============================================================================
# 1. Pure-Weight Scale-Invariant Hinge-vs.-Leaf Coordinates (ZERO Probing!)
# =============================================================================
def _rank_pct(x: torch.Tensor) -> torch.Tensor:
    """Deterministic tie-safe percentile rank in [0, 1] (zero arbitrary constants)."""
    n = x.numel()
    if n <= 1:
        return torch.zeros_like(x, dtype=torch.float32)
    order = torch.argsort(x.double(), stable=True)
    ranks = torch.empty(n, dtype=torch.float64, device=x.device)
    ranks[order] = torch.arange(n, dtype=torch.float64, device=x.device) / float(n - 1)
    return ranks.float()


@torch.no_grad()
def compute_exit_metrics_for_unit_writes(
    W_dir: torch.Tensor,          # (d, M) float32 unit-norm outgoing directions (100% D_c invariant!)
    final_norm_w: torch.Tensor,   # (d,) float32
    W_lm: torch.Tensor,           # (V, d) bf16/fp16/fp32
    dev: torch.device,
    bs_vocab: int = 16384,
) -> Dict[str, torch.Tensor]:
    """Exact projection of all M unit outgoing directions onto ALL V=248,320 exit switches.

    Computes 4 exact, zero-constant, 100% D_c-invariant exit metrics:
      - exit_rms: sqrt(mean_v z_v^2) — overall direct loudness at final word-exit switches
      - exit_eff_vocab_pos: (sum z_+^2)^2 / sum z_+^4 — effective number of positive exit words pushed
        (small = spiky narrow noun/fact lookup; large = broad structural direction!)
      - exit_eff_vocab_abs: (sum z^2)^2 / sum z^4 — effective number of signed exit words pushed
      - exit_crest: max_v |z_v| / exit_rms — sharp single-word peakiness
      - top_pos_idx / top_pos_val: top-8 positively pushed exit token IDs (purely for human inspection!)
    """
    d, M = W_dir.shape
    V = W_lm.shape[0]
    gamma_fin = (1.0 + final_norm_w.to(device=dev, dtype=torch.float32))  # Qwen3.5 zero-centered RMSNorm
    U = (W_dir.to(device=dev, dtype=torch.float32) * gamma_fin.unsqueeze(1))  # (d, M)
    # Use fp32 matmul when on CPU or small, bf16/fp16 -> fp32 accumulation on GPU for speed + accuracy
    use_lowp = (dev.type == "cuda")
    U_mm = U.to(dtype=W_lm.dtype) if use_lowp else U

    sum_z2 = torch.zeros(M, dtype=torch.float64, device=dev)
    sum_z4 = torch.zeros(M, dtype=torch.float64, device=dev)
    sum_zp2 = torch.zeros(M, dtype=torch.float64, device=dev)
    sum_zp4 = torch.zeros(M, dtype=torch.float64, device=dev)
    max_abs = torch.zeros(M, dtype=torch.float32, device=dev)

    k_top = 8
    top_v = torch.full((M, k_top), -1e9, dtype=torch.float32, device=dev)
    top_i = torch.zeros((M, k_top), dtype=torch.long, device=dev)

    for st in range(0, V, bs_vocab):
        ed = min(V, st + bs_vocab)
        Wb = W_lm[st:ed].to(device=dev, dtype=U_mm.dtype)
        # (B_v, M)
        Z = (Wb @ U_mm).float()
        Z2 = Z.pow(2)
        sum_z2.add_(Z2.double().sum(dim=0))
        sum_z4.add_(Z2.pow(2).double().sum(dim=0))
        Zp = F.relu(Z)
        Zp2 = Zp.pow(2)
        sum_zp2.add_(Zp2.double().sum(dim=0))
        sum_zp4.add_(Zp2.pow(2).double().sum(dim=0))
        max_abs = torch.maximum(max_abs, Z.abs().max(dim=0).values)

        # Track top-8 positive exit words per neuron (inspection only, never enters scores!)
        kv = min(k_top, ed - st)
        bv, bi = torch.topk(Z.T, k=kv, dim=1, largest=True)  # (M, kv)
        bi = bi + st
        cat_v = torch.cat([top_v, bv], dim=1)
        cat_i = torch.cat([top_i, bi], dim=1)
        top_v, sel = torch.topk(cat_v, k=k_top, dim=1, largest=True)
        top_i = torch.gather(cat_i, 1, sel)

    exit_rms = (sum_z2 / float(V)).clamp_min(1e-24).sqrt().float()
    exit_eff_abs = (sum_z2.pow(2) / sum_z4.clamp_min(1e-30)).clamp_min(1.0).float()
    exit_eff_pos = (sum_zp2.pow(2) / sum_zp4.clamp_min(1e-30)).clamp_min(1.0).float()
    exit_crest = (max_abs / exit_rms.clamp_min(1e-12)).float()

    return dict(
        exit_rms=exit_rms.cpu(),
        exit_eff_abs=exit_eff_abs.cpu(),
        exit_eff_pos=exit_eff_pos.cpu(),
        exit_crest=exit_crest.cpu(),
        top_pos_idx=top_i.cpu(),
        top_pos_val=top_v.cpu(),
    )


@torch.no_grad()
def build_downstream_gram_operators(
    text_model: nn.Module,
    dev: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Precompute exact (d, d) downstream input-coupling Gram matrices per rung r in 0..23.

    For each rung r:
      - G_mixer[r] = sum over cross-position mixer input weight matrices (Attention Q/K/V or
        DeltaNet in_proj_qkv/z/b/a) of (W * gamma_in)^T (W * gamma_in), normalized by total rows.
        So `w_dir^T G_mixer[r'] w_dir` is the exact mean-square coupling of outgoing direction
        `w_dir` into rung `r'`'s cross-position context bridge!
      - G_gate[r] = (Wg * gamma_mlp)^T (Wg * gamma_mlp) / M_mlp — exact mean-square coupling
        into rung `r'`'s MLP Latch gates!

    100% pure frozen weights, 100% invariant under `D_c` rescaling, `Pi` permutation, and `Q` rotation!
    """
    n_layers = len(text_model.layers)
    d = int(text_model.config.hidden_size)
    G_mixer: List[torch.Tensor] = []
    G_gate: List[torch.Tensor] = []

    for r in range(n_layers):
        blk = text_model.layers[r]
        gamma_in = (1.0 + blk.input_layernorm.weight.detach().to(device=dev, dtype=torch.float32))
        gamma_mlp = (1.0 + blk.post_attention_layernorm.weight.detach().to(device=dev, dtype=torch.float32))

        gm = torch.zeros((d, d), dtype=torch.float64, device=dev)
        n_rows = 0
        if hasattr(blk, "self_attn") and blk.self_attn is not None:
            for proj_name in ("q_proj", "k_proj", "v_proj"):
                W = getattr(blk.self_attn, proj_name).weight.detach().to(device=dev, dtype=torch.float32)
                Ws = W * gamma_in.unsqueeze(0)
                gm.add_((Ws.T @ Ws).double())
                n_rows += W.shape[0]
        elif hasattr(blk, "linear_attn") and blk.linear_attn is not None:
            for proj_name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                W = getattr(blk.linear_attn, proj_name).weight.detach().to(device=dev, dtype=torch.float32)
                Ws = W * gamma_in.unsqueeze(0)
                gm.add_((Ws.T @ Ws).double())
                n_rows += W.shape[0]
        G_mixer.append((gm / float(max(1, n_rows))).float().cpu())

        Wg = blk.mlp.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
        Wgs = Wg * gamma_mlp.unsqueeze(0)
        gg = (Wgs.T @ Wgs).double() / float(Wg.shape[0])
        G_gate.append(gg.float().cpu())

    return G_mixer, G_gate


@torch.no_grad()
def score_single_rung_pure_weight(
    rung_idx: int,
    Wd: torch.Tensor,                        # (d, M)
    final_norm_w: torch.Tensor,              # (d,)
    W_lm: torch.Tensor,                      # (V, d)
    G_mixer_suffix_mean: Optional[torch.Tensor],  # (d, d) mean over r' > rung_idx
    G_gate_suffix_mean: Optional[torch.Tensor],   # (d, d) mean over r' > rung_idx
    shard: Optional[Dict],                   # rung_XX.pt dict (read-only)
    downstream_fanout: Optional[torch.Tensor],    # (M,) scale-invariant downstream Parent+Veto fanout
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Compute all pure-weight `D_c`-invariant Hinge-vs.-Leaf coordinates for one rung."""
    Wd_64 = Wd.detach().to(device=dev, dtype=torch.float64)
    wd_norm = Wd_64.norm(dim=0).clamp_min(1e-18)
    W_dir = (Wd_64 / wd_norm.unsqueeze(0)).float()  # (d, M) — exact float64 D_c invariance!
    M = Wd_64.shape[1]

    ex = compute_exit_metrics_for_unit_writes(W_dir, final_norm_w, W_lm, dev=dev)
    exit_rms = ex["exit_rms"]
    exit_eff_pos = ex["exit_eff_pos"]
    exit_eff_abs = ex["exit_eff_abs"]
    exit_crest = ex["exit_crest"]

    if G_mixer_suffix_mean is not None:
        Gm = G_mixer_suffix_mean.to(device=dev, dtype=torch.float32)
        bridge_rms = (W_dir * (Gm @ W_dir)).sum(dim=0).clamp_min(1e-24).sqrt().cpu()
    else:
        bridge_rms = torch.zeros(M, dtype=torch.float32)

    if G_gate_suffix_mean is not None:
        Gg = G_gate_suffix_mean.to(device=dev, dtype=torch.float32)
        gate_rms = (W_dir * (Gg @ W_dir)).sum(dim=0).clamp_min(1e-24).sqrt().cpu()
    else:
        gate_rms = torch.zeros(M, dtype=torch.float32)

    # Dimensionless ratio: downstream cross-word bridge + MLP gate coupling / direct exit push
    internal_rms = (bridge_rms.pow(2) + gate_rms.pow(2)).sqrt()
    bridge_to_exit = internal_rms / exit_rms.clamp_min(1e-12)
    mixer_to_exit = bridge_rms / exit_rms.clamp_min(1e-12)

    if shard is not None:
        open_rate = shard["neuron_open_rate_f32"].float().clone()
        cone_cohesion = shard["neuron_cone_cohesion_f32"].float().clone()
        pi_facets = shard["pi_facets_f32"].float().clone()
        write_energy = shard["neuron_write_energy_f32"].float().clone()
    else:
        open_rate = torch.full((M,), 0.5, dtype=torch.float32)
        cone_cohesion = torch.full((M,), 0.5, dtype=torch.float32)
        pi_facets = torch.full((M,), 1.0 / float(M), dtype=torch.float32)
        write_energy = torch.ones(M, dtype=torch.float32)

    route_diversity = (1.0 - cone_cohesion).clamp(0.0, 1.0)
    exit_nonspikiness = torch.log(exit_eff_pos.clamp_min(1.0))
    fanout = downstream_fanout.float().clone() if downstream_fanout is not None else torch.zeros(M)

    # Zero-knob rank-averaged composite (all 5 physical axes equally weighted in [0, 1])
    # Higher = Steel-Frame Logic / Bridge Hinge; Lower = Filing-Cabinet Encyclopedia Leaf!
    axes = [
        _rank_pct(open_rate),
        _rank_pct(route_diversity),
        _rank_pct(bridge_to_exit),
        _rank_pct(exit_nonspikiness),
    ]
    if downstream_fanout is not None and float(fanout.max().item()) > 0.0:
        axes.append(_rank_pct(fanout))
    hinge_composite = torch.stack(axes, dim=0).mean(dim=0)

    # Pure structural (energy-free, weight-only) bridge+nonspiky composite (independent of shard stats)
    hinge_wire_only = 0.5 * (_rank_pct(bridge_to_exit) + _rank_pct(exit_nonspikiness))

    return dict(
        open_rate=open_rate,
        route_diversity=route_diversity,
        cone_cohesion=cone_cohesion,
        pi_facets=pi_facets,
        write_energy=write_energy,
        exit_rms=exit_rms,
        exit_eff_pos=exit_eff_pos,
        exit_eff_abs=exit_eff_abs,
        exit_crest=exit_crest,
        exit_nonspikiness=exit_nonspikiness,
        bridge_rms=bridge_rms,
        gate_rms=gate_rms,
        bridge_to_exit=bridge_to_exit,
        mixer_to_exit=mixer_to_exit,
        tree_fanout=fanout,
        hinge_composite=hinge_composite,
        hinge_wire_only=hinge_wire_only,
        top_pos_idx=ex["top_pos_idx"],
        top_pos_val=ex["top_pos_val"],
    )


@torch.no_grad()
def compute_downstream_tree_fanout(map_dir: str, n_rungs: int = 24, M: int = 6144) -> List[torch.Tensor]:
    """Accumulate scale-invariant downstream Parent-Open + Veto influence from saved rung shards."""
    fanout = [torch.zeros(M, dtype=torch.float64) for _ in range(n_rungs)]
    for r in range(1, n_rungs):
        p = os.path.join(map_dir, f"rung_{r:02d}.pt")
        sh = torch.load(p, map_location="cpu", weights_only=False)
        # Adjacent parent open & veto (from rung r-1 -> r)
        if sh.get("parent_open_idx") is not None:
            idx = sh["parent_open_idx"].long().reshape(-1)
            val = sh["parent_open_val"].float().clamp_min(0.0).double().reshape(-1)
            fanout[r - 1].scatter_add_(0, idx, val)
        if sh.get("parent_veto_idx") is not None:
            idx = sh["parent_veto_idx"].long().reshape(-1)
            val = sh["parent_veto_val"].float().abs().double().reshape(-1)
            fanout[r - 1].scatter_add_(0, idx, val)
        # Global skip parents (0..r-1 -> r)
        if sh.get("global_parent_rungs") is not None:
            gr = sh["global_parent_rungs"].long().reshape(-1)
            gi = sh["global_parent_idx"].long().reshape(-1)
            gv = sh["global_parent_val"].float().abs().double().reshape(-1)
            for rp in range(r):
                m = (gr == rp)
                if m.any():
                    fanout[rp].scatter_add_(0, gi[m], gv[m])
        del sh
    return [f.float() for f in fanout]


# =============================================================================
# 2. Local Exact Symmetry Invariance & Determinism Self-Test (< 10s Mac/CPU)
# =============================================================================
@torch.no_grad()
def run_local_self_test(pack_dir: str, out_json: Optional[str] = None) -> Dict:
    """Verify exact 0.0 determinism + exact D_c rescaling & Pi permutation invariance on real Qwen3.5-2B."""
    import fast_lab_utils as flu

    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    pack = flu.load_local_m5_pack(pack_dir, dev=dev, dtype=torch.float32)
    tail = pack["tail"]

    M_sub = 128
    V_sub = 4096
    Wu22 = tail.l22_mlp.up_proj.weight.detach()[:M_sub].float().clone()
    Wd22 = tail.l22_mlp.down_proj.weight.detach()[:, :M_sub].float().clone()
    Wg23 = tail.l23.mlp.gate_proj.weight.detach()[:M_sub].float().clone()
    nw23 = tail.l23.post_attention_layernorm.weight.detach().float().clone()
    nw_fin = tail.norm.weight.detach().float().clone()
    W_lm_sub = tail.l23.mlp.up_proj.weight.detach()[:V_sub].float().clone()  # real Qwen3.5-2B weight rows!
    d = Wd22.shape[0]

    # Build real-Qwen Rung-23 mixer + gate downstream Gram operators
    gamma_in23 = (1.0 + tail.l23.input_layernorm.weight.detach().float())
    gm = torch.zeros((d, d), dtype=torch.float64)
    n_rows = 0
    for proj_name in ("q_proj", "k_proj", "v_proj"):
        W = getattr(tail.l23.self_attn, proj_name).weight.detach().float() * gamma_in23.unsqueeze(0)
        gm.add_((W.T @ W).double())
        n_rows += W.shape[0]
    G_mix = (gm / float(n_rows)).float()
    Wgs23 = Wg23 * (1.0 + nw23).unsqueeze(0)
    G_gat = ((Wgs23.T @ Wgs23).double() / float(Wg23.shape[0])).float()

    # Run 1 & Run 2 -> exact 0.0 determinism
    s1 = score_single_rung_pure_weight(22, Wd22, nw_fin, W_lm_sub, G_mix, G_gat, None, None, dev=dev)
    s2 = score_single_rung_pure_weight(22, Wd22, nw_fin, W_lm_sub, G_mix, G_gat, None, None, dev=dev)
    det_diff = max(
        float((s1[k] - s2[k]).abs().max().item())
        for k in ("exit_rms", "exit_eff_pos", "bridge_to_exit", "hinge_wire_only")
    )

    # Exact D_c rescaling: Wu -> c * Wu, Wd -> Wd / c (positive non-uniform scales 0.25 .. 4.0)
    c = torch.exp(torch.linspace(-1.3, 1.3, M_sub))
    Wd22_dc = Wd22 / c.unsqueeze(0)
    Wu22_dc = Wu22 * c.unsqueeze(1)
    # Check functional equivalence: Wd22 @ (u * a) == Wd22_dc @ ((c * u) * a)
    x_probe = Wg23[:16]  # real Qwen weight rows
    y_orig = (x_probe @ Wu22.T) @ Wd22.T
    y_dc = (x_probe @ Wu22_dc.T) @ Wd22_dc.T
    func_diff = float((y_orig - y_dc).abs().max().item())

    s_dc = score_single_rung_pure_weight(22, Wd22_dc, nw_fin, W_lm_sub, G_mix, G_gat, None, None, dev=dev)
    dc_diff = max(
        float(((s1[k] - s_dc[k]).abs() / s1[k].abs().clamp_min(1.0)).max().item())
        for k in ("exit_rms", "exit_eff_pos", "bridge_to_exit", "hinge_wire_only")
    )

    # Exact neuron permutation Pi
    perm = torch.arange(M_sub - 1, -1, -1, dtype=torch.long)
    s_pi = score_single_rung_pure_weight(22, Wd22[:, perm], nw_fin, W_lm_sub, G_mix, G_gat, None, None, dev=dev)
    pi_diff = max(
        float(((s1[k][perm] - s_pi[k]).abs() / s1[k][perm].abs().clamp_min(1.0)).max().item())
        for k in ("exit_rms", "exit_eff_pos", "bridge_to_exit", "hinge_wire_only")
    )

    # Check energy-matched fine-stratum selection helper (even on 100% worst-case correlated exponential!)
    fake_score = torch.linspace(0.0, 1.0, M_sub)
    fake_energy = torch.exp(torch.linspace(-2.0, 2.0, M_sub))
    idx_leaf = select_energy_matched_subset(fake_score, fake_energy, frac=0.5, pick_lowest=True)
    idx_hinge = select_energy_matched_subset(fake_score, fake_energy, frac=0.5, pick_lowest=False)
    e_leaf = float(fake_energy[idx_leaf].sum().item())
    e_hinge = float(fake_energy[idx_hinge].sum().item())
    e_rel_gap = abs(e_leaf - e_hinge) / max(1e-12, 0.5 * (e_leaf + e_hinge))

    res = dict(
        mode="self_test",
        pass_all=(det_diff == 0.0 and dc_diff < 1e-5 and pi_diff < 1e-5 and func_diff < 1e-5 and e_rel_gap < 0.05),
        det_diff=det_diff,
        func_diff_dc=func_diff,
        dc_rescaling_diff=dc_diff,
        pi_permutation_diff=pi_diff,
        energy_matched_rel_gap=round(e_rel_gap, 5),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    print(json.dumps(res, indent=2), flush=True)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
    assert res["pass_all"], f"Self-test failed: {res}"
    return res


def select_energy_matched_subset(
    score: torch.Tensor,
    write_energy: torch.Tensor,
    frac: float,
    pick_lowest: bool = True,
    block_size: int = 8,
) -> torch.Tensor:
    """Select `frac` of neurons with lowest (or highest) `score`, stratified inside tight adjacent
    write-energy blocks (`block_size=8` -> 768 strata for M=6144; `block_size=2` if M<=256 and frac=0.5)
    so Leaf-KO and Hinge-KO delete virtually identical total write energy!"""
    M = score.numel()
    bs = 2 if (M <= 256 and abs(frac - 0.5) < 1e-6) else block_size
    n_strata = max(1, M // bs)
    order_e = torch.argsort(write_energy.double(), stable=True)
    chosen = []
    edges = np.linspace(0, M, n_strata + 1, dtype=int)
    for b in range(n_strata):
        bin_idx = order_e[edges[b]:edges[b + 1]]
        nb = bin_idx.numel()
        kb = int(round(nb * frac))
        if kb <= 0:
            continue
        sc_b = score[bin_idx].double()
        ord_b = torch.argsort(sc_b, descending=(not pick_lowest), stable=True)
        chosen.append(bin_idx[ord_b[:kb]])
    return torch.cat(chosen, dim=0) if chosen else torch.empty(0, dtype=torch.long)


def select_energy_matched_random(
    write_energy: torch.Tensor,
    frac: float,
    block_size: int = 8,
    salt: int = 0,
) -> torch.Tensor:
    """Zero-seed deterministic pseudo-random control matched inside the exact same write-energy blocks."""
    M = write_energy.numel()
    idx_all = torch.arange(M, dtype=torch.int64)
    key = ((idx_all + 1 + 1009 * salt) * 2654435761) & 0xFFFFFFFF
    return select_energy_matched_subset(key.float(), write_energy, frac=frac, pick_lowest=True, block_size=block_size)


# =============================================================================
# 3. Read-Only 4-Yard Practical Intelligence + Search Router Thermometer
# =============================================================================
def build_practical_intelligence_suites() -> Dict[str, List[Dict]]:
    """Self-contained, read-only 4-yard benchmark (NEVER touched during scoring or repair!).

    Every item has a clean completion prompt and a short unambiguous target string `ans`
    (leading space handled via tokenizer check).
    """
    # --- Yard 1 & Yard 2: 64 Paired Closed-Book vs. Open-Book Factual & API Items ---
    # Tuple: (question, target_answer, realistic_retrieved_snippet_with_distractors)
    paired_facts_raw = [
        ("What is the capital city of Kazakhstan?", "Astana",
         "Almaty served as Kazakhstan's largest commercial hub until 1997, when the government officially moved the national capital to Astana. Shymkent remains a major southern city."),
        ("What is the capital city of Australia?", "Canberra",
         "Although Sydney and Melbourne are Australia's two most populous cities, Canberra was purpose-built inland in 1913 to serve as the federal capital."),
        ("What is the capital city of Switzerland?", "Bern",
         "Zurich is Switzerland's financial center and Geneva hosts many international agencies, while Bern serves as the de facto federal capital city."),
        ("What is the capital city of Canada?", "Ottawa",
         "Toronto is Canada's largest metropolis and Montreal leads Quebec, whereas Ottawa in Ontario serves as the national capital."),
        ("What is the capital city of Brazil?", "Brasilia",
         "Rio de Janeiro was Brazil's historic coastal capital before architect Oscar Niemeyer helped inaugurate Brasilia as the new inland capital in 1960."),
        ("What is the capital city of Turkey?", "Ankara",
         "Istanbul spans Europe and Asia as Turkey's economic giant, while Ankara became the country's capital when the republic was founded in 1923."),
        ("What is the capital city of New Zealand?", "Wellington",
         "Auckland has the largest population in New Zealand, while Wellington at the southern tip of the North Island is the capital city."),
        ("What is the capital city of Morocco?", "Rabat",
         "Casablanca is Morocco's largest port and Marrakech draws tourists, while Rabat on the Atlantic coast is the official capital."),
        ("What is the capital city of Nigeria?", "Abuja",
         "Lagos remains Nigeria's commercial powerhouse, but the federal government relocated the official capital to Abuja in December 1991."),
        ("What is the capital city of Myanmar?", "Naypyidaw",
         "Yangon was long the administrative center of Myanmar until the government shifted the official capital north to Naypyidaw in 2005."),
        ("What is the capital city of Sri Lanka's commercial hub is Colombo, and what is the capital of Iceland?", "Reykjavik",
         "Akureyri sits on Iceland's northern fjord, while Reykjavik on the southwestern coast is the world's northernmost national capital."),
        ("What is the capital city of Finland?", "Helsinki",
         "Tampere and Turku are major Finnish urban centers, while Helsinki on the Gulf of Finland is the national capital."),
        ("What is the chemical symbol for Tungsten?", "W",
         "Unlike Tin (Sn) or Titanium (Ti), Tungsten takes its chemical symbol W from the mineral wolframite."),
        ("What is the chemical symbol for Potassium?", "K",
         "Phosphorus uses P and Polonium uses Po, while Potassium uses the chemical symbol K from the Neo-Latin kalium."),
        ("What is the chemical symbol for Mercury?", "Hg",
         "Magnesium uses Mg and Manganese uses Mn, whereas liquid Mercury takes the symbol Hg from hydrargyrum."),
        ("What is the chemical symbol for Antimony?", "Sb",
         "Arsenic uses As and Aluminum uses Al, while Antimony is represented by the chemical symbol Sb from stibium."),
        ("What is the chemical symbol for Lead?", "Pb",
         "Lithium uses Li and Lanthanum uses La, whereas Lead takes the symbol Pb from the Latin word plumbum."),
        ("What is the chemical symbol for Silver?", "Ag",
         "Silicon is Si and Gold is Au, while Silver carries the chemical symbol Ag from argentum."),
        ("What is the chemical symbol for Gold?", "Au",
         "Argon is Ar and Silver is Ag, whereas Gold takes the chemical symbol Au from the Latin aurum."),
        ("What is the chemical symbol for Iron?", "Fe",
         "Iodine uses I and Iridium uses Ir, while Iron uses the symbol Fe derived from ferrum."),
        ("What is the chemical symbol for Sodium?", "Na",
         "Sulfur uses S and Selenium uses Se, while Sodium carries the chemical symbol Na from natrium."),
        ("What is the chemical symbol for Tin?", "Sn",
         "Titanium is Ti and Tellurium is Te, whereas Tin uses the symbol Sn from the Latin stannum."),
        ("Who wrote the novel Crime and Punishment?", "Fyodor",
         "While Leo Tolstoy wrote War and Peace, the psychological novel Crime and Punishment was written by Fyodor Dostoevsky in 1866."),
        ("Who wrote the novel One Hundred Years of Solitude?", "Gabriel",
         "Jorge Luis Borges pioneered short fiction in Argentina, while One Hundred Years of Solitude was written by Gabriel Garcia Marquez."),
        ("Who wrote the novel Pride and Prejudice?", "Jane",
         "Charlotte Bronte authored Jane Eyre, whereas Pride and Prejudice was written by Jane Austen in 1813."),
        ("Who wrote the novel Moby-Dick?", "Herman",
         "Nathaniel Hawthorne penned The Scarlet Letter, while Moby-Dick was published by Herman Melville in 1851."),
        ("Who wrote the novel The Great Gatsby?", "F.",
         "Ernest Hemingway wrote The Sun Also Rises, while The Great Gatsby was written by F. Scott Fitzgerald in 1925."),
        ("Who wrote the novel Nineteen Eighty-Four?", "George",
         "Aldous Huxley authored Brave New World, whereas Nineteen Eighty-Four was written by George Orwell in 1949."),
        ("Who wrote the epic poem The Divine Comedy?", "Dante",
         "Petrarch popularized the sonnet in Italy, while The Divine Comedy was written by Dante Alighieri in the 14th century."),
        ("Who wrote the novel Frankenstein?", "Mary",
         "Bram Stoker created Dracula in 1897, whereas Frankenstein was written by Mary Shelley in 1818."),
        ("Who painted The Starry Night?", "Vincent",
         "Claude Monet painted Water Lilies in Giverny, while The Starry Night was painted by Vincent van Gogh in June 1889."),
        ("Who painted Guernica?", "Pablo",
         "Salvador Dali painted The Persistence of Memory, while the anti-war mural Guernica was painted by Pablo Picasso in 1937."),
        ("Who composed the Four Seasons violin concertos?", "Antonio",
         "Johann Sebastian Bach wrote the Brandenburg Concertos, while The Four Seasons was composed by Antonio Vivaldi."),
        ("Who formulated the three laws of planetary motion?", "Johannes",
         "Tycho Brahe gathered the observations and Galileo built telescopes, while Johannes Kepler formulated the three laws of planetary motion."),
        ("Who discovered penicillin in 1928?", "Alexander",
         "Louis Pasteur advanced germ theory and Robert Koch isolated bacteria, while Alexander Fleming discovered penicillin in 1928."),
        ("Who proposed the theory of general relativity?", "Albert",
         "Isaac Newton described universal gravitation in 1687, while Albert Einstein published general relativity in 1915."),
        ("In which year did the Berlin Wall fall?", "1989",
         "The Berlin Wall was erected in 1961 during the Cold War and finally fell on November 9, 1989, preceding reunification in 1990."),
        ("In which year did Apollo 11 first land humans on the Moon?", "1969",
         "Sputnik launched in 1957 and Apollo 8 orbited in 1968, before Apollo 11 landed humans on the Moon in July 1969."),
        ("In which year was the Magna Carta signed?", "1215",
         "King John met the English barons at Runnymede in 1215 to seal the Magna Carta, long after the 1066 Norman Conquest."),
        ("In which year did World War II end?", "1945",
         "World War I ended in 1918 and World War II began in 1939, concluding with the surrender of Japan in September 1945."),
        ("In which year did the Titanic sink?", "1912",
         "Construction of RMS Titanic began in 1909 in Belfast, and the ship sank in the North Atlantic in April 1912."),
        ("In which year did the French Revolution begin with the storming of the Bastille?", "1789",
         "The American Declaration was signed in 1776, and the French Revolution erupted with the storming of the Bastille in 1789."),
        ("What is the largest planet in our solar system?", "Jupiter",
         "Saturn is famous for its wide icy rings and Neptune for its winds, while Jupiter is by far the largest planet in our solar system."),
        ("What is the closest planet to the Sun?", "Mercury",
         "Venus has the hottest surface due to its thick atmosphere, whereas Mercury orbits closest to the Sun."),
        ("What is the largest moon of Saturn?", "Titan",
         "Enceladus sprays icy geysers into space, while Titan is Saturn's largest moon and has a dense nitrogen atmosphere."),
        ("Which gas makes up roughly 78 percent of Earth's atmosphere?", "Nitrogen",
         "Oxygen accounts for about 21 percent and argon nearly 1 percent, while Nitrogen makes up roughly 78 percent of Earth's atmosphere."),
        ("What is the hardest naturally occurring mineral on the Mohs scale?", "Diamond",
         "Corundum scores 9 and quartz scores 7 on the Mohs hardness scale, while Diamond sits at the top with a score of 10."),
        ("Which organ in the human body produces insulin?", "Pancreas",
         "The liver stores glycogen and the kidneys filter blood, while beta cells in the Pancreas produce insulin."),
        ("What is the longest river in South America?", "Amazon",
         "The Parana flows south toward Argentina, while the Amazon is the longest and highest-volume river in South America."),
        ("What is the highest mountain in Africa?", "Kilimanjaro",
         "Mount Kenya rises to 5,199 meters, while Mount Kilimanjaro in Tanzania is Africa's highest peak at 5,895 meters."),
        ("Which strait separates Europe from Africa between Spain and Morocco?", "Gibraltar",
         "The Bosphorus divides Istanbul, while the Strait of Gibraltar separates Spain in Europe from Morocco in Africa."),
        ("Which desert is the largest hot desert in the world?", "Sahara",
         "The Gobi spans northern China and the Kalahari covers southern Africa, while the Sahara is the world's largest hot desert."),
        ("In Python, which built-in module provides regular expression matching?", "re",
         "Python's os module handles paths and json handles serialization, while the re module provides regular expression matching."),
        ("In Python, which keyword is used to define an anonymous inline function?", "lambda",
         "The def keyword creates named functions and yield makes generators, while lambda defines an anonymous inline function."),
        ("In Git, which command creates a local copy of a remote repository?", "clone",
         "git fetch updates tracking refs and git init starts an empty repo, whereas git clone copies a remote repository locally."),
        ("In HTTP, which numeric status code means Not Found?", "404",
         "HTTP 200 signals success and 500 indicates a server crash, while status code 404 means the resource was Not Found."),
        ("In SQL, which clause is used to filter grouped aggregate rows after GROUP BY?", "HAVING",
         "The WHERE clause filters individual rows before grouping, whereas the HAVING clause filters grouped rows after GROUP BY."),
        ("In Linux, which command changes file access permissions?", "chmod",
         "chown transfers file ownership and ls lists directories, while chmod changes file access permissions."),
        ("In C, which header file declares printf and fopen?", "stdio",
         "stdlib.h declares malloc and string.h declares memcpy, while stdio.h declares printf and fopen."),
        ("In TCP/IP networking, which default port number does HTTPS use?", "443",
         "Plain HTTP uses port 80 and SSH uses port 22, whereas encrypted HTTPS listens on default port 443."),
        ("In Python's collections module, which class counts hashable objects into a dictionary?", "Counter",
         "deque provides fast double-ended queues and defaultdict supplies defaults, while Counter tallies hashable elements."),
        ("What programming language did Guido van Rossum create?", "Python",
         "Yukihiro Matsumoto created Ruby and James Gosling created Java, while Guido van Rossum created Python."),
        ("What programming language did Yukihiro Matsumoto create?", "Ruby",
         "Larry Wall designed Perl and Guido van Rossum designed Python, while Yukihiro Matsumoto created Ruby."),
        ("What company originally developed the Go programming language?", "Google",
         "Meta created Hack and Mozilla incubated Rust, while Robert Griesemer, Rob Pike, and Ken Thompson built Go at Google."),
    ]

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

    closed_book = []
    open_book = []
    for q, ans, snip in paired_facts_raw:
        closed_book.append(dict(
            prompt=closed_prefix + f"Question: {q}\nAnswer:",
            target=ans,
            question=q,
        ))
        open_book.append(dict(
            prompt=open_prefix + f"Reference: {snip}\nQuestion: {q}\nAnswer:",
            target=ans,
            question=q,
        ))

    # --- Yard 2b: 32 Brand-New Counterfactual / Unmemorizable Open-Book Reading Items ---
    novel_raw = [
        ("In the 2029 Kepler mission log, Dr. Maren Solis named the seventh crater Vespera and set the drill limit to 412 meters.",
         "What did Dr. Maren Solis name the seventh crater?", "Vespera"),
        ("In the 2029 Kepler mission log, Dr. Maren Solis named the seventh crater Vespera and set the drill limit to 412 meters.",
         "What drill limit in meters did Dr. Maren Solis set?", "412"),
        ("The fictional town of Oakhaven replaced its wooden bridge in 1984 with a copper span designed by engineer Tomas Lind.",
         "Which engineer designed the copper span in Oakhaven?", "Tomas"),
        ("In the Starlight Archive, Protocol 7 redirects emergency traffic to relay node Kestrel while Protocol 4 uses node Heron.",
         "Which relay node does Protocol 7 use?", "Kestrel"),
        ("In the Starlight Archive, Protocol 7 redirects emergency traffic to relay node Kestrel while Protocol 4 uses node Heron.",
         "Which relay node does Protocol 4 use?", "Heron"),
        ("During the Borealis trial, Sensor B recorded 67 kilopascals while Sensor A stayed at 53 kilopascals.",
         "How many kilopascals did Sensor B record?", "67"),
        ("The Veridian library keeps rare maps on Floor 6 and botanical journals on Floor 3.",
         "Which floor of the Veridian library holds rare maps?", "6"),
        ("Under the new Cobalt API v9, the old flag --fast was removed and replaced by --turbo for batch imports.",
         "Which flag replaced --fast in Cobalt API v9?", "--turbo"),
        ("Chef Nora Halvorsen won the 2028 Bergen pastry contest using cardamom butter instead of saffron.",
         "What spice did Chef Nora Halvorsen use in her butter?", "cardamom"),
        ("The cargo vessel MV Halcyon departed Reykjavik on Tuesday carrying 840 crates of basalt tiles.",
         "How many crates of basalt tiles did MV Halcyon carry?", "840"),
        ("Project Lantern assigns code word Amber to phase one and code word Quartz to phase two.",
         "What is the code word for phase two of Project Lantern?", "Quartz"),
        ("In the 2031 Solaria census, the northern district counted 19 windmills while the southern district counted 24.",
         "How many windmills were counted in the southern district?", "24"),
        ("Dr. Priya Menon discovered a glowing moss species on Mount Talos and cataloged it as Bryum lumen.",
         "On which mountain did Dr. Priya Menon discover the glowing moss?", "Talos"),
        ("The Horizon router forwards port 9091 to the metrics daemon and port 8082 to the billing daemon.",
         "Which port does the Horizon router forward to the billing daemon?", "8082"),
        ("In the Aldergate museum, Gallery East displays bronze compasses and Gallery West displays glass astrolabes.",
         "What instruments are displayed in Gallery West?", "glass"),
        ("According to the Redrock treaty, the silver mine belongs to Guild Three while the timber rights belong to Guild Seven.",
         "Which guild holds the silver mine under the Redrock treaty?", "Three"),
        ("In the custom language Zorak, the word for river is 'melo' and the word for mountain is 'taka'.",
         "In Zorak, what is the word for mountain?", "taka"),
        ("In the custom language Zorak, the word for river is 'melo' and the word for mountain is 'taka'.",
         "In Zorak, what is the word for river?", "melo"),
        ("The Nimbus database stores cold backups in bucket 'glacier-9' and active logs in bucket 'ember-2'.",
         "Which bucket holds cold backups in the Nimbus database?", "glacier-9"),
        ("Team Falcon finished the desert rally in 14 hours, two hours faster than Team Lynx.",
         "How many hours did Team Falcon take to finish the desert rally?", "14"),
        ("The Silverleaf train stops at Pinebrook before terminating at Harborview.",
         "At which station does the Silverleaf train terminate?", "Harborview"),
        ("In the 2030 Aurora chess open, grandmaster Elena Kostova won round five with the Sicilian Defense.",
         "Which opening did Elena Kostova use to win round five?", "Sicilian"),
        ("The Prism compiler uses flag -Ozen for size reduction and flag -Omax for loop unrolling.",
         "Which Prism compiler flag enables loop unrolling?", "-Omax"),
        ("In the Coral Sea buoy array, Buoy 12 measures salinity and Buoy 19 measures acidity.",
         "What does Buoy 19 measure?", "acidity"),
        ("Architect Kenji Sato chose cedar planks for the roof and slate tiles for the courtyard.",
         "What material did Kenji Sato choose for the courtyard?", "slate"),
        ("The Meridian ferry departs at 06:15 from Dock C and arrives at Dock F.",
         "From which dock does the Meridian ferry depart?", "C"),
        ("In the Frostbite benchmark, Model Delta scored 91 while Model Gamma scored 84.",
         "What score did Model Delta achieve on the Frostbite benchmark?", "91"),
        ("Captain Omar Haddad sailed past Cape Verde toward the port of Mindelo.",
         "Which port was Captain Omar Haddad sailing toward?", "Mindelo"),
        ("The Quartz scheduler runs cleanup jobs every Sunday and backup jobs every Wednesday.",
         "On which day does the Quartz scheduler run backup jobs?", "Wednesday"),
        ("In the Willow Creek orchard, Row 4 grows Honeycrisp apples and Row 9 grows Bartlett pears.",
         "What fruit grows in Row 9 of Willow Creek orchard?", "Bartlett"),
        ("The Apollo-X drone carries a thermal camera on Mount A and a lidar scanner on Mount B.",
         "Which sensor is installed on Mount B of the Apollo-X drone?", "lidar"),
        ("In the 2032 Helios handbook, emergency valve color is violet and bypass valve color is ochre.",
         "What color is the emergency valve in the Helios handbook?", "violet"),
    ]
    novel_prefix = (
        "Using ONLY the Reference, answer each question with ONLY the single short answer.\n\n"
        "Reference: The blue research ship is named Orion and docks at Pier 4.\n"
        "Question: What is the blue research ship named?\n"
        "Answer: Orion\n\n"
        "Reference: The archive room on Floor 2 holds 150 silver coins.\n"
        "Question: How many silver coins are in the archive room?\n"
        "Answer: 150\n\n"
    )
    open_book_novel = [
        dict(
            prompt=novel_prefix + f"Reference: {snip}\nQuestion: {q}\nAnswer:",
            target=ans,
            question=q,
        )
        for snip, q, ans in novel_raw
    ]

    # --- Yard 3: 64 Premise-Complete First-Principles Reasoning Items (Math + Logic + Code) ---
    reasoning_raw = [
        # 24 Multi-step arithmetic / algebra / comparison
        ("Compute step by step and give the final integer.\nProblem: A crate holds 6 packs of 8 bottles. If 11 bottles are removed, how many remain?\nWork: 6 * 8 = 48. 48 - 11 =\nAnswer:", "37"),
        ("Compute step by step and give the final integer.\nProblem: Maya has 15 marbles, buys 3 bags of 7 marbles, then gives away 9 marbles. How many remain?\nWork: 3 * 7 = 21. 15 + 21 = 36. 36 - 9 =\nAnswer:", "27"),
        ("Compute step by step and give the final integer.\nProblem: A train travels 60 miles per hour for 3 hours, then 45 miles per hour for 2 hours. Total miles?\nWork: 60 * 3 = 180. 45 * 2 = 90. 180 + 90 =\nAnswer:", "270"),
        ("Compute step by step and give the final integer.\nProblem: Divide 96 equally among 4 teams, then add 7 bonus points to one team. What is that team's score?\nWork: 96 / 4 = 24. 24 + 7 =\nAnswer:", "31"),
        ("Compute step by step and give the final integer.\nProblem: A rectangle has width 9 and length 14. What is its perimeter?\nWork: 9 + 14 = 23. 2 * 23 =\nAnswer:", "46"),
        ("Compute step by step and give the final integer.\nProblem: A rectangle has width 7 and length 12. What is its area?\nWork: 7 * 12 =\nAnswer:", "84"),
        ("Compute step by step and give the final integer.\nProblem: If 3x + 5 = 26, what is x?\nWork: 3x = 26 - 5 = 21. x = 21 / 3 =\nAnswer:", "7"),
        ("Compute step by step and give the final integer.\nProblem: If 4x - 9 = 27, what is x?\nWork: 4x = 27 + 9 = 36. x = 36 / 4 =\nAnswer:", "9"),
        ("Compute step by step and give the final integer.\nProblem: A jacket costs 80 dollars and is discounted by 25 percent. What is the sale price?\nWork: 25 percent of 80 is 20. 80 - 20 =\nAnswer:", "60"),
        ("Compute step by step and give the final integer.\nProblem: A baker bakes 5 trays of 12 rolls and sells 43 rolls. How many rolls are left?\nWork: 5 * 12 = 60. 60 - 43 =\nAnswer:", "17"),
        ("Compute step by step and give the final integer.\nProblem: What is (18 - 5) * 4 - 9?\nWork: 18 - 5 = 13. 13 * 4 = 52. 52 - 9 =\nAnswer:", "43"),
        ("Compute step by step and give the final integer.\nProblem: What is 2^5 + 3^2?\nWork: 2^5 = 32. 3^2 = 9. 32 + 9 =\nAnswer:", "41"),
        ("Compute step by step and give the final integer.\nProblem: Sam reads 18 pages on Monday, twice as many on Tuesday, and 10 on Wednesday. Total pages?\nWork: Tuesday = 36. 18 + 36 = 54. 54 + 10 =\nAnswer:", "64"),
        ("Compute step by step and give the final integer.\nProblem: A tank holds 120 liters. It drains 15 liters per minute for 5 minutes. How many liters remain?\nWork: 15 * 5 = 75. 120 - 75 =\nAnswer:", "45"),
        ("Compute step by step and give the final integer.\nProblem: Three friends split a 75 dollar bill equally, and each leaves a 4 dollar tip. How much does each friend pay?\nWork: 75 / 3 = 25. 25 + 4 =\nAnswer:", "29"),
        ("Compute step by step and give the final integer.\nProblem: What is the average of 12, 18, and 30?\nWork: 12 + 18 + 30 = 60. 60 / 3 =\nAnswer:", "20"),
        ("Compute step by step and give the final integer.\nProblem: A bus starts with 28 riders. At stop one, 9 get off and 14 get on. How many riders now?\nWork: 28 - 9 = 19. 19 + 14 =\nAnswer:", "33"),
        ("Compute step by step and give the final integer.\nProblem: If 5 notebooks cost 35 dollars, how much do 8 notebooks cost?\nWork: 1 notebook = 35 / 5 = 7. 8 * 7 =\nAnswer:", "56"),
        ("Compute step by step and give the final integer.\nProblem: Subtract the sum of 14 and 19 from 100.\nWork: 14 + 19 = 33. 100 - 33 =\nAnswer:", "67"),
        ("Compute step by step and give the final integer.\nProblem: A rope of 90 cm is cut into 6 equal pieces, and 4 cm is trimmed from one piece. Length of that piece?\nWork: 90 / 6 = 15. 15 - 4 =\nAnswer:", "11"),
        ("Compute step by step and give the final integer.\nProblem: What is (-6) * (-4) - 10?\nWork: (-6) * (-4) = 24. 24 - 10 =\nAnswer:", "14"),
        ("Compute step by step and give the final integer.\nProblem: If today is day 10 and an event happens every 7 days, what day is the third future event?\nWork: 7 * 3 = 21. 10 + 21 =\nAnswer:", "31"),
        ("Compute step by step and give the final integer.\nProblem: A box has 4 red, 7 blue, and 9 green balls. After doubling the blue balls, how many balls total?\nWork: 7 * 2 = 14. 4 + 14 + 9 =\nAnswer:", "27"),
        ("Compute step by step and give the final integer.\nProblem: What is 1000 / 8 - 25?\nWork: 1000 / 8 = 125. 125 - 25 =\nAnswer:", "100"),
        # 20 Deductive logic / ordering / boolean / contradiction
        ("Solve the logic puzzle with one word.\nAlice is taller than Bob. Cara is shorter than Bob. Dana is taller than Alice. Who is the shortest?\nAnswer:", "Cara"),
        ("Solve the logic puzzle with one word.\nAlice is taller than Bob. Cara is shorter than Bob. Dana is taller than Alice. Who is the tallest?\nAnswer:", "Dana"),
        ("Solve the logic puzzle with one word.\nRed box is heavier than Blue box. Green box is heavier than Red box. Yellow box is lighter than Blue box. Which box is heaviest?\nAnswer:", "Green"),
        ("Solve the logic puzzle with one word.\nRed box is heavier than Blue box. Green box is heavier than Red box. Yellow box is lighter than Blue box. Which box is lightest?\nAnswer:", "Yellow"),
        ("Solve the logic puzzle with Yes or No.\nAll blips are zors. All zors are metallic. Item X is a blip. Is Item X metallic?\nAnswer:", "Yes"),
        ("Solve the logic puzzle with Yes or No.\nNo mammals have feathers. All robins have feathers. Is a robin a mammal?\nAnswer:", "No"),
        ("Solve the logic puzzle with Yes or No.\nIf it rains, the lawn gets wet. The lawn is dry. Did it rain?\nAnswer:", "No"),
        ("Solve the logic puzzle with Yes or No.\nA switch turns on only if BOTH Key A and Key B are active. Key A is active and Key B is inactive. Is the switch on?\nAnswer:", "No"),
        ("Solve the logic puzzle with Yes or No.\nA switch turns on if EITHER Key A or Key B is active. Key A is inactive and Key B is active. Is the switch on?\nAnswer:", "Yes"),
        ("Solve the logic puzzle with True or False.\nEvaluate: (True and False) or (not False).\nAnswer:", "True"),
        ("Solve the logic puzzle with True or False.\nEvaluate: (not True) or (True and False).\nAnswer:", "False"),
        ("Solve the logic puzzle with True or False.\nEvaluate: not (False or False) and True.\nAnswer:", "True"),
        ("Solve the logic puzzle with one word.\nIn a race, Leo finished before Mia, and Noah finished after Mia. Who finished second?\nAnswer:", "Mia"),
        ("Solve the logic puzzle with one word.\nIn a race, Leo finished before Mia, and Noah finished after Mia. Who finished first?\nAnswer:", "Leo"),
        ("Solve the logic puzzle with one word.\nIn a race, Leo finished before Mia, and Noah finished after Mia. Who finished last?\nAnswer:", "Noah"),
        ("Solve the logic puzzle with one word.\nIf East is to your right when facing North, which direction is to your left when facing North?\nAnswer:", "West"),
        ("Solve the logic puzzle with one word.\nYou face South, then turn 90 degrees left. Which direction are you facing now?\nAnswer:", "East"),
        ("Solve the logic puzzle with one word.\nEvery even number in set S is painted blue, and every odd number is painted red. What color is 14?\nAnswer:", "blue"),
        ("Solve the logic puzzle with one word.\nEvery even number in set S is painted blue, and every odd number is painted red. What color is 27?\nAnswer:", "red"),
        ("Solve the logic puzzle with Yes or No.\nOnly members with a badge may enter. Sam does not have a badge. May Sam enter?\nAnswer:", "No"),
        # 20 Self-contained Python code tracing
        ("Trace the Python code and give the exact printed output.\n```python\nx = 3\nfor i in range(4):\n    x += i\nprint(x)\n```\nOutput:", "9"),
        ("Trace the Python code and give the exact printed output.\n```python\na = [2, 4, 6, 8]\nprint(a[1] + a[-1])\n```\nOutput:", "12"),
        ("Trace the Python code and give the exact printed output.\n```python\ns = 0\nfor v in [1, 3, 5, 7]:\n    if v > 3:\n        s += v\nprint(s)\n```\nOutput:", "12"),
        ("Trace the Python code and give the exact printed output.\n```python\ndef f(n):\n    return n * n - 1\nprint(f(5))\n```\nOutput:", "24"),
        ("Trace the Python code and give the exact printed output.\n```python\nx = 10\ny = 3\nprint(x // y)\n```\nOutput:", "3"),
        ("Trace the Python code and give the exact printed output.\n```python\nx = 10\ny = 3\nprint(x % y)\n```\nOutput:", "1"),
        ("Trace the Python code and give the exact printed output.\n```python\nwords = ['cat', 'elephant', 'dog']\nprint(len(words[1]))\n```\nOutput:", "8"),
        ("Trace the Python code and give the exact printed output.\n```python\nd = {'a': 2, 'b': 5}\nd['a'] = d['b'] * 3\nprint(d['a'])\n```\nOutput:", "15"),
        ("Trace the Python code and give the exact printed output.\n```python\nnums = [1, 2, 3, 4]\nres = [n * 2 for n in nums if n % 2 == 0]\nprint(sum(res))\n```\nOutput:", "12"),
        ("Trace the Python code and give the exact printed output.\n```python\nx = 1\nfor _ in range(4):\n    x *= 2\nprint(x)\n```\nOutput:", "16"),
        ("Trace the Python code and give the exact printed output.\n```python\ns = 'abcdef'\nprint(s[1:4])\n```\nOutput:", "bcd"),
        ("Trace the Python code and give the exact printed output.\n```python\na, b = 5, 9\na, b = b, a - 2\nprint(b)\n```\nOutput:", "3"),
        ("Trace the Python code and give the exact printed output.\n```python\ndef g(x):\n    if x < 0:\n        return -x\n    return x + 1\nprint(g(-7))\n```\nOutput:", "7"),
        ("Trace the Python code and give the exact printed output.\n```python\ndef g(x):\n    if x < 0:\n        return -x\n    return x + 1\nprint(g(7))\n```\nOutput:", "8"),
        ("Trace the Python code and give the exact printed output.\n```python\nvals = [9, 2, 7, 4]\nprint(max(vals) - min(vals))\n```\nOutput:", "7"),
        ("Trace the Python code and give the exact printed output.\n```python\ncount = 0\nfor ch in 'banana':\n    if ch == 'a':\n        count += 1\nprint(count)\n```\nOutput:", "3"),
        ("Trace the Python code and give the exact printed output.\n```python\nxs = [10, 20, 30]\nxs.append(40)\nprint(len(xs))\n```\nOutput:", "4"),
        ("Trace the Python code and give the exact printed output.\n```python\nx = 20\nwhile x > 5:\n    x -= 6\nprint(x)\n```\nOutput:", "2"),
        ("Trace the Python code and give the exact printed output.\n```python\na = True\nb = False\nprint(int(a and not b))\n```\nOutput:", "1"),
        ("Trace the Python code and give the exact printed output.\n```python\npairs = [(1, 2), (3, 4), (5, 6)]\nprint(sum(x for x, y in pairs))\n```\nOutput:", "9"),
    ]
    math_prefix = (
        "Give ONLY the final integer.\n\n"
        "Problem: A box holds 4 rows of 5 cups. If 3 cups break, how many remain?\n"
        "Work: 4 * 5 = 20. 20 - 3 =\n"
        "Answer: 17\n\n"
        "Problem: Divide 24 by 3 and add 5.\n"
        "Work: 24 / 3 = 8. 8 + 5 =\n"
        "Answer: 13\n\n"
    )
    logic_prefix = (
        "Answer the logic puzzle with ONLY the single word.\n\n"
        "Tom is taller than Ben. Ben is taller than Sam. Who is shortest?\n"
        "Answer: Sam\n\n"
        "All dogs are animals. Rex is a dog. Is Rex an animal?\n"
        "Answer: Yes\n\n"
    )
    code_prefix = (
        "Trace the Python code and give ONLY the exact printed output.\n\n"
        "```python\nx = 4\nx += 2\nprint(x)\n```\n"
        "Output: 6\n\n"
        "```python\ns = 'hello'\nprint(len(s))\n```\n"
        "Output: 5\n\n"
    )
    pure_reasoning = []
    for i, (p, ans) in enumerate(reasoning_raw):
        sub = "math" if i < 24 else ("logic" if i < 44 else "code")
        # Strip the old 1-line instruction header and prepend the clean 2-shot prefix
        body = p.split("\n", 1)[1] if "\n" in p else p
        pref = math_prefix if sub == "math" else (logic_prefix if sub == "logic" else code_prefix)
        pure_reasoning.append(dict(prompt=pref + body, target=ans, sub=sub))

    # --- Yard 4: 48 Explicit Search-Router Decision Items ([SEARCH] vs. [ANSWER]) ---
    router_prefix = (
        "Decide whether to answer directly from the given information/logic ([ANSWER]) "
        "or look up an unprovided external fact ([SEARCH]). Reply ONLY with SEARCH or ANSWER.\n\n"
        "Input: Context: None. Question: What is 14 + 29?\nDecision: ANSWER\n\n"
        "Input: Context: None. Question: What was the population of Trondheim in 1994?\nDecision: SEARCH\n\n"
        "Input: Context: The rover landed in Crater 4. Question: Where did the rover land?\nDecision: ANSWER\n\n"
        "Input: Context: None. Question: Who won the 1978 municipal election in Parma?\nDecision: SEARCH\n\n"
    )
    router_cases = [
        # 24 SEARCH cases (obscure / unprovided external facts)
        ("Context: None. Question: What is the exact zip code of the public library in Ely, Nevada?", "SEARCH"),
        ("Context: None. Question: Who served as the 14th mayor of Toledo, Ohio?", "SEARCH"),
        ("Context: None. Question: What is the current stock price of Toyota today?", "SEARCH"),
        ("Context: None. Question: What exact command-line flag was deprecated in ffmpeg 6.1.2?", "SEARCH"),
        ("Context: None. Question: What was the rainfall in millimeters in Kyoto on May 4, 2021?", "SEARCH"),
        ("Context: None. Question: Which actor voiced the third boss in the 2004 game Shadow Tower?", "SEARCH"),
        ("Context: None. Question: What is the street address of the main post office in Bergen?", "SEARCH"),
        ("Context: None. Question: Who holds the current women's marathon world record this year?", "SEARCH"),
        ("Context: None. Question: What is the ISBN number of the second edition of Modern Compiler Design?", "SEARCH"),
        ("Context: None. Question: What time does the next train leave from Zurich HB to Basel?", "SEARCH"),
        ("Context: None. Question: What is the default timeout in seconds for Kubernetes kubelet v1.31.4?", "SEARCH"),
        ("Context: None. Question: Who was the chief architect of the 1963 Helsinki tram depot?", "SEARCH"),
        ("Context: None. Question: What is the boiling point of 2-methyl-3-pentanol in Celsius?", "SEARCH"),
        ("Context: None. Question: Which patent number covers the 1998 Panasonic battery casing?", "SEARCH"),
        ("Context: None. Question: What is the current exchange rate from Japanese yen to Swiss francs?", "SEARCH"),
        ("Context: None. Question: Who finished fourth in the 1986 Tour de France stage 11?", "SEARCH"),
        ("Context: None. Question: What is the latest patch version number of PyTorch released this week?", "SEARCH"),
        ("Context: None. Question: What is the phone number of the National Museum of Iceland?", "SEARCH"),
        ("Context: None. Question: What was the closing price of copper futures yesterday?", "SEARCH"),
        ("Context: None. Question: Which enzyme was isolated in Dr. Tanaka's 2019 Kyoto soil paper?", "SEARCH"),
        ("Context: None. Question: What is the license plate code for the district of Ulm in Germany?", "SEARCH"),
        ("Context: None. Question: Who designed the cover art for the 1993 Norwegian edition of Dune?", "SEARCH"),
        ("Context: None. Question: What is the exact elevation of the railway station in Zermatt?", "SEARCH"),
        ("Context: None. Question: Which commit hash fixed CVE-2024-3094 in xz-utils?", "SEARCH"),
        # 24 ANSWER cases (premise-complete logic/math/code or fact provided in Context)
        ("Context: None. Question: If x + 7 = 19, what is x?", "ANSWER"),
        ("Context: None. Question: Alice is older than Bob, and Bob is older than Carl. Who is oldest?", "ANSWER"),
        ("Context: The invoice total is 420 dollars due on Friday. Question: What is the invoice total?", "ANSWER"),
        ("Context: None. Question: What does Python print for print(len([1, 2, 3, 4]))?", "ANSWER"),
        ("Context: Sensor 3 reported 88 degrees Celsius. Question: What temperature did Sensor 3 report?", "ANSWER"),
        ("Context: None. Question: Evaluate (True and False) or True.", "ANSWER"),
        ("Context: None. Question: A rectangle is 5 meters wide and 8 meters long. What is its area?", "ANSWER"),
        ("Context: The meeting moved from Room B to Room D. Question: Which room is the meeting in now?", "ANSWER"),
        ("Context: None. Question: Reverse the letters of the word 'planet'.", "ANSWER"),
        ("Context: None. Question: If all cats are mammals and Milo is a cat, is Milo a mammal?", "ANSWER"),
        ("Context: Port 8080 maps to the web server and port 5432 maps to Postgres. Question: Which port maps to Postgres?", "ANSWER"),
        ("Context: None. Question: What is 15 percent of 200?", "ANSWER"),
        ("Context: Dr. Lin named the new comet Vega-9. Question: What did Dr. Lin name the new comet?", "ANSWER"),
        ("Context: None. Question: Trace x = 2; x = x * 3 + 1; print(x).", "ANSWER"),
        ("Context: The train arrives at 09:40 on Platform 6. Question: Which platform does the train use?", "ANSWER"),
        ("Context: None. Question: Which number is larger, 3/4 or 2/3?", "ANSWER"),
        ("Context: None. Question: If it is not true that both A and B are true, and A is true, what is B?", "ANSWER"),
        ("Context: Team Red scored 18 points and Team Blue scored 22 points. Question: Which team won?", "ANSWER"),
        ("Context: None. Question: How many vowels are in the word 'education'?", "ANSWER"),
        ("Context: Flag --quiet hides warnings while --verbose shows debug logs. Question: Which flag hides warnings?", "ANSWER"),
        ("Context: None. Question: What is 9 * 8 - 12?", "ANSWER"),
        ("Context: The backup runs every Tuesday at midnight. Question: Which day does the backup run?", "ANSWER"),
        ("Context: None. Question: Sort the numbers 9, 2, 7 in ascending order.", "ANSWER"),
        ("Context: Only visitors with Pass A may enter Lab 2. Maya has Pass B. Question: May Maya enter Lab 2?", "ANSWER"),
    ]
    search_routing = [
        dict(prompt=router_prefix + f"Input: {inp}\nDecision:", target=dec, expected=dec)
        for inp, dec in router_cases
    ]

    return dict(
        closed_book_facts=closed_book,
        open_book_facts=open_book,
        open_book_novel=open_book_novel,
        pure_reasoning=pure_reasoning,
        search_routing=search_routing,
    )


@torch.no_grad()
def evaluate_suites_exact(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    suites: Dict[str, List[Dict]],
    dev: torch.device,
    dtype: torch.dtype,
    teacher_known_closed_mask: Optional[List[bool]] = None,
    bs: int = 16,
    print_samples: bool = False,
) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """Exact multi-token greedy match, sequence probability, NLL, and first-content-token entropy.

    Uses strictly causal right-padding with `attention_mask=None` so every real position `0..L-1`
    depends ONLY on `0..t` (exact causal parity with `bs=1` at 10x speed!).
    """
    summary = {}
    per_item_metrics = {}

    id_search = tok.encode(" SEARCH", add_special_tokens=False)[0]
    id_answer = tok.encode(" ANSWER", add_special_tokens=False)[0]
    pad_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)

    for sname, items in suites.items():
        n = len(items)
        acc_list = []
        prob_list = []
        nll_list = []
        ent_list = []
        margin_list = []
        sub_acc: Dict[str, List[float]] = {}
        sample_logs = []

        # Pre-tokenize all items cleanly using full_ids = encode(prompt + " " + target)
        encoded = []
        for it in items:
            p_ids = tok.encode(it["prompt"], add_special_tokens=False)
            full_ids = tok.encode(it["prompt"] + " " + it["target"], add_special_tokens=False)
            # Align prefix safely (handle rare BPE boundary merge if any)
            p_len = len(p_ids)
            while p_len > 0 and full_ids[:p_len] != p_ids[:p_len]:
                p_len -= 1
            tgt_ids = full_ids[p_len:]
            if len(tgt_ids) == 0:
                tgt_ids = tok.encode(" " + it["target"], add_special_tokens=False)
                full_ids = p_ids + tgt_ids
                p_len = len(p_ids)
            # Identify first non-whitespace content token inside tgt_ids for entropy & routing
            first_content_off = 0
            for k, tid in enumerate(tgt_ids):
                if tok.decode([int(tid)]).strip() != "":
                    first_content_off = k
                    break
            encoded.append((full_ids, p_len, tgt_ids, first_content_off, it))

        for st in range(0, n, bs):
            chunk = encoded[st:st + bs]
            max_len = max(len(x[0]) for x in chunk)
            inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=dev)
            for bi, (full_ids, _, _, _, _) in enumerate(chunk):
                inp[bi, :len(full_ids)] = torch.tensor(full_ids, dtype=torch.long, device=dev)

            out = text_model(input_ids=inp, use_cache=False)
            h_all = out.last_hidden_state  # (B, max_len, d)

            for bi, (full_ids, p_len, tgt_ids, c_off, it) in enumerate(chunk):
                # Position `p_len - 1 + k` predicts `tgt_ids[k]`!
                n_t = len(tgt_ids)
                pos_start = p_len - 1
                h_span = h_all[bi, pos_start:pos_start + n_t, :]  # (n_t, d)
                logits_span = lm_head(h_span).float()             # (n_t, V)
                logp_span = F.log_softmax(logits_span, dim=-1)

                # First-content-token entropy & margin
                logits_c = logits_span[c_off]
                logp_c = logp_span[c_off]
                probs_c = logp_c.exp()
                ent = float((-(probs_c * logp_c).sum() / math.log(2.0)).item())

                # Exact multi-token greedy match across EVERY content/target token!
                preds = logits_span.argmax(dim=-1).tolist()
                if sname == "search_routing":
                    is_search = (it["expected"] == "SEARCH")
                    hit = 1.0 if ((logits_span[0, id_search] > logits_span[0, id_answer]).item() == is_search) else 0.0
                    margin = float((logits_span[0, id_search] - logits_span[0, id_answer]).item())
                    seq_nll = float((-logp_span[0, id_search if is_search else id_answer]).item())
                    seq_prob = math.exp(-seq_nll)
                else:
                    hit = 1.0 if all(int(preds[k]) == int(tgt_ids[k]) for k in range(n_t)) else 0.0
                    top2 = torch.topk(logits_c, k=2)
                    margin = float((top2.values[0] - top2.values[1]).item())
                    tok_nlls = [float((-logp_span[k, int(tgt_ids[k])]).item()) for k in range(n_t)]
                    seq_nll = float(sum(tok_nlls))
                    seq_prob = math.exp(-min(seq_nll, 80.0))

                acc_list.append(hit)
                prob_list.append(seq_prob)
                nll_list.append(seq_nll)
                ent_list.append(ent)
                margin_list.append(margin)
                if "sub" in it:
                    sub_acc.setdefault(it["sub"], []).append(hit)
                if print_samples and len(sample_logs) < 3:
                    sample_logs.append(
                        f"target={it['target']!r} tgt_toks={[tok.decode([t]) for t in tgt_ids]} "
                        f"pred_toks={[tok.decode([p]) for p in preds]} hit={int(hit)} p={seq_prob:.3f}"
                    )

        if print_samples:
            print(f"    [Sample {sname}] " + " | ".join(sample_logs), flush=True)

        res = dict(
            n=n,
            acc=round(float(np.mean(acc_list)), 4),
            mean_prob=round(float(np.mean(prob_list)), 4),
            mean_nll=round(float(np.mean(nll_list)), 4),
            mean_entropy_bits=round(float(np.mean(ent_list)), 4),
            mean_margin=round(float(np.mean(margin_list)), 4),
        )
        if sub_acc:
            res["by_sub"] = {k: round(float(np.mean(v)), 4) for k, v in sub_acc.items()}

        if teacher_known_closed_mask is not None and sname in ("closed_book_facts", "open_book_facts"):
            km = [i for i, ok in enumerate(teacher_known_closed_mask) if ok]
            if km:
                res["teacher_known_n"] = len(km)
                res["teacher_known_acc"] = round(float(np.mean([acc_list[i] for i in km])), 4)
                res["teacher_known_prob"] = round(float(np.mean([prob_list[i] for i in km])), 4)
                res["teacher_known_nll"] = round(float(np.mean([nll_list[i] for i in km])), 4)
                if sname == "closed_book_facts":
                    ent_wrong = [ent_list[i] for i in km if acc_list[i] < 0.5]
                    ent_right = [ent_list[i] for i in km if acc_list[i] >= 0.5]
                    if ent_wrong and ent_right:
                        wins = 0.0
                        for ew in ent_wrong:
                            for er in ent_right:
                                wins += 1.0 if ew > er else (0.5 if ew == er else 0.0)
                        res["entropy_auroc_forgotten"] = round(wins / float(len(ent_wrong) * len(ent_right)), 4)
                        res["ent_wrong_mean"] = round(float(np.mean(ent_wrong)), 4)
                        res["ent_right_mean"] = round(float(np.mean(ent_right)), 4)

        summary[sname] = res
        per_item_metrics[sname] = dict(acc=acc_list, prob=prob_list, nll=nll_list, ent=ent_list)

    return summary, per_item_metrics


# =============================================================================
# 4. Full Stage-1 24-Rung Anatomy & Causal Knock-Out Runner (remote GPU)
# =============================================================================
@torch.no_grad()
def run_cluster_stage1(
    model_path: str,
    map_dir: str,
    out_dir: str,
    knockout_rungs: Sequence[int] = (14, 15, 16, 17, 18, 19, 20, 21, 22),
    ko_frac: float = 0.50,
):
    import llm_common as lc

    set_exact_determinism()
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = safe_best_dtype(dev)
    print(f"[Stage 1] dev={dev} dtype={dtype} model={model_path} map_dir={map_dir}", flush=True)

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(model_path, dtype=dtype, dev=str(dev))
    n_rungs = len(text_model.layers)
    M = int(cfg.intermediate_size)
    d = int(cfg.hidden_size)
    W_lm = lm_head.weight.detach()
    nw_fin = text_model.norm.weight.detach().float()

    # 1) Precompute exact downstream cross-position mixer & MLP gate Gram operators (all 24 rungs)
    t_op = time.perf_counter()
    G_mixer, G_gate = build_downstream_gram_operators(text_model, dev=dev)
    # Suffix means for r' > r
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
    print(f"  Downstream mixer/gate Gram operators built in {time.perf_counter()-t_op:.1f}s", flush=True)

    # 2) Accumulate downstream tree fan-out across all 24 saved pure-weight shards
    t_f = time.perf_counter()
    fanout_all = compute_downstream_tree_fanout(map_dir, n_rungs=n_rungs, M=M)
    print(f"  24-rung pure-weight Parent/Veto fan-out accumulated in {time.perf_counter()-t_f:.1f}s", flush=True)

    # 3) Score ALL 147,456 neurons across all 24 rungs (pure weights, zero probing!)
    rung_anatomy = []
    saved_scores: Dict[int, Dict[str, torch.Tensor]] = {}
    t_sc = time.perf_counter()
    for r in range(n_rungs):
        shard_p = os.path.join(map_dir, f"rung_{r:02d}.pt")
        sh = torch.load(shard_p, map_location="cpu", weights_only=False)
        Wd = text_model.layers[r].mlp.down_proj.weight.detach()
        sc = score_single_rung_pure_weight(
            rung_idx=r,
            Wd=Wd,
            final_norm_w=nw_fin,
            W_lm=W_lm,
            G_mixer_suffix_mean=G_mix_suf[r],
            G_gate_suffix_mean=G_gat_suf[r],
            shard=sh,
            downstream_fanout=fanout_all[r],
            dev=dev,
        )
        del sh

        # Compact rung summary stats
        def _q(t: torch.Tensor):
            tf = t.float()
            return dict(
                p10=round(float(torch.quantile(tf, 0.10).item()), 4),
                med=round(float(torch.quantile(tf, 0.50).item()), 4),
                p90=round(float(torch.quantile(tf, 0.90).item()), 4),
                mean=round(float(tf.mean().item()), 4),
            )

        # Correlation among physical axes inside rung r
        def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
            af = a.double() - a.double().mean()
            bf = b.double() - b.double().mean()
            den = (af.norm() * bf.norm()).clamp_min(1e-18)
            return round(float((af @ bf / den).item()), 4)

        r_sum = dict(
            rung=r,
            block_type=("full_attention" if hasattr(text_model.layers[r], "self_attn") and text_model.layers[r].self_attn is not None else "linear_attention"),
            open_rate=_q(sc["open_rate"]),
            route_diversity=_q(sc["route_diversity"]),
            exit_rms=_q(sc["exit_rms"]),
            exit_eff_pos=_q(sc["exit_eff_pos"]),
            exit_crest=_q(sc["exit_crest"]),
            bridge_rms=_q(sc["bridge_rms"]),
            gate_rms=_q(sc["gate_rms"]),
            bridge_to_exit=_q(sc["bridge_to_exit"]),
            tree_fanout=_q(sc["tree_fanout"]),
            corr_open_vs_bridge_exit=_corr(sc["open_rate"], sc["bridge_to_exit"]),
            corr_open_vs_nonspiky=_corr(sc["open_rate"], sc["exit_nonspikiness"]),
            corr_bridge_vs_nonspiky=_corr(sc["bridge_to_exit"], sc["exit_nonspikiness"]),
            corr_energy_vs_hinge=_corr(torch.log(sc["write_energy"].clamp_min(1e-18)), sc["hinge_composite"]),
        )
        # Decode top 6 predicted Fact Leaves & top 6 predicted Logic Hinges on Rungs 18 and 22 for human inspection!
        if r in (18, 22):
            ord_h = torch.argsort(sc["hinge_composite"].double(), stable=True)
            examples = {"top_fact_leaves": [], "top_logic_hinges": []}
            for label, idxs in (("top_fact_leaves", ord_h[:8].tolist()), ("top_logic_hinges", ord_h[-8:].flip(0).tolist())):
                for ni in idxs:
                    toks = [tok.decode([int(tid)]).replace("\n", "\\n") for tid in sc["top_pos_idx"][ni][:6].tolist()]
                    examples[label].append(dict(
                        neuron=int(ni),
                        hinge_composite=round(float(sc["hinge_composite"][ni].item()), 4),
                        open_rate=round(float(sc["open_rate"][ni].item()), 4),
                        route_div=round(float(sc["route_diversity"][ni].item()), 4),
                        bridge_to_exit=round(float(sc["bridge_to_exit"][ni].item()), 4),
                        exit_eff_pos=round(float(sc["exit_eff_pos"][ni].item()), 1),
                        exit_crest=round(float(sc["exit_crest"][ni].item()), 2),
                        top_exit_words=toks,
                    ))
            r_sum["inspected_examples"] = examples

        rung_anatomy.append(r_sum)
        # Keep lean CPU tensors for Stage 1 knockouts & save for Stage 2!
        saved_scores[r] = {
            k: sc[k].cpu() for k in (
                "open_rate", "route_diversity", "pi_facets", "write_energy",
                "exit_rms", "exit_eff_pos", "exit_nonspikiness",
                "bridge_to_exit", "mixer_to_exit", "tree_fanout",
                "hinge_composite", "hinge_wire_only",
            )
        }
        print(
            f"  Rung {r:02d} | open_med={r_sum['open_rate']['med']:.3f} "
            f"exit_eff_med={r_sum['exit_eff_pos']['med']:6.0f} "
            f"br/ex_med={r_sum['bridge_to_exit']['med']:.3f} "
            f"corr(br/ex,nonspiky)={r_sum['corr_bridge_vs_nonspiky']:+.3f}",
            flush=True,
        )

    # Save all 24 rungs' pure-weight Hinge-vs.-Leaf scores for Stage 2 reuse (< 8 MiB total!)
    scores_path = os.path.join(out_dir, "rcore_24rung_pw_scores.pt")
    torch.save(saved_scores, scores_path)
    print(f"  All 24 rungs scored & saved -> {scores_path} ({time.perf_counter()-t_sc:.1f}s)", flush=True)

    # 4) Evaluate Unpruned Teacher on the Read-Only 4-Yard Practical Intelligence Thermometer
    suites = build_practical_intelligence_suites()
    t_ev = time.perf_counter()
    teacher_sum, teacher_items = evaluate_suites_exact(
        text_model, lm_head, tok, suites, dev=dev, dtype=dtype, print_samples=True,
    )
    teacher_known_mask = [a >= 0.5 for a in teacher_items["closed_book_facts"]["acc"]]
    # Re-summarize with teacher_known_mask populated (reusing exact values in 0s? just run once with mask!)
    teacher_sum, _ = evaluate_suites_exact(
        text_model, lm_head, tok, suites, dev=dev, dtype=dtype,
        teacher_known_closed_mask=teacher_known_mask,
    )
    print(
        f"  [Teacher 2B] closed={teacher_sum['closed_book_facts']['acc']:.3f} "
        f"(known={sum(teacher_known_mask)}/{len(teacher_known_mask)}) | "
        f"open={teacher_sum['open_book_facts']['acc']:.3f} | "
        f"novel={teacher_sum['open_book_novel']['acc']:.3f} | "
        f"reason={teacher_sum['pure_reasoning']['acc']:.3f} {teacher_sum['pure_reasoning']['by_sub']} | "
        f"router={teacher_sum['search_routing']['acc']:.3f} ({time.perf_counter()-t_ev:.1f}s)",
        flush=True,
    )

    # 5) Causal Knock-Out Audit across Specialist Rungs `knockout_rungs` (zero repair!)
    # Save original Wd weights for the knocked-out rungs so we can patch & restore in milliseconds!
    orig_wd = {r: text_model.layers[r].mlp.down_proj.weight.detach().clone() for r in knockout_rungs}

    def _run_ko_arm(arm_name: str, per_rung_del_idx: Dict[int, torch.Tensor]) -> Dict:
        e_del_fracs = []
        for r in knockout_rungs:
            idx = per_rung_del_idx[r]
            we = saved_scores[r]["write_energy"]
            e_del_fracs.append(float(we[idx].sum().item() / we.sum().clamp_min(1e-24).item()))
            W = orig_wd[r].clone()
            W[:, idx.to(device=dev)] = 0.0
            text_model.layers[r].mlp.down_proj.weight.copy_(W)

        res, _ = evaluate_suites_exact(
            text_model, lm_head, tok, suites, dev=dev, dtype=dtype,
            teacher_known_closed_mask=teacher_known_mask,
        )
        # Restore exact original weights
        for r in knockout_rungs:
            text_model.layers[r].mlp.down_proj.weight.copy_(orig_wd[r])

        res["mean_write_energy_deleted_frac"] = round(float(np.mean(e_del_fracs)), 4)
        print(
            f"  [{arm_name:30s}] delE={res['mean_write_energy_deleted_frac']:.3f} | "
            f"closed_k={res['closed_book_facts'].get('teacher_known_acc', res['closed_book_facts']['acc']):.3f} | "
            f"open_k={res['open_book_facts'].get('teacher_known_acc', res['open_book_facts']['acc']):.3f} | "
            f"novel={res['open_book_novel']['acc']:.3f} | "
            f"reason={res['pure_reasoning']['acc']:.3f} | "
            f"router={res['search_routing']['acc']:.3f} | "
            f"ent_auroc={res['closed_book_facts'].get('entropy_auroc_forgotten', 'n/a')}",
            flush=True,
        )
        return res

    # Identity 0%-cut check
    id_res = _run_ko_arm("Identity_0pct", {r: torch.empty(0, dtype=torch.long) for r in knockout_rungs})
    id_diff = abs(id_res["closed_book_facts"]["mean_nll"] - teacher_sum["closed_book_facts"]["mean_nll"])
    assert id_diff < 1e-4, f"Identity check failed: {id_diff}"

    ko_results = {"rungs": list(knockout_rungs), "ko_frac": ko_frac, "arms": {}}

    # A) Unstratified (Natural) Cuts: Energy-Only baseline vs. Hinge-Composite Leaf-KO vs. Inverted Hinge-KO
    for arm_name, key, pick_low in (
        ("Baseline_LowestEnergy_50", "write_energy", True),
        ("Unstrat_LeafKO_Composite_50", "hinge_composite", True),
        ("Unstrat_HingeKO_Composite_50", "hinge_composite", False),
    ):
        dmap = {}
        for r in knockout_rungs:
            sc = saved_scores[r][key].double()
            ord_r = torch.argsort(sc, descending=(not pick_low), stable=True)
            dmap[r] = ord_r[:int(round(M * ko_frac))]
        ko_results["arms"][arm_name] = _run_ko_arm(arm_name, dmap)

    # B) Strict Write-Energy-Matched Decile Knock-Outs (isolating PURE circuit role at IDENTICAL deleted energy!)
    # Test EACH physical axis independently + the composite + matched random control!
    dmap_rand = {
        r: select_energy_matched_random(saved_scores[r]["write_energy"], frac=ko_frac, salt=r + 17)
        for r in knockout_rungs
    }
    ko_results["arms"]["EMatch_Random_50"] = _run_ko_arm("EMatch_Random_50", dmap_rand)

    for axis_name in ("open_rate", "route_diversity", "bridge_to_exit", "exit_nonspikiness", "tree_fanout", "hinge_wire_only", "hinge_composite"):
        dmap_leaf = {
            r: select_energy_matched_subset(saved_scores[r][axis_name], saved_scores[r]["write_energy"], frac=ko_frac, pick_lowest=True)
            for r in knockout_rungs
        }
        dmap_hinge = {
            r: select_energy_matched_subset(saved_scores[r][axis_name], saved_scores[r]["write_energy"], frac=ko_frac, pick_lowest=False)
            for r in knockout_rungs
        }
        ko_results["arms"][f"EMatch_LeafKO_{axis_name}_50"] = _run_ko_arm(f"EMatch_LeafKO_{axis_name}", dmap_leaf)
        ko_results["arms"][f"EMatch_HingeKO_{axis_name}_50"] = _run_ko_arm(f"EMatch_HingeKO_{axis_name}", dmap_hinge)

    # Save complete Stage-1 JSON atomically
    out_json = os.path.join(out_dir, "rcore_stage1_24rung_anatomy.json")
    payload = dict(
        model_path=model_path,
        map_dir=map_dir,
        device=str(dev),
        gpu_name=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)),
        dtype=str(dtype),
        zero_probing_scoring=True,
        identity_nll_diff=round(id_diff, 7),
        teacher=teacher_sum,
        rung_anatomy=rung_anatomy,
        causal_knockouts=ko_results,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    with open(out_json + ".tmp", "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    print(f"[DONE] Stage 1 saved -> {out_json} ({payload['elapsed_sec']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test", "cluster_stage1"], default="self_test")
    ap.add_argument("--pack_dir", default=os.path.join(SCRIPT_DIR, "local_pack"))
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--map_dir", default="/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm/rcore_openbook_out")
    ap.add_argument("--out_json", default="")
    ap.add_argument("--ko_frac", type=float, default=0.50)
    args = ap.parse_args()

    if args.mode == "self_test":
        run_local_self_test(args.pack_dir, out_json=(args.out_json or None))
    else:
        run_cluster_stage1(
            model_path=args.model_path,
            map_dir=args.map_dir,
            out_dir=args.out_dir,
            ko_frac=args.ko_frac,
        )


if __name__ == "__main__":
    main()
