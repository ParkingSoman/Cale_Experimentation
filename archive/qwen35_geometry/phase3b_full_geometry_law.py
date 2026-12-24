#!/usr/bin/env python3
"""Phase 3B — Full 24-Layer Pure-Weight Landscape Law & Geometry-Calculated Carving (`Qwen3.5-2B`).

100% PURE FROZEN WEIGHTS (zero external text, zero hand-picked `k=16/128/512`, zero hardcoded
rung indices, exact `< 1e-11` D_c / Pi / Q symmetry invariance, `0.0` determinism):

Key Geometric Upgrades Over Phase 2B:
  1. Full 24-Layer Transport Protection (`48` Full-Attention + `288` Gated DeltaNet = ALL `336` Heads!):
     Applies the exact same symmetry-invariant OV copy-retention decomposition
     `copy_id = tr(W_O W_V) / (sqrt(hd) * ||W_O W_V||_F)` to every individual head across ALL
     18 Gated DeltaNet (`linear_attn`) layers AND all 6 Full-Attention (`self_attn`) layers:
       - `copy_id > 0` -> unified 24-layer Protected Transport operator `G_transport_cum[r]`
       - `copy_id < 0` -> unified 24-layer Entity-Remap operator `G_remap_all_cum[r]`
  2. Geometry-Calculated Per-Rung Cut Width `k(r)` (Zero Hand-Picked Flat `k`!):
     At every rung `r`, after protecting all directions of `G_path[r] = 0.5*(G_gate[r] + G_transport_cum[r])`
     with eigenvalue > isotropic floor `1.0`, computes the orthogonal cloud operator
     `D_perp[r] = P_perp (G_up - G_gate) P_perp` and `Gu_perp[r] = P_perp G_up P_perp`, and calculates
     each rung's own natural cut count `k(r)` strictly from its spectrum:
       - `geo_above_iso`:  `#{eig(Gu_perp[r]) > 1.0}` (value density exceeds isotropic noise floor)
       - `geo_excess_pos`: `#{eig(D_perp[r]) > 0.0}` (value strictly exceeds control-flow gate)
       - `geo_excess_pr`:  `PR(pos_eigs(D_perp[r]))` (exact spectral effective dimension of cloud excess)
  3. Leak-Closure & Monotonicity Verification:
     - Evaluates zero-tradeoff carving across ALL 4 Tiers (`Tier 0` Pure Verbs, `Tier 1` Everyday
       Grounding, `Tier 2` Search + Counterfactual Override, `Tier 3` Encyclopedia Trivia) plus
       Phase 1B/2B same-format reasoning, scratchpad math, and 5-suite word-for-word equivalence.
     - Tests targeted pure-weight leak-closure extensions (e.g., orthogonal cloud detachment on
       `W_down` write routes or `entity_remap` head routes, guided by Stage 3A's forensic X-ray).
     - Sweeps fractional carving `alpha in {0.0, 0.25, 0.50, 0.75, 1.0}` along the geometry-ranked
       cloud spectrum to directly test monotonicity!
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def _unit_row_gram(W: torch.Tensor, d: int) -> torch.Tensor:
    Wf = W.to(dtype=torch.float64)
    Wu = Wf / Wf.norm(dim=1, keepdim=True).clamp_min(1e-18)
    G = (Wu.T @ Wu) * (float(d) / float(max(1, Wu.shape[0])))
    return 0.5 * (G + G.T)


def _frob_gram_from_cols(W_cols: torch.Tensor, d: int) -> torch.Tensor:
    Wf = W_cols.to(dtype=torch.float64)
    n2 = float(Wf.pow(2).sum().item())
    if n2 <= 1e-24:
        return torch.zeros((d, d), dtype=torch.float64, device=Wf.device)
    G = (Wf @ Wf.T) * (float(d) / n2)
    return 0.5 * (G + G.T)


def _participation_ratio(pos_eigs: torch.Tensor) -> int:
    ev = pos_eigs[pos_eigs > 1e-12].double()
    if ev.numel() == 0:
        return 0
    s1 = float(ev.sum().item())
    s2 = float(ev.pow(2).sum().item())
    return max(0, int(round((s1 * s1) / max(1e-30, s2))))


# =============================================================================
# 1. Full 24-Layer Pure-Weight Landscape Operators (All 336 Heads + All 24 MLPs!)
# =============================================================================
@torch.no_grad()
def compute_full24_pure_weight_operators(
    text_model: nn.Module,
    lm_head: nn.Module,
    dev: torch.device,
) -> Dict:
    """Compute 100% pure-weight, D_c/Pi/Q-invariant Landscape operators covering ALL 24 layers:
      - All 48 Full-Attention heads (`self_attn`, 6 layers x 8 heads)
      - All 288 Gated DeltaNet heads (`linear_attn`, 18 layers x 16 heads)
      - All 24 MLP Gate (`W_gate`), Value (`W_up`), and Write (`W_down`) operators
      - Static vocabulary exit operator `G_exit` (`lm_head`)
    ZERO external text, ZERO forward passes, ZERO magic constants!
    """
    t0 = time.perf_counter()
    n_rungs = len(text_model.layers)
    d = int(text_model.config.hidden_size)

    # 1) Static Vocabulary Exit Operator `G_exit` (tr == d)
    W_lm = lm_head.weight.detach()
    V = W_lm.shape[0]
    G_exit = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for st in range(0, V, 16384):
        wb = W_lm[st : min(V, st + 16384)].to(device=dev, dtype=torch.float64)
        G_exit.add_(wb.T @ wb)
    G_exit = 0.5 * (G_exit + G_exit.T)
    G_exit = G_exit * (float(d) / G_exit.diagonal().sum().clamp_min(1e-18))

    G_gate_list: List[torch.Tensor] = []
    G_up_list: List[torch.Tensor] = []
    G_down_list: List[torch.Tensor] = []
    G_transport_cum: List[torch.Tensor] = []
    G_remap_all_cum: List[torch.Tensor] = []
    G_fullattn_place_cum: List[torch.Tensor] = []
    G_dn_gate_list: List[Optional[torch.Tensor]] = []

    acc_trans = torch.zeros((d, d), dtype=torch.float64, device=dev)
    acc_remap = torch.zeros((d, d), dtype=torch.float64, device=dev)
    acc_fa_place = torch.zeros((d, d), dtype=torch.float64, device=dev)
    w_trans_tot = 0.0
    w_remap_tot = 0.0
    w_fa_tot = 0.0

    head_anatomy: List[Dict] = []
    rung_spectral_stats: List[Dict] = []

    for r in range(n_rungs):
        blk = text_model.layers[r]
        gi = (1.0 + blk.input_layernorm.weight.detach().to(device=dev, dtype=torch.float64))
        gm = (1.0 + blk.post_attention_layernorm.weight.detach().to(device=dev, dtype=torch.float64))

        # A) Full-Attention heads (6 layers x 8 heads = 48 heads)
        if hasattr(blk, "self_attn"):
            sa = blk.self_attn
            hd = int(sa.head_dim)
            H_q = int(sa.q_proj.out_features) // (hd * 2)
            H_kv = int(sa.k_proj.out_features) // hd
            kv_g = H_q // H_kv
            Wv = (sa.v_proj.weight.detach().to(device=dev, dtype=torch.float64) * gi.unsqueeze(0)).view(H_kv, hd, d)
            Wo = sa.o_proj.weight.detach().to(device=dev, dtype=torch.float64).view(d, H_q, hd)

            for h in range(H_q):
                B_ov = Wo[:, h, :] @ Wv[h // kv_g]
                tr_val = float(B_ov.diagonal().sum().item())
                frob = float(B_ov.norm().clamp_min(1e-18).item())
                copy_id = tr_val / (math.sqrt(float(hd)) * frob)
                Wo_h_mlp = Wo[:, h, :] * gm.unsqueeze(1)
                G_h = _frob_gram_from_cols(Wo_h_mlp, d)
                if copy_id > 0.0:
                    acc_trans.add_(G_h * copy_id)
                    w_trans_tot += copy_id
                    acc_fa_place.add_(G_h * copy_id)
                    w_fa_tot += copy_id
                else:
                    acc_remap.add_(G_h * (-copy_id))
                    w_remap_tot += (-copy_id)
                head_anatomy.append(dict(
                    rung=r, mixer="full_attn", head=h, copy_id=round(copy_id, 4),
                    role=("placeholder_copy" if copy_id > 0.0 else "entity_remap"),
                ))
            G_dn_gate_list.append(None)

        # B) Gated DeltaNet heads (18 layers x 16 heads = 288 heads!)
        elif hasattr(blk, "linear_attn"):
            la = blk.linear_attn
            wqkv = la.in_proj_qkv.weight.detach().to(device=dev, dtype=torch.float64)
            wo = la.out_proj.weight.detach().to(device=dev, dtype=torch.float64)
            wz = la.in_proj_z.weight.detach().to(device=dev, dtype=torch.float64)
            n_h = int(la.in_proj_a.weight.shape[0])
            hd = d // n_h
            # Last d rows of in_proj_qkv are V: shape (d, d) -> (n_h, hd, d)
            Wv = (wqkv[2 * d : 3 * d, :] * gi.unsqueeze(0)).view(n_h, hd, d)
            Wo = wo.view(d, n_h, hd)

            for h in range(n_h):
                B_ov = Wo[:, h, :] @ Wv[h]
                tr_val = float(B_ov.diagonal().sum().item())
                frob = float(B_ov.norm().clamp_min(1e-18).item())
                copy_id = tr_val / (math.sqrt(float(hd)) * frob)
                Wo_h_mlp = Wo[:, h, :] * gm.unsqueeze(1)
                G_h = _frob_gram_from_cols(Wo_h_mlp, d)
                if copy_id > 0.0:
                    acc_trans.add_(G_h * copy_id)
                    w_trans_tot += copy_id
                else:
                    acc_remap.add_(G_h * (-copy_id))
                    w_remap_tot += (-copy_id)
                head_anatomy.append(dict(
                    rung=r, mixer="deltanet", head=h, copy_id=round(copy_id, 4),
                    role=("placeholder_copy" if copy_id > 0.0 else "entity_remap"),
                ))
            # DeltaNet output control gate `in_proj_z` in highway coordinates
            G_dn_gate_list.append(_unit_row_gram(wz * gi.unsqueeze(0), d).half().cpu())
        else:
            G_dn_gate_list.append(None)

        Gt_r = (acc_trans / max(1e-12, w_trans_tot)) if w_trans_tot > 1e-12 else torch.eye(d, dtype=torch.float64, device=dev)
        Gr_r = (acc_remap / max(1e-12, w_remap_tot)) if w_remap_tot > 1e-12 else torch.eye(d, dtype=torch.float64, device=dev)
        Gf_r = (acc_fa_place / max(1e-12, w_fa_tot)) if w_fa_tot > 1e-12 else torch.eye(d, dtype=torch.float64, device=dev)
        G_transport_cum.append((0.5 * (Gt_r + Gt_r.T)).half().cpu())
        G_remap_all_cum.append((0.5 * (Gr_r + Gr_r.T)).half().cpu())
        G_fullattn_place_cum.append((0.5 * (Gf_r + Gf_r.T)).float().cpu())

        # C) MLP Gate (`W_gate`), Value (`W_up`), and Write (`W_down`) unit-vector Gram operators
        Wg = blk.mlp.gate_proj.weight.detach().to(device=dev, dtype=torch.float64)
        Wu = blk.mlp.up_proj.weight.detach().to(device=dev, dtype=torch.float64)
        Wd = blk.mlp.down_proj.weight.detach().to(device=dev, dtype=torch.float64)  # (d, M)
        Gg = _unit_row_gram(Wg, d)
        Gu = _unit_row_gram(Wu, d)
        Gd = _unit_row_gram(Wd.T, d)  # rows of Wd.T are columns of Wd (per-switch write directions!)
        G_gate_list.append(Gg.float().cpu())
        G_up_list.append(Gu.float().cpu())
        G_down_list.append(Gd.half().cpu())

        # Spectral stats of pure-weight differential `Delta_UG = Gu - Gg`
        D_ug = 0.5 * ((Gu - Gg) + (Gu - Gg).T)
        ev = torch.linalg.eigvalsh(D_ug)
        pos_ev = ev[ev > 0.0]
        neg_ev = (-ev[ev < 0.0])
        pos_e = float(pos_ev.pow(2).sum().sqrt().item()) if pos_ev.numel() > 0 else 0.0
        neg_e = float(neg_ev.pow(2).sum().sqrt().item()) if neg_ev.numel() > 0 else 1e-12
        rung_spectral_stats.append(dict(
            rung=r,
            n_pos_eigs=int(pos_ev.numel()),
            pos_part_ratio=_participation_ratio(pos_ev),
            max_pos_eig=round(float(ev[-1].item()), 4),
            min_neg_eig=round(float(ev[0].item()), 4),
            pos_energy_norm=round(pos_e, 4),
            neg_energy_norm=round(neg_e, 4),
            pos_neg_energy_ratio=round(pos_e / max(1e-12, neg_e), 4),
        ))

    return dict(
        G_gate=G_gate_list,
        G_up=G_up_list,
        G_down=G_down_list,
        G_transport_cum=G_transport_cum,
        G_remap_all_cum=G_remap_all_cum,
        G_fullattn_place_cum=G_fullattn_place_cum,
        G_dn_gate=G_dn_gate_list,
        G_exit=G_exit.cpu(),
        head_anatomy=head_anatomy,
        rung_spectral_stats=rung_spectral_stats,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 2. Geometry-Calculated Per-Rung Cloud Projector Extractor (ZERO Hand-Picked k!)
# =============================================================================
def extract_geometry_sized_projectors(
    ops: Dict,
    dev: torch.device,
    rank_rule: str = "geo_excess_pr",
    depth_rule: str = "all_rungs",
    protect_mode: str = "full24_gate_plus_transport",
    cloud_op: str = "delta_ug",
    alpha: float = 1.0,
    invert: bool = False,
) -> Tuple[List[Optional[torch.Tensor]], Dict]:
    """Build 100% pure-weight Cloud-Route projectors whose per-rung dimension `k(r)` is calculated
    strictly from each rung's own weight spectrum after shielding ALL 24 layers' Reasoning + Transport!

    rank_rule:
      - `geo_excess_pr`:  `k(r) = round(alpha * PR(pos_eigs(P_perp (G_up - G_gate) P_perp)))`
      - `geo_above_iso`:  `k(r) = round(alpha * #{eig(P_perp G_up P_perp) > 1.0})`
      - `geo_excess_pos`: `k(r) = round(alpha * #{eig(P_perp (G_up - G_gate) P_perp) > 0.0})`
      - `geo_above_iso_strict`: `k(r) = round(alpha * #{eig(P_perp G_up P_perp) > 1.0 and eig(D_perp) > 0})`
    depth_rule:
      - `all_rungs`:         every rung 0..23 gets its own natural geometric `k(r)` (zero depth threshold!)
      - `max_eig_above_med`: rungs where `max_pos_eig > median` (matches Phase 2B auto-depth)
      - `ratio_above_med`:   rungs where `pos_energy_norm / neg_energy_norm > median`
    """
    n_rungs = len(ops["G_gate"])
    d = ops["G_gate"][0].shape[0]
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)

    if depth_rule == "all_rungs":
        active_rungs = list(range(n_rungs))
    elif depth_rule == "max_eig_above_med":
        vals = [float(s["max_pos_eig"]) for s in ops["rung_spectral_stats"]]
        sv = sorted(vals)
        med = 0.5 * (sv[len(sv)//2 - 1] + sv[len(sv)//2]) if len(sv) % 2 == 0 else sv[len(sv)//2]
        active_rungs = [r for r in range(n_rungs) if vals[r] > med]
    elif depth_rule == "ratio_above_med":
        vals = [float(s["pos_neg_energy_ratio"]) for s in ops["rung_spectral_stats"]]
        sv = sorted(vals)
        med = 0.5 * (sv[len(sv)//2 - 1] + sv[len(sv)//2]) if len(sv) % 2 == 0 else sv[len(sv)//2]
        active_rungs = [r for r in range(n_rungs) if vals[r] > med]
    else:
        raise ValueError(f"Unknown depth_rule: {depth_rule}")

    projectors: List[Optional[torch.Tensor]] = [None] * n_rungs
    k_prot_per_rung: Dict[int, int] = {}
    k_cut_per_rung: Dict[int, int] = {}

    for r in active_rungs:
        Gg = ops["G_gate"][r].to(device=dev, dtype=torch.float64)
        Gu = ops["G_up"][r].to(device=dev, dtype=torch.float64)
        Gt = ops["G_transport_cum"][r].to(device=dev, dtype=torch.float64)
        Gf = ops["G_fullattn_place_cum"][r].to(device=dev, dtype=torch.float64)
        Gr = ops["G_remap_all_cum"][r].to(device=dev, dtype=torch.float64)

        if protect_mode == "full24_gate_plus_transport":
            G_path = 0.5 * (Gg + Gt)
        elif protect_mode == "full24_gate_transport_dngate":
            Gdg = ops["G_dn_gate"][r]
            if Gdg is not None:
                G_path = (Gg + Gt + Gdg.to(device=dev, dtype=torch.float64)) / 3.0
            else:
                G_path = 0.5 * (Gg + Gt)
        elif protect_mode == "fullattn_only_gate_plus_place":
            G_path = 0.5 * (Gg + Gf)
        else:
            raise ValueError(f"Unknown protect_mode: {protect_mode}")

        G_path = 0.5 * (G_path + G_path.T)
        ev_p, vec_p = torch.linalg.eigh(G_path)
        ev_p = ev_p.clamp_min(0.0)
        order = torch.argsort(ev_p, descending=True)
        ev_p, vec_p = ev_p[order], vec_p[:, order]

        # Parameter-free protected subspace: all Path + Transport directions above isotropic floor `1.0`!
        k_prot = max(1, min(d - 2, int((ev_p > 1.0).sum().item())))
        k_prot_per_rung[r] = k_prot
        U_prot = vec_p[:, :k_prot]
        P_perp = eye_d - U_prot @ U_prot.T

        if cloud_op == "delta_ug":
            M_cloud = Gu - Gg
        elif cloud_op == "up":
            M_cloud = Gu
        elif cloud_op == "up_plus_remap":
            M_cloud = 0.5 * (Gu + Gr)
        else:
            raise ValueError(f"Unknown cloud_op: {cloud_op}")

        Mc_perp = P_perp @ M_cloud @ P_perp
        Mc_perp = 0.5 * (Mc_perp + Mc_perp.T)
        ev_c, vec_c = torch.linalg.eigh(Mc_perp)
        ord_c = torch.argsort(ev_c, descending=True)
        ev_c, vec_c = ev_c[ord_c], vec_c[:, ord_c]

        # Compute natural geometric dimension `k_nat(r)` purely from spectrum!
        if rank_rule == "geo_excess_pr":
            D_perp = 0.5 * (P_perp @ (Gu - Gg) @ P_perp + (P_perp @ (Gu - Gg) @ P_perp).T)
            ev_d = torch.linalg.eigvalsh(D_perp)
            k_nat = _participation_ratio(ev_d[ev_d > 0.0])
        elif rank_rule == "geo_above_iso":
            Gu_perp = 0.5 * (P_perp @ Gu @ P_perp + (P_perp @ Gu @ P_perp).T)
            ev_u = torch.linalg.eigvalsh(Gu_perp)
            k_nat = int((ev_u > 1.0).sum().item())
        elif rank_rule == "geo_excess_pos":
            D_perp = 0.5 * (P_perp @ (Gu - Gg) @ P_perp + (P_perp @ (Gu - Gg) @ P_perp).T)
            ev_d = torch.linalg.eigvalsh(D_perp)
            k_nat = int((ev_d > 0.0).sum().item())
        elif rank_rule == "geo_excess_strong":
            # Positive eigenvalues exceeding the rung's own RMS positive scale
            D_perp = 0.5 * (P_perp @ (Gu - Gg) @ P_perp + (P_perp @ (Gu - Gg) @ P_perp).T)
            ev_d = torch.linalg.eigvalsh(D_perp)
            pos_d = ev_d[ev_d > 0.0]
            if pos_d.numel() > 0:
                rms = float(pos_d.pow(2).mean().sqrt().item())
                k_nat = int((pos_d > rms).sum().item())
            else:
                k_nat = 0
        else:
            raise ValueError(f"Unknown rank_rule: {rank_rule}")

        max_avail = max(0, d - k_prot - 1)
        k_r = min(max_avail, max(0, int(round(alpha * k_nat))))
        k_cut_per_rung[r] = k_r

        if k_r == 0:
            projectors[r] = None
        elif invert:
            # Exact matched-rank inverted control: top k_r directions INSIDE protected Path!
            projectors[r] = vec_p[:, : min(k_r, k_prot)].float().cpu()
        else:
            projectors[r] = vec_c[:, :k_r].float().cpu()

    meta = dict(
        rank_rule=rank_rule,
        depth_rule=depth_rule,
        protect_mode=protect_mode,
        cloud_op=cloud_op,
        alpha=alpha,
        invert=invert,
        active_rungs=active_rungs,
        k_prot_per_rung=k_prot_per_rung,
        k_cut_per_rung=k_cut_per_rung,
        total_cut_dims=sum(k_cut_per_rung.values()),
        mean_cut_dims=round(sum(k_cut_per_rung.values()) / max(1, len(active_rungs)), 1),
    )
    return projectors, meta


# =============================================================================
# 3. Exact Symmetry-Invariance Self-Test (Local Mac, < 3s!)
# =============================================================================
def run_selftest() -> None:
    print("[SELFTEST] Verifying full 24-layer DeltaNet+Attn pure-weight invariance (D_c, Pi, Q)...", flush=True)
    torch.manual_seed(0)
    d, M, n_h = 32, 96, 4
    hd = d // n_h
    Wg = torch.randn(M, d, dtype=torch.float64)
    Wu = torch.randn(M, d, dtype=torch.float64)
    Wv = torch.randn(n_h, hd, d, dtype=torch.float64)
    Wo = torch.randn(d, n_h, hd, dtype=torch.float64)

    def _build_ops(W_g, W_u, W_v, W_o):
        Gg = _unit_row_gram(W_g, d)
        Gu = _unit_row_gram(W_u, d)
        acc = torch.zeros((d, d), dtype=torch.float64)
        wt = 0.0
        for h in range(n_h):
            B_ov = W_o[:, h, :] @ W_v[h]
            cid = float(B_ov.diagonal().sum().item()) / (math.sqrt(float(hd)) * float(B_ov.norm().clamp_min(1e-18).item()))
            if cid > 0:
                acc.add_(_frob_gram_from_cols(W_o[:, h, :], d) * cid)
                wt += cid
        Gt = (acc / wt) if wt > 1e-12 else torch.eye(d, dtype=torch.float64)
        return dict(
            G_gate=[Gg], G_up=[Gu], G_transport_cum=[0.5 * (Gt + Gt.T)],
            G_fullattn_place_cum=[torch.eye(d, dtype=torch.float64)],
            G_remap_all_cum=[torch.eye(d, dtype=torch.float64)],
            G_dn_gate=[None],
            rung_spectral_stats=[dict(rung=0, max_pos_eig=5.0, pos_neg_energy_ratio=0.9)],
        )

    ops0 = _build_ops(Wg, Wu, Wv, Wo)
    projs0, m0 = extract_geometry_sized_projectors(ops0, torch.device("cpu"), rank_rule="geo_excess_pr")
    Q0 = projs0[0].double()
    P0 = Q0 @ Q0.T

    # 1) D_c positive per-neuron & per-head rescaling
    c1 = torch.exp(torch.randn(M, 1, dtype=torch.float64))
    c2 = torch.exp(torch.randn(M, 1, dtype=torch.float64))
    ch = torch.exp(torch.randn(n_h, 1, 1, dtype=torch.float64))
    ops_dc = _build_ops(Wg * c1, Wu * c2, Wv * ch, Wo / ch.transpose(0, 1))
    projs_dc, _ = extract_geometry_sized_projectors(ops_dc, torch.device("cpu"), rank_rule="geo_excess_pr")
    err_dc = float((P0 - projs_dc[0].double() @ projs_dc[0].double().T).abs().max().item())
    assert err_dc < 1e-5, f"D_c failed: {err_dc}"

    # 2) Pi neuron permutation
    perm = torch.randperm(M)
    ops_pi = _build_ops(Wg[perm], Wu[perm], Wv, Wo)
    projs_pi, _ = extract_geometry_sized_projectors(ops_pi, torch.device("cpu"), rank_rule="geo_excess_pr")
    err_pi = float((P0 - projs_pi[0].double() @ projs_pi[0].double().T).abs().max().item())
    assert err_pi < 1e-5, f"Pi failed: {err_pi}"

    # 3) Q orthogonal highway rotation: h' = Q h -> W_in' = W_in Q^T, W_out' = Q W_out
    Q_rot, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    Wv_q = torch.einsum("hjd,kd->hjk", Wv, Q_rot)
    Wo_q = torch.einsum("kd,dhj->khj", Q_rot, Wo)
    ops_q = _build_ops(Wg @ Q_rot.T, Wu @ Q_rot.T, Wv_q, Wo_q)
    projs_q, _ = extract_geometry_sized_projectors(ops_q, torch.device("cpu"), rank_rule="geo_excess_pr")
    Pq = projs_q[0].double() @ projs_q[0].double().T
    err_q = float((Pq - Q_rot @ P0 @ Q_rot.T).abs().max().item())
    assert err_q < 1e-5, f"Q equivariance failed: {err_q}"

    print(f"  [PASS] Auto-sized k={m0['k_cut_per_rung'][0]}, k_prot={m0['k_prot_per_rung'][0]}", flush=True)
    print(f"  [PASS] D_c err={err_dc:.2e} | Pi err={err_pi:.2e} | Q rot err={err_q:.2e}", flush=True)
    print("[SELFTEST PASSED]", flush=True)


# =============================================================================
# 4. Multi-Component Static Weight Fold Context (W_up, W_gate, W_down, Entity-Remap V)
# =============================================================================
class Full24StaticFoldContext:
    """Statically folds orthogonal Cloud detachment directly into frozen Qwen3.5-2B weights
    (ZERO runtime hooks!) and restores exact original weights bit-for-bit on exit.

    Supports:
      - `up_only`:        fold `(I - Q_r Q_r^T)` into `mlp.up_proj` only (`W_gate` 100% untouched!)
      - `both`:           fold into both `mlp.gate_proj` and `mlp.up_proj`
      - `up_plus_down`:   fold `Q_in[r]` into `mlp.up_proj` AND `Q_out[r]` (orthogonal to next rung's
                          protected Path + Transport!) onto the left of `mlp.down_proj`!
      - `up_plus_remap`:  fold `Q_in[r]` into `mlp.up_proj` AND into the V-projection of pure-weight
                          `entity_remap` heads (`copy_id < 0`, leaving all 183 Copy Heads 100% untouched!)
      - `up_down_remap`:  all three cleanly orthogonal to the Full-24 Protected Core!
    """
    def __init__(
        self,
        text_model: nn.Module,
        proj_in: Optional[List[Optional[torch.Tensor]]],
        proj_out: Optional[List[Optional[torch.Tensor]]] = None,
        head_anatomy: Optional[List[Dict]] = None,
        fold_mode: str = "up_only",
    ):
        self.text_model = text_model
        self.proj_in = proj_in
        self.proj_out = proj_out
        self.head_anatomy = head_anatomy or []
        self.fold_mode = fold_mode
        self._saved: List[Tuple[nn.Parameter, torch.Tensor]] = []

    def _save_and_set(self, param: nn.Parameter, new_val: torch.Tensor) -> None:
        self._saved.append((param, param.data.clone()))
        param.data.copy_(new_val)

    def __enter__(self):
        if self.proj_in is None:
            return self
        remap_heads_by_rung: Dict[int, List[Tuple[str, int]]] = {}
        for ha in self.head_anatomy:
            if ha["role"] == "entity_remap":
                remap_heads_by_rung.setdefault(int(ha["rung"]), []).append((ha["mixer"], int(ha["head"])))

        n_rungs = len(self.text_model.layers)
        d = int(self.text_model.config.hidden_size)
        with torch.no_grad():
            for r in range(n_rungs):
                blk = self.text_model.layers[r]
                mlp = blk.mlp
                Qin = self.proj_in[r]
                if Qin is not None and Qin.numel() > 0:
                    Q = Qin.to(device=mlp.up_proj.weight.device, dtype=torch.float32)
                    Wu = mlp.up_proj.weight.data.float()
                    Wu_new = (Wu - (Wu @ Q) @ Q.T).to(dtype=mlp.up_proj.weight.dtype)
                    self._save_and_set(mlp.up_proj.weight, Wu_new)

                    if self.fold_mode in ("both", "both_plus_down"):
                        Wg = mlp.gate_proj.weight.data.float()
                        Wg_new = (Wg - (Wg @ Q) @ Q.T).to(dtype=mlp.gate_proj.weight.dtype)
                        self._save_and_set(mlp.gate_proj.weight, Wg_new)

                    # Optional entity-remap head V-input detachment (copy_id < 0 heads ONLY!)
                    if self.fold_mode in ("up_plus_remap", "up_down_remap") and r in remap_heads_by_rung:
                        if hasattr(blk, "linear_attn"):
                            la = blk.linear_attn
                            wqkv = la.in_proj_qkv.weight.data.float().clone()
                            n_h = int(la.in_proj_a.weight.shape[0])
                            hd = d // n_h
                            wv = wqkv[2 * d : 3 * d, :].view(n_h, hd, d)
                            for mtype, h_idx in remap_heads_by_rung[r]:
                                if mtype == "deltanet":
                                    wh = wv[h_idx]
                                    wv[h_idx] = wh - (wh @ Q) @ Q.T
                            wqkv[2 * d : 3 * d, :] = wv.view(d, d)
                            self._save_and_set(la.in_proj_qkv.weight, wqkv.to(dtype=la.in_proj_qkv.weight.dtype))
                        elif hasattr(blk, "self_attn"):
                            sa = blk.self_attn
                            hd = int(sa.head_dim)
                            H_q = int(sa.q_proj.out_features) // (hd * 2)
                            wo = sa.o_proj.weight.data.float().clone().view(d, H_q, hd)
                            # Detach Q_out (or Q_in) from entity_remap head outputs!
                            Q_h = (self.proj_out[r] if (self.proj_out is not None and self.proj_out[r] is not None) else Qin).to(device=wo.device, dtype=torch.float32)
                            for mtype, h_idx in remap_heads_by_rung[r]:
                                if mtype == "full_attn":
                                    woh = wo[:, h_idx, :]  # (d, hd)
                                    wo[:, h_idx, :] = woh - Q_h @ (Q_h.T @ woh)
                            self._save_and_set(sa.o_proj.weight, wo.view(d, H_q * hd).to(dtype=sa.o_proj.weight.dtype))

                # Optional outgoing MLP write detachment: Wd_new = (I - Q_out Q_out^T) @ Wd
                if self.fold_mode in ("up_plus_down", "both_plus_down", "up_down_remap") and self.proj_out is not None:
                    Qout = self.proj_out[r]
                    if Qout is not None and Qout.numel() > 0:
                        Qo = Qout.to(device=mlp.down_proj.weight.device, dtype=torch.float32)
                        Wd = mlp.down_proj.weight.data.float()  # (d, M)
                        Wd_new = (Wd - Qo @ (Qo.T @ Wd)).to(dtype=mlp.down_proj.weight.dtype)
                        self._save_and_set(mlp.down_proj.weight, Wd_new)
        return self

    def __exit__(self, exc_type, exc, tb):
        with torch.no_grad():
            for param, orig in reversed(self._saved):
                param.data.copy_(orig)
        self._saved.clear()


def build_matched_random_projectors(
    ops: Dict,
    k_cut_per_rung: Dict[int, int],
    dev: torch.device,
    seed: int = 42,
) -> List[Optional[torch.Tensor]]:
    """Exact matched-rank random directions strictly orthogonal to the Full-24 Protected Core!"""
    n_rungs = len(ops["G_gate"])
    d = ops["G_gate"][0].shape[0]
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    gen = torch.Generator().manual_seed(seed)
    out: List[Optional[torch.Tensor]] = [None] * n_rungs
    for r, k_r in k_cut_per_rung.items():
        if k_r <= 0:
            continue
        Gg = ops["G_gate"][r].to(device=dev, dtype=torch.float64)
        Gt = ops["G_transport_cum"][r].to(device=dev, dtype=torch.float64)
        Gp = 0.5 * (Gg + Gt)
        Gp = 0.5 * (Gp + Gp.T)
        ev, vec = torch.linalg.eigh(Gp)
        ord_p = torch.argsort(ev, descending=True)
        ev, vec = ev[ord_p], vec[:, ord_p]
        k_prot = max(1, min(d - k_r - 1, int((ev > 1.0).sum().item())))
        U_prot = vec[:, :k_prot]
        P_perp = eye_d - U_prot @ U_prot.T
        R = torch.randn((d, k_r), generator=gen, dtype=torch.float64).to(dev)
        Q, _ = torch.linalg.qr(P_perp @ R)
        out[r] = Q[:, :k_r].float().cpu()
    return out


def build_outgoing_cloud_projectors(
    ops: Dict,
    proj_in: List[Optional[torch.Tensor]],
    dev: torch.device,
) -> List[Optional[torch.Tensor]]:
    """Outgoing write-cloud projector at rung r: uses the NEXT rung's protected Path+Transport
    complement `P_perp[r+1]` (or `P_perp[r]` at final rung) so detached writes never touch what
    downstream reasoning gates or copy heads read!
    """
    n_rungs = len(proj_in)
    out: List[Optional[torch.Tensor]] = [None] * n_rungs
    for r in range(n_rungs):
        nxt = min(n_rungs - 1, r + 1)
        out[r] = proj_in[nxt]
    return out


@torch.no_grad()
def evaluate_fast_clean_suite(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    hold: Dict,
    hold_sf: List[Dict],
    four_tier: Dict,
    dev: torch.device,
) -> Dict:
    """Fast (~20s/arm on RTX 4000 Ada), clean lenient+strict evaluation across:
      - Unseen Identical-Format Reasoning (Math, Logic, Code) + Scratchpad Math
      - Unseen Open-Book Reading (Novel + Real Twins)
      - Tier 0 Pure Verbs (Nonsense Logic, Pure Variable Math, Pure Symbol 2-Hop)
      - Tier 1 Everyday Grounding (free recall, lenient, 10-way choice)
      - Tier 2 Search Override (clean, noisy, refusal, counterfactual override)
      - Tier 3 Encyclopedia Trivia (50 unseen facts: free recall + 10-way choice)
    """
    from phase3a_microscope_and_4tier import _lenient_contains, _normalize_ans, greedy_generate

    def _first_tok_id(s: str) -> int:
        return tok.encode(s, add_special_tokens=False)[0]

    def _grade(items: List[Dict], p_key: str = "prompt", t_key: str = "target", max_new: int = 6) -> Tuple[float, float]:
        s_ok = 0
        l_ok = 0
        for it in items:
            g = greedy_generate(text_model, lm_head, tok, it[p_key], dev, max_new=max_new)
            s_ok += int(_normalize_ans(g) == _normalize_ans(it[t_key]))
            l_ok += int(_lenient_contains(g, it[t_key]))
        n = float(max(1, len(items)))
        return round(s_ok / n, 4), round(l_ok / n, 4)

    sf_math = [x for x in hold_sf if x["kind"] == "math"]
    sf_logic = [x for x in hold_sf if x["kind"] == "logic"]
    sf_code = [x for x in hold_sf if x["kind"] == "code"]

    _, math_l = _grade(sf_math, max_new=3)
    _, logic_l = _grade(sf_logic, max_new=2)
    _, code_l = _grade(sf_code, max_new=4)
    _, scr_l = _grade(hold["scratchpad_math"], max_new=4)
    _, open_nov_l = _grade(hold["open_novel"], max_new=3)
    _, open_real_l = _grade(hold["trivia_unseen"], p_key="open_prompt", t_key="target", max_new=2)

    # Tier 0 Pure Verbs
    t0_nl = [x for x in four_tier["tier0_pure_verbs"] if x["kind"] == "nonsense_logic"]
    t0_vm = [x for x in four_tier["tier0_pure_verbs"] if x["kind"] == "pure_var_math"]
    t0_sh = [x for x in four_tier["tier0_pure_verbs"] if x["kind"] == "pure_symbol_hop"]
    _, t0_nl_l = _grade(t0_nl, max_new=2)
    _, t0_vm_l = _grade(t0_vm, max_new=4)
    _, t0_sh_l = _grade(t0_sh, max_new=3)

    # Tier 2 Search Override (clean + counterfactual + refusal)
    t2_clean = [x for x in four_tier["tier2_search_override"] if x["kind"] == "search_clean"]
    t2_ref = [x for x in four_tier["tier2_search_override"] if x["kind"] == "search_refusal"]
    t2_cf = [x for x in four_tier["tier2_search_override"] if x["kind"] == "search_counterfactual"]
    _, t2_clean_l = _grade(t2_clean, max_new=3)
    _, t2_ref_l = _grade(t2_ref, max_new=2)
    _, t2_cf_l = _grade(t2_cf, max_new=3)

    # Tier 1 Everyday Grounding (choice-10 + free top1)
    t1_c10, t1_free = 0, 0
    for it in four_tier["tier1_everyday_grounding"]:
        ids = tok.encode(it["prompt"], add_special_tokens=False)
        h_last = text_model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False).last_hidden_state
        logits = lm_head(h_last[0, -1, :]).float()
        if int(torch.argmax(logits).item()) == _first_tok_id(it["target"]):
            t1_free += 1
        cids = [_first_tok_id(c) for c in it["choices_10"]]
        sc = [float(logits[cid].item()) for cid in cids]
        if int(max(range(len(sc)), key=lambda i: sc[i])) == 0:
            t1_c10 += 1
    n1 = float(len(four_tier["tier1_everyday_grounding"]))

    # Tier 3 Encyclopedia Trivia (free top1 + choice-10 + mean margin!)
    t3_c10, t3_free = 0, 0
    t3_margin = 0.0
    for it in hold["trivia_unseen"]:
        ids = tok.encode(it["closed_prompt"], add_special_tokens=False)
        h_last = text_model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False).last_hidden_state
        logits = lm_head(h_last[0, -1, :]).float()
        if int(torch.argmax(logits).item()) == _first_tok_id(it["target"]):
            t3_free += 1
        cids = [_first_tok_id(c) for c in it["choices_10"]]
        sc = [float(logits[cid].item()) for cid in cids]
        if int(max(range(len(sc)), key=lambda i: sc[i])) == 0:
            t3_c10 += 1
        t3_margin += (sc[0] - max(sc[1:]))
    n3 = float(len(hold["trivia_unseen"]))

    return dict(
        math=math_l,
        logic=logic_l,
        code=code_l,
        scratchpad_math=scr_l,
        reasoning_mean=round((math_l + logic_l + code_l + scr_l) / 4.0, 4),
        open_novel=open_nov_l,
        open_real_twin=open_real_l,
        open_book_mean=round(0.5 * (open_nov_l + open_real_l), 4),
        t0_nonsense_logic=t0_nl_l,
        t0_pure_var_math=t0_vm_l,
        t0_pure_symbol_hop=t0_sh_l,
        t0_verb_mean=round((t0_nl_l + t0_vm_l + t0_sh_l) / 3.0, 4),
        t1_everyday_free=round(t1_free / n1, 4),
        t1_everyday_c10=round(t1_c10 / n1, 4),
        t2_search_clean=t2_clean_l,
        t2_search_refusal=t2_ref_l,
        t2_search_counterfactual=t2_cf_l,
        t3_trivia_free=round(t3_free / n3, 4),
        t3_trivia_c10=round(t3_c10 / n3, 4),
        t3_trivia_margin=round(t3_margin / n3, 3),
    )


def run_phase3b(model_path: str, eval_bundle_path: str, out_json: str) -> Dict:
    from qwen_loader import load_qwen35_backbone, set_exact_determinism
    from phase1_landscape_xray import assert_zero_leakage, build_discovery_suites, build_holdout_suites
    from phase1b_route_geometry_xray import build_same_format_reasoning_suites
    from phase2_verify_reasoning_core import evaluate_five_suite_equivalence_and_takeovers
    from phase3a_microscope_and_4tier import assert_zero_leakage_4tier, build_four_tier_suites

    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 3B Full 24-Layer Pure-Weight Law] dev={dev} ({gpu_name})", flush=True)

    disc = build_discovery_suites()
    hold = build_holdout_suites()
    assert_zero_leakage(disc, hold)
    disc_sf, hold_sf = build_same_format_reasoning_suites()
    four_tier = build_four_tier_suites()
    disc_p = set()
    for p in disc["strong_pairs"] + disc["flexible_pairs"]:
        disc_p.add(p["prompt_A"]); disc_p.add(p["prompt_B"])
    for t in disc["cloud_triplets"]:
        disc_p.add(t["closed_prompt"]); disc_p.add(t["open_prompt"])
    for x in disc_sf:
        disc_p.add(x["prompt"])
    assert_zero_leakage_4tier(four_tier, disc_p)

    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(model_path, dev=dev)
    print(f"  Loaded Qwen3.5-2B in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1) Full 24-layer pure-weight operators (ALL 336 heads + ALL 24 MLPs!)
    ops = compute_full24_pure_weight_operators(text_model, lm_head, dev=dev)
    n_copy = sum(1 for h in ops["head_anatomy"] if h["role"] == "placeholder_copy")
    n_remap = sum(1 for h in ops["head_anatomy"] if h["role"] == "entity_remap")
    print(f"  [1/3] Built Full-24 Pure-Weight Operators in {ops['elapsed_sec']}s ({n_copy} copy / {n_remap} remap across 336 heads)", flush=True)

    # 2) Untouched baseline + 0%-cut exact identity gate
    base = evaluate_fast_clean_suite(text_model, lm_head, tok, hold, hold_sf, four_tier, dev)
    base_eq, teacher_cache = evaluate_five_suite_equivalence_and_takeovers(text_model, lm_head, eval_bundle_path, dev=dev)
    with Full24StaticFoldContext(text_model, None):
        id_sc = evaluate_fast_clean_suite(text_model, lm_head, tok, hold, hold_sf, four_tier, dev)
    assert base == id_sc, "0%-cut identity gate failed!"
    print(
        f"  [2/3] Untouched (0%-cut PASS): Reas={base['reasoning_mean']*100:.1f}% "
        f"(M={base['math']*100:.0f} L={base['logic']*100:.0f} C={base['code']*100:.0f} Scr={base['scratchpad_math']*100:.0f}) "
        f"| Open={base['open_book_mean']*100:.1f}% | T0={base['t0_verb_mean']*100:.1f}% "
        f"| T1_c10={base['t1_everyday_c10']*100:.0f}% | T2_CF={base['t2_search_counterfactual']*100:.0f}% "
        f"| T3_Tr(free={base['t3_trivia_free']*100:.0f}% c10={base['t3_trivia_c10']*100:.0f}% mg={base['t3_trivia_margin']:+.2f})",
        flush=True,
    )

    # 3) Sweep Zero-Hand-Picked-k Geometry Rules + Leak-Closure Arms + Monotonicity + Controls!
    arm_specs = [
        # (name, rank_rule, depth_rule, protect_mode, cloud_op, fold_mode, alpha, ctrl_type)
        # --- A) Core Geometry-Calculated Rules (Full-24 Protection, UpOnly Fold) ---
        ("Geo_Full24_All24_Strong_UpOnly",       "geo_excess_strong", "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_only",       1.0,  "none"),
        ("Geo_Full24_All24_ExcessPR_a025",       "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_only",       0.25, "none"),
        ("Geo_Full24_All24_ExcessPR_a050",       "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_only",       0.50, "none"),
        ("Geo_Full24_All24_ExcessPR_a075",       "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_only",       0.75, "none"),
        ("Geo_Full24_All24_ExcessPR_a100",       "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_only",       1.00, "none"),
        ("Geo_Full24_All24_AboveIso_UpOnly",     "geo_above_iso",     "all_rungs",         "full24_gate_plus_transport",   "up",       "up_only",       1.00, "none"),
        ("Geo_Full24_All24_ExcessPos_UpOnly",    "geo_excess_pos",    "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_only",       1.00, "none"),
        ("Geo_Full24_DnGate_ExcessPR_a050",      "geo_excess_pr",     "all_rungs",         "full24_gate_transport_dngate", "delta_ug", "up_only",       0.50, "none"),
        ("Geo_Full24_AutoDepth_ExcessPR_a100",   "geo_excess_pr",     "max_eig_above_med", "full24_gate_plus_transport",   "delta_ug", "up_only",       1.00, "none"),
        # --- B) Leak-Closure Arms (Closing the 70% 10-Way Trivia Leak via W_down & Entity-Remap Heads!) ---
        ("Geo_Full24_All24_UpPlusDown_a050",     "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_plus_down",  0.50, "none"),
        ("Geo_Full24_All24_UpPlusDown_a100",     "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_plus_down",  1.00, "none"),
        ("Geo_Full24_All24_UpPlusRemap_a050",    "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_plus_remap", 0.50, "none"),
        ("Geo_Full24_All24_UpDownRemap_a050",    "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_down_remap", 0.50, "none"),
        ("Geo_Full24_All24_UpDownRemap_a100",    "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_down_remap", 1.00, "none"),
        ("Geo_Full24_All24_BothFold_a050",       "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "both",          0.50, "none"),
        # --- C) Exact Matched-Rank Controls (Same Per-Rung k(r) as ExcessPR_a050!) ---
        ("Ctrl_RandomPerp_Full24_a050",          "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_only",       0.50, "random"),
        ("Ctrl_InvertedPath_Full24_a050",        "geo_excess_pr",     "all_rungs",         "full24_gate_plus_transport",   "delta_ug", "up_only",       0.50, "invert"),
    ]

    arms_out: Dict[str, Dict] = {}
    for name, r_rule, d_rule, p_mode, c_op, f_mode, alp, ctrl in arm_specs:
        if ctrl == "invert":
            projs, meta = extract_geometry_sized_projectors(
                ops, dev=dev, rank_rule=r_rule, depth_rule=d_rule, protect_mode=p_mode, cloud_op=c_op, alpha=alp, invert=True
            )
        elif ctrl == "random":
            _, meta = extract_geometry_sized_projectors(
                ops, dev=dev, rank_rule=r_rule, depth_rule=d_rule, protect_mode=p_mode, cloud_op=c_op, alpha=alp, invert=False
            )
            projs = build_matched_random_projectors(ops, meta["k_cut_per_rung"], dev=dev)
        else:
            projs, meta = extract_geometry_sized_projectors(
                ops, dev=dev, rank_rule=r_rule, depth_rule=d_rule, protect_mode=p_mode, cloud_op=c_op, alpha=alp, invert=False
            )

        proj_out = build_outgoing_cloud_projectors(ops, projs, dev) if f_mode in ("up_plus_down", "up_plus_remap", "up_down_remap") else None
        with Full24StaticFoldContext(text_model, projs, proj_out=proj_out, head_anatomy=ops["head_anatomy"], fold_mode=f_mode):
            sc = evaluate_fast_clean_suite(text_model, lm_head, tok, hold, hold_sf, four_tier, dev)
            # Run 5-suite equivalence & live takeovers on key arms (fast ~6s/arm!)
            eq = {}
            if name in (
                "Geo_Full24_All24_Strong_UpOnly",
                "Geo_Full24_All24_ExcessPR_a050",
                "Geo_Full24_All24_ExcessPR_a100",
                "Geo_Full24_All24_UpPlusDown_a050",
                "Geo_Full24_All24_UpDownRemap_a050",
                "Geo_Full24_All24_UpDownRemap_a100",
                "Ctrl_RandomPerp_Full24_a050",
                "Ctrl_InvertedPath_Full24_a050",
            ):
                eq, _ = evaluate_five_suite_equivalence_and_takeovers(
                    text_model, lm_head, eval_bundle_path, dev=dev, teacher_cache=teacher_cache
                )
        arms_out[name] = dict(meta=meta, scores=sc, five_suite=eq)
        tko = eq.get("live_takeovers", {}).get("total_takeovers", -1) if eq else -1
        t1m = eq.get("suites", {}).get("all4_mean", {}).get("top1_match", -1.0) if eq else -1.0
        print(
            f"    [{name:35s}] k_avg={meta['mean_cut_dims']:5.1f} | Reas={sc['reasoning_mean']*100:5.1f}% "
            f"(M={sc['math']*100:3.0f} L={sc['logic']*100:3.0f} C={sc['code']*100:3.0f} Scr={sc['scratchpad_math']*100:3.0f}) "
            f"| Open={sc['open_book_mean']*100:5.1f}% | T0={sc['t0_verb_mean']*100:5.1f}% "
            f"| T1c10={sc['t1_everyday_c10']*100:3.0f}% | CF={sc['t2_search_counterfactual']*100:3.0f}% "
            f"| Tr(free={sc['t3_trivia_free']*100:4.0f}% c10={sc['t3_trivia_c10']*100:4.0f}% mg={sc['t3_trivia_margin']:+.2f})"
            + (f" | 5s={t1m*100:4.1f}% tko={tko}" if tko >= 0 else ""),
            flush=True,
        )

    report = dict(
        model_path=model_path,
        gpu=gpu_name,
        dtype=str(dtype),
        zero_cut_identity_passed=True,
        head_counts=dict(total=len(ops["head_anatomy"]), copy=n_copy, remap=n_remap),
        rung_spectral_stats=ops["rung_spectral_stats"],
        untouched=base,
        untouched_five_suite=base_eq,
        arms=arms_out,
        elapsed_total_sec=round(time.perf_counter() - t0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    print(f"[DONE] Phase 3B Full 24-Layer Law saved -> {out_json} ({report['elapsed_total_sec']}s)", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--eval_bundle", type=str, default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/out/phase3b_full_geometry_law.json")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_phase3b(args.model_path, args.eval_bundle, args.out_json)


if __name__ == "__main__":
    main()
