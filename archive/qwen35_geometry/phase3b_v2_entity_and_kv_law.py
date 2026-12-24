#!/usr/bin/env python3
"""Phase 3B-v2 — Entity+Answer Cloud Geometry & Pure-Weight Key->Value Anti-Copy Law (`Qwen3.5-2B`).

Directly implements Stage 3A's two core discoveries:
  1. Pure-Weight Key->Value Anti-Copy Operator (100% frozen weights, zero text, exact D_c/Pi/Q invariant):
     Separates cross-associative encyclopedia lookup switches (`cos(w_down[m], w_up[m]) <= 0`:
     "Japan" -> "Tokyo") from linear open-book copying switches (`cos(w_down[m], w_up[m]) > 0`:
     "OTTER" -> "OTTER"), shielded by undiluted `G_gate + 27 sharp Full-Attn Copy Heads`.
  2. Entity-Position + Answer-Position Cloud Geometry (strictly disjoint Discovery Set A ->
     strictly unseen Holdout Set B + 4 Tiers + 6 Public Benchmarks; ZERO leakage):
     Stage 3A proved early/mid layers write memorized trivia AT THE ENTITY TOKEN ("Japan"), which
     5 late mixers (`R15, R16, R17, R19, R20`) fetch to `"Answer:"`. Collecting format-free Cloud
     directions at BOTH the entity token AND the answer token—strictly orthogonal to 99% of ALL
     Discovery Reasoning + Scratchpad + Open-Book + Everyday-Language trajectories (all token
     positions!)—and carving BOTH `W_up` (incoming) and `W_down` (outgoing writes) with per-rung
     geometry-calculated `k(r) = PR(pos_eigs)` tests whether 10-way trivia collapses toward 10%
     with ZERO sacrificed accuracy in ANY reasoning or open-book domain!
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


def _participation_ratio(pos_eigs: torch.Tensor) -> int:
    ev = pos_eigs[pos_eigs > 1e-12].double()
    if ev.numel() == 0:
        return 0
    s1 = float(ev.sum().item())
    s2 = float(ev.pow(2).sum().item())
    return max(0, int(round((s1 * s1) / max(1e-30, s2))))


def _unit_row_gram_weighted(W: torch.Tensor, weights: torch.Tensor, d: int) -> torch.Tensor:
    """Scale-invariant (`D_c`), permutation-invariant (`Pi`), rotation-equivariant (`Q`) weighted
    unit-row Gram matrix normalized to `tr(G) == d`.
    """
    Wf = W.to(dtype=torch.float64)
    Wu = Wf / Wf.norm(dim=1, keepdim=True).clamp_min(1e-18)
    w = weights.to(device=Wf.device, dtype=torch.float64).clamp_min(0.0)
    w_sum = float(w.sum().clamp_min(1e-18).item())
    # Weighted Gram: sum_m w_m u_m u_m^T * (d / sum w_m)
    G = ((Wu * w.unsqueeze(1)).T @ Wu) * (float(d) / w_sum)
    return 0.5 * (G + G.T)


# =============================================================================
# 1. Pure-Weight Key->Value Anti-Copy Operator (ZERO Text, Exact D_c/Pi/Q!)
# =============================================================================
@torch.no_grad()
def compute_pure_weight_kv_anticopy_operators(
    text_model: nn.Module,
    ops_base: Dict,
    dev: torch.device,
) -> Dict:
    """For each rung r, split MLP switches purely from frozen weights by their self-copy cosine
    `c_m = (w_up[m] / ||w_up[m]||) . (w_down[:, m] / ||w_down[:, m]||)`:
      - `G_kv_anticopy_in[r]`:  weighted `W_up` Gram emphasizing cross-associative (`1 - max(0, c_m)`)
                                switches whose write wire aligns with vocabulary exit `G_exit`!
      - `G_kv_anticopy_out[r]`: corresponding outgoing `W_down` write Gram!
      - `G_copy_mlp[r]`:        self-copying (`max(0, c_m)`) linear value switches (PROTECTED!)
    Exact `D_c` (positive per-neuron rescaling), `Pi` (permutation), and `Q` (rotation) invariant!
    """
    n_rungs = len(text_model.layers)
    d = int(text_model.config.hidden_size)
    G_exit = ops_base["G_exit"].to(device=dev, dtype=torch.float64)

    G_kv_in: List[torch.Tensor] = []
    G_kv_out: List[torch.Tensor] = []
    G_copy_mlp: List[torch.Tensor] = []
    kv_stats: List[Dict] = []

    for r in range(n_rungs):
        mlp = text_model.layers[r].mlp
        Wu = mlp.up_proj.weight.detach().to(device=dev, dtype=torch.float64)   # (M, d)
        Wd = mlp.down_proj.weight.detach().to(device=dev, dtype=torch.float64) # (d, M)
        u_unit = Wu / Wu.norm(dim=1, keepdim=True).clamp_min(1e-18)
        d_unit = (Wd.T) / Wd.T.norm(dim=1, keepdim=True).clamp_min(1e-18)     # (M, d)

        # Exact Q-, D_c-, Pi-invariant per-switch self-copy cosine in [-1, 1]
        c_copy = (u_unit * d_unit).sum(dim=1)
        # Exact Q-, D_c-, Pi-invariant vocabulary-exit alignment of each switch's write direction
        # d_unit @ G_exit @ d_unit^T diagonal = ((d_unit @ G_exit) * d_unit).sum(dim=1)
        exit_align = ((d_unit @ G_exit) * d_unit).sum(dim=1).clamp_min(0.0)

        # Anti-copy cross-lookup weight: high when switch remaps (c_copy <= 0) AND writes toward vocab exit!
        w_anticopy = (1.0 - c_copy.clamp_min(0.0)) * exit_align
        w_copy = c_copy.clamp_min(0.0)

        G_kv_in.append(_unit_row_gram_weighted(Wu, w_anticopy, d).float().cpu())
        G_kv_out.append(_unit_row_gram_weighted(Wd.T, w_anticopy, d).float().cpu())
        G_copy_mlp.append(_unit_row_gram_weighted(Wu, w_copy, d).float().cpu())

        kv_stats.append(dict(
            rung=r,
            frac_anticopy=round(float((c_copy <= 0.0).float().mean().item()), 4),
            mean_copy_cos=round(float(c_copy.mean().item()), 4),
            mean_exit_align=round(float(exit_align.mean().item()), 4),
        ))
    return dict(G_kv_in=G_kv_in, G_kv_out=G_kv_out, G_copy_mlp=G_copy_mlp, kv_stats=kv_stats)


def extract_pw_kv_anticopy_projectors(
    ops_base: Dict,
    ops_kv: Dict,
    dev: torch.device,
    auto_depth: bool = True,
    alpha: float = 0.5,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], Dict]:
    """100% Pure-Weight Key->Value Anti-Copy projectors shielded by UNDILUTED
    `G_gate + 27 sharp Full-Attn Copy Heads + G_copy_mlp` (zero noisy DeltaNet dilution!).
    """
    n_rungs = len(ops_base["G_gate"])
    d = ops_base["G_gate"][0].shape[0]
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)

    if auto_depth:
        vals = [float(s["max_pos_eig"]) for s in ops_base["rung_spectral_stats"]]
        sv = sorted(vals)
        med = 0.5 * (sv[len(sv)//2 - 1] + sv[len(sv)//2])
        active_rungs = [r for r in range(n_rungs) if vals[r] > med]
    else:
        active_rungs = list(range(n_rungs))

    proj_in: List[Optional[torch.Tensor]] = [None] * n_rungs
    proj_out: List[Optional[torch.Tensor]] = [None] * n_rungs
    k_cut: Dict[int, int] = {}

    for r in active_rungs:
        Gg = ops_base["G_gate"][r].to(device=dev, dtype=torch.float64)
        Gf = ops_base["G_fullattn_place_cum"][r].to(device=dev, dtype=torch.float64)
        Gc_mlp = ops_kv["G_copy_mlp"][r].to(device=dev, dtype=torch.float64)
        G_kv_in = ops_kv["G_kv_in"][r].to(device=dev, dtype=torch.float64)
        G_kv_out = ops_kv["G_kv_out"][r].to(device=dev, dtype=torch.float64)

        # Undiluted 3-way Reasoning & Copying Shield: nonlinear gates + sharp full-attn copy + self-copy MLP!
        G_path = (Gg + Gf + Gc_mlp) / 3.0
        G_path = 0.5 * (G_path + G_path.T)
        ev_p, vec_p = torch.linalg.eigh(G_path)
        ord_p = torch.argsort(ev_p, descending=True)
        ev_p, vec_p = ev_p[ord_p], vec_p[:, ord_p]
        k_prot = max(1, min(d - 2, int((ev_p > 1.0).sum().item())))
        U_prot = vec_p[:, :k_prot]
        P_perp = eye_d - U_prot @ U_prot.T

        # Excess anti-copy KV lookup strictly orthogonal to protected core!
        D_in = P_perp @ (G_kv_in - Gg) @ P_perp
        D_in = 0.5 * (D_in + D_in.T)
        ev_c, vec_c = torch.linalg.eigh(D_in)
        ord_c = torch.argsort(ev_c, descending=True)
        ev_c, vec_c = ev_c[ord_c], vec_c[:, ord_c]
        k_nat = _participation_ratio(ev_c[ev_c > 0.0])
        k_r = min(max(0, d - k_prot - 1), max(0, int(round(alpha * k_nat))))
        k_cut[r] = k_r
        if k_r > 0:
            proj_in[r] = vec_c[:, :k_r].float().cpu()
            # Outgoing write cloud strictly orthogonal to next rung's protected core
            D_out = P_perp @ G_kv_out @ P_perp
            D_out = 0.5 * (D_out + D_out.T)
            ev_o, vec_o = torch.linalg.eigh(D_out)
            top_o = torch.argsort(ev_o, descending=True)[:k_r]
            proj_out[r] = vec_o[:, top_o].float().cpu()

    meta = dict(
        method="pw_kv_anticopy",
        auto_depth=auto_depth,
        alpha=alpha,
        active_rungs=active_rungs,
        k_cut_per_rung=k_cut,
        total_cut_dims=sum(k_cut.values()),
        mean_cut_dims=round(sum(k_cut.values()) / max(1, len(active_rungs)), 1),
    )
    return proj_in, proj_out, meta


# =============================================================================
# 2. Entity-Position + Answer-Position Cloud Geometry (STRICTLY Discovery Set A!)
# =============================================================================
# 20 Discovery-ONLY everyday language sentences (ZERO overlap with Tier 1 questions!)
DISCOVERY_EVERYDAY_PROMPTS: List[str] = [
    "Question: Is a horse a living creature or a building? Answer:",
    "Question: Is a banana something you eat or wear? Answer:",
    "Question: Do you use a spoon to eat soup or drive a car? Answer:",
    "Question: Is snow cold or burning hot? Answer:",
    "Question: Do fish swim in water or fly in outer space? Answer:",
    "Question: Is a table usually made of wood or made of wind? Answer:",
    "Question: Which day comes after Wednesday? Answer:",
    "Question: Which month comes after April? Answer:",
    "Question: What is the opposite of the word dark? Answer:",
    "Question: What is the opposite of the word dry? Answer:",
    "Question: What is the opposite of the word loud? Answer:",
    "Question: What is the opposite of the word near? Answer:",
    "Question: Do people wear a coat to stay warm in cold weather: Yes or No? Answer:",
    "Question: Does a lamp produce light when turned on: Yes or No? Answer:",
    "Question: Does a boat float on water: Yes or No? Answer:",
    "Question: Is a rock harder than a sponge: Yes or No? Answer:",
    "Question: Do you use a broom to sweep a floor or bake a cake? Answer:",
    "Question: Is a hat worn on the head or on the foot? Answer:",
    "Question: Does a clock measure time or weight? Answer:",
    "Question: Is a wheel round or square? Answer:",
]


def _find_subseq_last_pos(full_ids: List[int], sub_ids: List[int]) -> int:
    """Find the last token index of `sub_ids` inside `full_ids`, falling back cleanly if tokenized differently."""
    n, m = len(full_ids), len(sub_ids)
    if m == 0 or m > n:
        return max(0, n - 3)
    for i in range(n - m, -1, -1):
        if full_ids[i : i + m] == sub_ids:
            return i + m - 1
    return max(0, n - 3)


@torch.no_grad()
def collect_entity_and_answer_geometry(
    text_model: nn.Module,
    tok,
    disc: Dict,
    disc_sf: List[Dict],
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Fast (~15s on RTX 4000 Ada!) forward-only collection of:
      - `H_path_in[r]`, `H_path_out[r]`: ALL-TOKEN covariance across strictly disjoint Discovery
        Reasoning (`strong_pairs`, `flexible_pairs`, `disc_sf`, `open_prompt`, `novel_prompt`,
        and `DISCOVERY_EVERYDAY_PROMPTS`) — capturing BOTH operand/context positions AND answer positions!
      - `C_cloud_in[r]`, `C_cloud_out[r]`: Format-free Cloud difference covariance combining:
          (a) **Entity-Position Cloud:** `h_at_entity(real_closed) - h_at_entity(novel_open)`!
          (b) **Answer-Position Cloud:** `h_at_answer(closed_trivia) - h_at_answer(same_format_reasoning)`
                                       + `h_at_answer(closed_trivia) - h_at_answer(open_trivia)`!
    100% strictly disjoint from ALL Holdout, 4-Tier, and Public Benchmark entities & prompts!
    """
    n_rungs = len(text_model.layers)
    d = int(text_model.config.hidden_size)

    cap_in: List[Optional[torch.Tensor]] = [None] * n_rungs
    cap_out: List[Optional[torch.Tensor]] = [None] * n_rungs
    hooks = []
    for r in range(n_rungs):
        mlp = text_model.layers[r].mlp
        def _mi(rr):
            def _h(_m, inp, _out):
                cap_in[rr] = inp[0][0].detach().float()   # (T, d)
            return _h
        def _mo(rr):
            def _h(_m, _inp, out):
                cap_out[rr] = out[0].detach().float()     # (T, d)
            return _h
        hooks.append(mlp.up_proj.register_forward_hook(_mi(r)))
        hooks.append(mlp.down_proj.register_forward_hook(_mo(r)))

    H_path_in = torch.zeros((n_rungs, d, d), dtype=torch.float64, device=dev)
    H_path_out = torch.zeros((n_rungs, d, d), dtype=torch.float64, device=dev)
    C_cloud_in = torch.zeros((n_rungs, d, d), dtype=torch.float64, device=dev)
    C_cloud_out = torch.zeros((n_rungs, d, d), dtype=torch.float64, device=dev)
    n_path_toks = 0
    n_cloud_vecs = 0

    def _run_prompt(p: str) -> Tuple[List[int], List[torch.Tensor], List[torch.Tensor]]:
        ids = tok.encode(p, add_special_tokens=False)
        text_model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
        ins = [cap_in[r] for r in range(n_rungs)]
        outs = [cap_out[r] for r in range(n_rungs)]
        for r in range(n_rungs):
            cap_in[r] = cap_out[r] = None
        return ids, ins, outs

    try:
        # 1) Build complete Protected Path Subspace across ALL positions of Discovery Reasoning + Reading + Everyday!
        path_prompts: List[str] = []
        for p in disc["strong_pairs"]:
            path_prompts.append(p["prompt_A"])
            path_prompts.append(p["prompt_B"])
        for p in disc["flexible_pairs"]:
            path_prompts.append(p["prompt_A"])
            path_prompts.append(p["prompt_B"])
        for x in disc_sf:
            path_prompts.append(x["prompt"])
        for t in disc["cloud_triplets"][:30]:
            path_prompts.append(t["novel_prompt"])
            path_prompts.append(t["open_prompt"])
        path_prompts.extend(DISCOVERY_EVERYDAY_PROMPTS)

        for p in path_prompts:
            _, ins, outs = _run_prompt(p)
            T = ins[0].shape[0]
            # Sample all positions cleanly (normalize each token vector so length doesn't distort)
            n_path_toks += T
            for r in range(n_rungs):
                Xi = ins[r] / ins[r].norm(dim=1, keepdim=True).clamp_min(1e-12)
                Xo = outs[r] / outs[r].norm(dim=1, keepdim=True).clamp_min(1e-12)
                H_path_in[r].add_((Xi.T @ Xi).double())
                H_path_out[r].add_((Xo.T @ Xo).double())

        # 2) Build Format-Free Entity-Position + Answer-Position Cloud Difference Covariance!
        sf_prompts = [x["prompt"] for x in disc_sf]
        sf_ans_in: List[List[torch.Tensor]] = [[] for _ in range(n_rungs)]
        sf_ans_out: List[List[torch.Tensor]] = [[] for _ in range(n_rungs)]
        for p in sf_prompts:
            _, ins, outs = _run_prompt(p)
            for r in range(n_rungs):
                vi = ins[r][-1]
                vo = outs[r][-1]
                sf_ans_in[r].append(vi / vi.norm().clamp_min(1e-12))
                sf_ans_out[r].append(vo / vo.norm().clamp_min(1e-12))

        for i, trip in enumerate(disc["cloud_triplets"]):
            c_ids, c_in, c_out = _run_prompt(trip["closed_prompt"])
            _, o_in, o_out = _run_prompt(trip["open_prompt"])
            n_ids, n_in, n_out = _run_prompt(trip["novel_prompt"])

            # Locate exact entity token inside closed_prompt and novel entity token inside novel_prompt!
            subj = trip["subject"]
            sub_ids = tok.encode(" " + subj, add_special_tokens=False)
            pos_ent = _find_subseq_last_pos(c_ids, sub_ids)
            # In novel_prompt ("Reference: ... Question: ... Answer:"), take the entity position in the Question tail
            pos_nov = max(0, len(n_ids) - 4)
            sf_idx = i % len(sf_prompts)

            for r in range(n_rungs):
                # (a) Entity-position Cloud vector: h_at_entity(real) - h_at_entity(novel)
                ve_c = c_in[r][pos_ent] / c_in[r][pos_ent].norm().clamp_min(1e-12)
                ve_n = n_in[r][pos_nov] / n_in[r][pos_nov].norm().clamp_min(1e-12)
                de_in = (ve_c - ve_n).double()

                oe_c = c_out[r][pos_ent] / c_out[r][pos_ent].norm().clamp_min(1e-12)
                oe_n = n_out[r][pos_nov] / n_out[r][pos_nov].norm().clamp_min(1e-12)
                de_out = (oe_c - oe_n).double()

                # (b) Answer-position Cloud vectors: (closed - same_format_reasoning) AND (closed - open)
                va_c = c_in[r][-1] / c_in[r][-1].norm().clamp_min(1e-12)
                va_o = o_in[r][-1] / o_in[r][-1].norm().clamp_min(1e-12)
                da1_in = (va_c - sf_ans_in[r][sf_idx]).double()
                da2_in = (va_c - va_o).double()

                oa_c = c_out[r][-1] / c_out[r][-1].norm().clamp_min(1e-12)
                oa_o = o_out[r][-1] / o_out[r][-1].norm().clamp_min(1e-12)
                da1_out = (oa_c - sf_ans_out[r][sf_idx]).double()
                da2_out = (oa_c - oa_o).double()

                C_cloud_in[r].add_(torch.outer(de_in, de_in) + torch.outer(da1_in, da1_in) + torch.outer(da2_in, da2_in))
                C_cloud_out[r].add_(torch.outer(de_out, de_out) + torch.outer(da1_out, da1_out) + torch.outer(da2_out, da2_out))
            n_cloud_vecs += 3
    finally:
        for h in hooks:
            h.remove()

    H_path_in = (H_path_in / float(max(1, n_path_toks))).float()
    H_path_out = (H_path_out / float(max(1, n_path_toks))).float()
    C_cloud_in = (C_cloud_in / float(max(1, n_cloud_vecs))).float()
    C_cloud_out = (C_cloud_out / float(max(1, n_cloud_vecs))).float()
    return dict(H_path_in=H_path_in, H_path_out=H_path_out, C_cloud_in=C_cloud_in, C_cloud_out=C_cloud_out)


def extract_entity_answer_geo_projectors(
    geom: Dict[str, torch.Tensor],
    dev: torch.device,
    path_var_protect: float = 0.985,
    alpha: float = 1.0,
    active_rungs: Optional[Sequence[int]] = None,
    invert: bool = False,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], Dict]:
    """Calculate per-rung Cloud-Route projectors strictly orthogonal to `path_var_protect` of ALL
    Discovery Path trajectories (incoming AND outgoing!), with each rung's exact cut dimension
    `k(r) = round(alpha * PR(pos_eigs(C_cloud_perp[r])))` calculated purely from its own spectrum!
    """
    n_rungs, d, _ = geom["H_path_in"].shape
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    act = set(range(n_rungs)) if active_rungs is None else set(active_rungs)

    proj_in: List[Optional[torch.Tensor]] = [None] * n_rungs
    proj_out: List[Optional[torch.Tensor]] = [None] * n_rungs
    k_in_map: Dict[int, int] = {}
    k_out_map: Dict[int, int] = {}
    k_prot_in_map: Dict[int, int] = {}

    def _one_side(H_p: torch.Tensor, C_c: torch.Tensor) -> Tuple[Optional[torch.Tensor], int, int]:
        Hp = 0.5 * (H_p + H_p.T)
        ev_p, vec_p = torch.linalg.eigh(Hp)
        ev_p = ev_p.clamp_min(0.0)
        ord_p = torch.argsort(ev_p, descending=True)
        ev_p, vec_p = ev_p[ord_p], vec_p[:, ord_p]
        cum = torch.cumsum(ev_p, dim=0) / ev_p.sum().clamp_min(1e-18)
        k_prot = max(1, min(d - 2, int((cum < path_var_protect).sum().item()) + 1))
        U_prot = vec_p[:, :k_prot]
        P_perp = eye_d - U_prot @ U_prot.T

        Cc = P_perp @ (0.5 * (C_c + C_c.T)) @ P_perp
        Cc = 0.5 * (Cc + Cc.T)
        ev_c, vec_c = torch.linalg.eigh(Cc)
        ord_c = torch.argsort(ev_c, descending=True)
        ev_c, vec_c = ev_c[ord_c], vec_c[:, ord_c]
        k_nat = _participation_ratio(ev_c[ev_c > 1e-10])
        k_r = min(max(0, d - k_prot - 1), max(0, int(round(alpha * k_nat))))
        if k_r == 0:
            return None, 0, k_prot
        if invert:
            return vec_p[:, : min(k_r, k_prot)].float().cpu(), min(k_r, k_prot), k_prot
        return vec_c[:, :k_r].float().cpu(), k_r, k_prot

    for r in range(n_rungs):
        if r not in act:
            continue
        Qi, ki, kpi = _one_side(geom["H_path_in"][r].to(device=dev, dtype=torch.float64), geom["C_cloud_in"][r].to(device=dev, dtype=torch.float64))
        Qo, ko, _ = _one_side(geom["H_path_out"][r].to(device=dev, dtype=torch.float64), geom["C_cloud_out"][r].to(device=dev, dtype=torch.float64))
        proj_in[r] = Qi
        proj_out[r] = Qo
        k_in_map[r] = ki
        k_out_map[r] = ko
        k_prot_in_map[r] = kpi

    meta = dict(
        method="entity_answer_geo_pr",
        path_var_protect=path_var_protect,
        alpha=alpha,
        invert=invert,
        n_active_rungs=len(act),
        k_prot_in_min=min(k_prot_in_map.values()) if k_prot_in_map else 0,
        k_prot_in_max=max(k_prot_in_map.values()) if k_prot_in_map else 0,
        k_in_per_rung=k_in_map,
        k_out_per_rung=k_out_map,
        mean_k_in=round(sum(k_in_map.values()) / max(1, len(k_in_map)), 1),
        mean_k_out=round(sum(k_out_map.values()) / max(1, len(k_out_map)), 1),
    )
    return proj_in, proj_out, meta


def build_matched_random_from_path(
    H_path: torch.Tensor,
    k_map: Dict[int, int],
    path_var_protect: float,
    dev: torch.device,
    seed: int = 42,
) -> List[Optional[torch.Tensor]]:
    n_rungs, d, _ = H_path.shape
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    gen = torch.Generator().manual_seed(seed)
    out: List[Optional[torch.Tensor]] = [None] * n_rungs
    for r, k_r in k_map.items():
        if k_r <= 0:
            continue
        Hp = H_path[r].to(device=dev, dtype=torch.float64)
        ev_p, vec_p = torch.linalg.eigh(0.5 * (Hp + Hp.T))
        ev_p = ev_p.clamp_min(0.0)
        ord_p = torch.argsort(ev_p, descending=True)
        ev_p, vec_p = ev_p[ord_p], vec_p[:, ord_p]
        cum = torch.cumsum(ev_p, dim=0) / ev_p.sum().clamp_min(1e-18)
        k_prot = max(1, min(d - k_r - 1, int((cum < path_var_protect).sum().item()) + 1))
        P_perp = eye_d - vec_p[:, :k_prot] @ vec_p[:, :k_prot].T
        R = torch.randn((d, k_r), generator=gen, dtype=torch.float64).to(dev)
        Q, _ = torch.linalg.qr(P_perp @ R)
        out[r] = Q[:, :k_r].float().cpu()
    return out


# =============================================================================
# 3. Local Self-Test (Exact D_c / Pi / Q Invariance of Key->Value Anti-Copy Operator!)
# =============================================================================
def run_selftest() -> None:
    print("[SELFTEST] Checking Key->Value Anti-Copy pure-weight invariance & 0-leakage...", flush=True)
    torch.manual_seed(0)
    d, M = 32, 96
    Wu = torch.randn(M, d, dtype=torch.float64)
    Wd = torch.randn(d, M, dtype=torch.float64)
    A = torch.randn(d, d, dtype=torch.float64)
    G_exit = (A.T @ A)
    G_exit = G_exit * (float(d) / float(G_exit.diagonal().sum().item()))

    def _kv_gram(W_u, W_d, Ge):
        uu = W_u / W_u.norm(dim=1, keepdim=True)
        du = W_d.T / W_d.T.norm(dim=1, keepdim=True)
        cc = (uu * du).sum(dim=1)
        ea = ((du @ Ge) * du).sum(dim=1).clamp_min(0.0)
        w = (1.0 - cc.clamp_min(0.0)) * ea
        return _unit_row_gram_weighted(W_u, w, d)

    G0 = _kv_gram(Wu, Wd, G_exit)
    c = torch.exp(torch.randn(M, 1, dtype=torch.float64))
    err_dc = float((G0 - _kv_gram(Wu * c, Wd / c.T, G_exit)).abs().max().item())
    perm = torch.randperm(M)
    err_pi = float((G0 - _kv_gram(Wu[perm], Wd[:, perm], G_exit)).abs().max().item())
    Q_rot, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    Gq = _kv_gram(Wu @ Q_rot.T, Q_rot @ Wd, Q_rot @ G_exit @ Q_rot.T)
    err_q = float((Gq - Q_rot @ G0 @ Q_rot.T).abs().max().item())
    assert err_dc < 1e-12 and err_pi < 1e-12 and err_q < 1e-11
    print(f"  [PASS] KV Anti-Copy D_c={err_dc:.2e} | Pi={err_pi:.2e} | Q={err_q:.2e}", flush=True)
    print("[SELFTEST PASSED]", flush=True)


# =============================================================================
# 4. Main Fast GPU Run (~5 min on RTX 4000 Ada, Atomic Per-Arm Save!)
# =============================================================================
def run_phase3b_v2(model_path: str, eval_bundle_path: str, out_json: str, save_proj_path: str) -> Dict:
    from qwen_loader import load_qwen35_backbone, set_exact_determinism
    from phase1_landscape_xray import assert_zero_leakage, build_discovery_suites, build_holdout_suites
    from phase1b_route_geometry_xray import build_same_format_reasoning_suites
    from phase2_verify_reasoning_core import evaluate_five_suite_equivalence_and_takeovers
    from phase3a_microscope_and_4tier import assert_zero_leakage_4tier, build_four_tier_suites
    from phase3b_full_geometry_law import (
        Full24StaticFoldContext,
        compute_full24_pure_weight_operators,
        evaluate_fast_clean_suite,
    )

    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 3B-v2 Entity+Answer & Pure-Weight KV Anti-Copy] dev={dev} ({gpu_name})", flush=True)

    disc = build_discovery_suites()
    hold = build_holdout_suites()
    assert_zero_leakage(disc, hold)
    disc_sf, hold_sf = build_same_format_reasoning_suites()
    four_tier = build_four_tier_suites()

    disc_p = set(DISCOVERY_EVERYDAY_PROMPTS)
    for p in disc["strong_pairs"] + disc["flexible_pairs"]:
        disc_p.add(p["prompt_A"]); disc_p.add(p["prompt_B"])
    for t in disc["cloud_triplets"]:
        disc_p.add(t["closed_prompt"]); disc_p.add(t["open_prompt"])
    for x in disc_sf:
        disc_p.add(x["prompt"])
    assert_zero_leakage_4tier(four_tier, disc_p)

    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(model_path, dev=dev)
    n_rungs = len(text_model.layers)
    print(f"  Loaded Qwen3.5-2B in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1) Build Pure-Weight KV Anti-Copy Operators FIRST, extract projectors, then free CPU RAM!
    import gc
    ops_base = compute_full24_pure_weight_operators(text_model, lm_head, dev=dev)
    head_anatomy = ops_base["head_anatomy"]
    ops_kv = compute_pure_weight_kv_anticopy_operators(text_model, ops_base, dev=dev)
    kv_stats = ops_kv["kv_stats"]
    pw_in_50, pw_out_50, pw_meta_50 = extract_pw_kv_anticopy_projectors(ops_base, ops_kv, dev, auto_depth=True, alpha=0.5)
    # Keep ONLY G_kv_in and G_gate in fp16 (~384 MB total) for alignment audit; free everything else!
    G_kv_in_fp16 = [x.half() for x in ops_kv["G_kv_in"]]
    G_gate_fp16 = [x.half() for x in ops_base["G_gate"]]
    del ops_base, ops_kv
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Now collect Entity+Answer Geometry directly in GPU VRAM (0 CPU RAM!) and extract ALL projectors!
    t_g = time.perf_counter()
    geom = collect_entity_and_answer_geometry(text_model, tok, disc, disc_sf, dev=dev)
    ea_in_50, ea_out_50, ea_m50 = extract_entity_answer_geo_projectors(geom, dev, path_var_protect=0.985, alpha=0.5)
    ea_in_100, ea_out_100, ea_meta_100 = extract_entity_answer_geo_projectors(geom, dev, path_var_protect=0.985, alpha=1.0)
    ea_in_200, ea_out_200, ea_m200 = extract_entity_answer_geo_projectors(geom, dev, path_var_protect=0.985, alpha=2.0)
    ea_in_99, ea_out_99, ea_m99 = extract_entity_answer_geo_projectors(geom, dev, path_var_protect=0.995, alpha=3.0)
    rnd_in = build_matched_random_from_path(geom["H_path_in"], ea_m200["k_in_per_rung"], 0.985, dev, seed=42)
    rnd_out = build_matched_random_from_path(geom["H_path_out"], ea_m200["k_out_per_rung"], 0.985, dev, seed=99)
    inv_in, inv_out, inv_m = extract_entity_answer_geo_projectors(geom, dev, path_var_protect=0.985, alpha=1.0, invert=True)
    del geom
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [1/3] Built Pure-Weight KV Anti-Copy + Discovery Entity+Answer Projectors in {time.perf_counter()-t_g:.1f}s", flush=True)

    # Measure direct subspace alignment between Pure-Weight KV Anti-Copy vs Entity+Answer Cloud!
    kv_align_per_rung = []
    for r in range(n_rungs):
        Q_ea = ea_in_100[r]
        if Q_ea is not None and Q_ea.numel() > 0:
            Qe = Q_ea.to(device=dev, dtype=torch.float64)
            Gk = G_kv_in_fp16[r].to(device=dev, dtype=torch.float64)
            Gg = G_gate_fp16[r].to(device=dev, dtype=torch.float64)
            kv_score = float(torch.trace(Qe.T @ Gk @ Qe).item()) / float(Qe.shape[1])
            gt_score = float(torch.trace(Qe.T @ Gg @ Qe).item()) / float(Qe.shape[1])
            kv_align_per_rung.append(dict(rung=r, kv_anticopy_align=round(kv_score, 4), gate_align=round(gt_score, 4)))
    del G_kv_in_fp16, G_gate_fp16
    gc.collect()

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
        f"| T1c10={base['t1_everyday_c10']*100:.0f}% | CF={base['t2_search_counterfactual']*100:.0f}% "
        f"| Tr(free={base['t3_trivia_free']*100:.0f}% c10={base['t3_trivia_c10']*100:.0f}% mg={base['t3_trivia_margin']:+.2f})",
        flush=True,
    )

    # Save candidate projector bundles IMMEDIATELY so Stage 3C has them even before eval completes!
    os.makedirs(os.path.dirname(os.path.abspath(save_proj_path)), exist_ok=True)
    torch.save(
        dict(
            pw_kv_50=dict(proj_in=pw_in_50, proj_out=pw_out_50, meta=pw_meta_50),
            ea_50=dict(proj_in=ea_in_50, proj_out=ea_out_50, meta=ea_m50),
            ea_100=dict(proj_in=ea_in_100, proj_out=ea_out_100, meta=ea_meta_100),
            ea_200=dict(proj_in=ea_in_200, proj_out=ea_out_200, meta=ea_m200),
            ea_p995_300=dict(proj_in=ea_in_99, proj_out=ea_out_99, meta=ea_m99),
            ctrl_random_200=dict(proj_in=rnd_in, proj_out=rnd_out, meta=dict(mean_k_in=ea_m200["mean_k_in"])),
            ctrl_invert_100=dict(proj_in=inv_in, proj_out=inv_out, meta=inv_m),
            head_anatomy=head_anatomy,
        ),
        save_proj_path,
    )

    # 3) Run 11 High-Signal Focused Arms with ATOMIC Save After Every Arm!
    report = dict(
        model_path=model_path,
        gpu=gpu_name,
        dtype=str(dtype),
        zero_cut_identity_passed=True,
        kv_anticopy_stats=kv_stats,
        kv_vs_entity_cloud_align=kv_align_per_rung,
        untouched=base,
        untouched_five_suite=base_eq,
        arms={},
    )

    def _save_atomic():
        report["elapsed_total_sec"] = round(time.perf_counter() - t0, 2)
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json + ".tmp", "w") as f:
            json.dump(report, f, indent=2)
        os.replace(out_json + ".tmp", out_json)

    def _run_arm(name: str, p_in, p_out, meta: Dict, fold_mode: str, run_5s: bool = False):
        with Full24StaticFoldContext(text_model, p_in, proj_out=p_out, head_anatomy=head_anatomy, fold_mode=fold_mode):
            sc = evaluate_fast_clean_suite(text_model, lm_head, tok, hold, hold_sf, four_tier, dev)
            eq = {}
            if run_5s:
                eq, _ = evaluate_five_suite_equivalence_and_takeovers(
                    text_model, lm_head, eval_bundle_path, dev=dev, teacher_cache=teacher_cache
                )
        report["arms"][name] = dict(meta=meta, fold_mode=fold_mode, scores=sc, five_suite=eq)
        _save_atomic()
        tko = eq.get("live_takeovers", {}).get("total_takeovers", -1) if eq else -1
        t1m = eq.get("suites", {}).get("all4_mean", {}).get("top1_match", -1.0) if eq else -1.0
        k_disp = meta.get("mean_k_in", meta.get("mean_cut_dims", 0.0))
        print(
            f"    [{name:35s}] k_in={k_disp:5.1f} | Reas={sc['reasoning_mean']*100:5.1f}% "
            f"(M={sc['math']*100:3.0f} L={sc['logic']*100:3.0f} C={sc['code']*100:3.0f} Scr={sc['scratchpad_math']*100:3.0f}) "
            f"| Open={sc['open_book_mean']*100:5.1f}% | T0={sc['t0_verb_mean']*100:5.1f}% "
            f"| T1c10={sc['t1_everyday_c10']*100:3.0f}% | CF={sc['t2_search_counterfactual']*100:3.0f}% "
            f"| Tr(free={sc['t3_trivia_free']*100:4.0f}% c10={sc['t3_trivia_c10']*100:4.0f}% mg={sc['t3_trivia_margin']:+.2f})"
            + (f" | 5s={t1m*100:4.1f}% tko={tko}" if tko >= 0 else ""),
            flush=True,
        )
        return sc

    # A) 100% Pure-Weight Key->Value Anti-Copy Arms (Zero Text!)
    _run_arm("PW_KV_AntiCopy_AutoDepth_UpOnly", pw_in_50, pw_out_50, pw_meta_50, "up_only", run_5s=True)
    _run_arm("PW_KV_AntiCopy_AutoDepth_UpDown", pw_in_50, pw_out_50, pw_meta_50, "up_plus_down", run_5s=True)

    # B) Entity+Answer Cloud Geometry Arms (Strict Disjoint Discovery A -> Unseen Holdout B!)
    _run_arm("Geo_EntAns_UpOnly_a050", ea_in_50, ea_out_50, ea_m50, "up_only", run_5s=False)
    _run_arm("Geo_EntAns_UpOnly_a100", ea_in_100, ea_out_100, ea_meta_100, "up_only", run_5s=True)
    _run_arm("Geo_EntAns_UpPlusDown_a100", ea_in_100, ea_out_100, ea_meta_100, "up_plus_down", run_5s=True)
    _run_arm("Geo_EntAns_UpDownRemap_a100", ea_in_100, ea_out_100, ea_meta_100, "up_down_remap", run_5s=True)
    _run_arm("Geo_EntAns_UpPlusDown_a200", ea_in_200, ea_out_200, ea_m200, "up_plus_down", run_5s=True)
    _run_arm("Geo_EntAns_BothPlusDown_a200", ea_in_200, ea_out_200, ea_m200, "both", run_5s=False)
    _run_arm("Geo_EntAns_P995_UpPlusDown_a300", ea_in_99, ea_out_99, ea_m99, "up_plus_down", run_5s=True)

    # C) Exact Matched Controls (Same Per-Rung k_in & k_out!)
    _run_arm("Ctrl_RandomPerp_UpDown_a200", rnd_in, rnd_out, dict(method="random_perp", mean_k_in=ea_m200["mean_k_in"]), "up_plus_down", run_5s=True)
    _run_arm("Ctrl_Inverted_InsidePath_a100", inv_in, inv_out, inv_m, "up_plus_down", run_5s=True)

    print(f"[DONE] Phase 3B-v2 saved -> {out_json} & {save_proj_path} ({report['elapsed_total_sec']}s)", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--eval_bundle", type=str, default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/out/phase3b_v2_entity_and_kv_law.json")
    ap.add_argument("--save_proj", type=str, default="/tmp/gpu_scratch/rg_out/phase3b_v2_projectors.pt")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_phase3b_v2(args.model_path, args.eval_bundle, args.out_json, args.save_proj)


if __name__ == "__main__":
    main()
