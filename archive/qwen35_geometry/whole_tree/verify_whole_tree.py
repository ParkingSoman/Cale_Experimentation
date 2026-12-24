#!/usr/bin/env python3
"""Non-Circular 5-Gate Real-Model Certifier & Causal Knock-Out Lab (`Qwen3.5-2B`).

ZERO synthetic toy circuits. ZERO scipy. ZERO legacy Milestone-1 imports.
Every check runs directly on frozen `Qwen3.5-2B` weights and real read-only held-out text:

  1. `--mode local_sym` (< 20s on Mac CPU using real Qwen3.5-2B `local_pack` weights):
     - Exact `0.0` bit-for-bit run-to-run determinism (`TF32=False`, zero random seeds).
     - Exact `< 1e-4` invariance under `D_c` wire rescaling, `Pi` neuron permutation, and `Q`
       orthogonal highway rotation for `tree_core.py` (3-regime switch stats, multi-layer skip
       Parents & Vetoes, Twin/Rival matrices, multi-route splits, continuous Tree Rungs) AND
       `head_static_skeleton.py` (all 4 Head Doors + shared-KV Query/Gate separation).
     - Zero-tie check on continuous Tree Rung (`dag_rung`) across blocks (no `0.000` tie cliff).
     - Unit test on the fixed Math leading-digit scorer (`"37Question:..."` -> `"37"`).

  2. `--mode cluster_5gate` (remote GPU Better-Than-Mac GPU, `TF32=False`, `bf16` gated on `major >= 8`):
     Compares `old_pw_tree`, `zero_rollout_v2`, `natural_trails`, and `real_yardstick` against
     the real `HalfA_vs_HalfB` split-half ceiling across ALL 5 GATES:
       - Gate 1: Completeness (`147,456` switches + `336` heads awake, `0` NaNs, `< 85 MiB` shards,
         `< 0.25x` starved active switch counts per suite: Prose, Code, Math, Foreign, Weird).
       - Gate 2: 24-Block Origami, 3-Regime energy profile, exit top-16 focus, & continuous
         tie-free Tree Rung (`dag_rung`) distribution across all blocks + all heads.
       - Gate 3: 3-Level Real-Model Causal Knock-Out Audit ("Predictions That Can Lose"):
           * Level 3A: Adjacent `r-1 -> r` Parent vs Veto vs Matched-Energy Random (`L2, L8, L15, L22`).
           * Level 3B: Multi-Layer Skip Parent & Skip Veto (`L2->L8`, `L5->L15`, `L10->L22`).
           * Level 3C: Cross-Word Head-Mediated Causal Knock-Outs (`Early-word Switch -> Head -> Late-word Switch`).
       - Gate 4: All-pair & Twin/Rival parity across depth (`L2, L8, L15, L19, L22`) — exact pair r,
         MAE, strong-pair sign acc (`|r| > 0.15` AND `|r| > 0.05`), worst-neuron row correlation
         (`min`, `p01`, `med`), and Twin vs Rival real co-firing/opposition vs `HalfA_vs_HalfB`.
       - Gate 5: Downstream Utility & Unsupervised 336-Head Branch Overlay on strictly disjoint
         Discovery/Holdout twins (with fixed Math/Code multi-token scoring) + Layer-22 25%-cut
         Cholesky repair utility benchmark.
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GEOM_DIR = os.path.dirname(SCRIPT_DIR)
SHAPE_ATLAS_DIR = os.path.join(GEOM_DIR, "shape_atlas")
for _p in (SCRIPT_DIR, GEOM_DIR, SHAPE_ATLAS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen_loader import apply_partial_rope, load_qwen35_backbone, safe_best_dtype, set_exact_determinism  # noqa: E402
from prompt_twins import (  # noqa: E402
    build_encyclopedia_twins,
    build_reasoning_and_everyday_suites,
    verify_disjointness,
)

SUITES_5 = ("prose", "code", "math", "foreign_struct", "weird_stress")


# =============================================================================
# 1. Fixed Multi-Token Answer Scorer (Fixes `"37Question:..."` Regex Bug!)
# =============================================================================
def score_generated_answer(text: str, family: str) -> str:
    """Clean, non-leaking canonical answer extractor:
      - Numeric families (`math`, `code`): strictly leading integer `re.match(r"^\\s*([-+]?\\d+)", text)`
        so `"37Question:..."` -> `"37"` without ever matching numbers later in a hallucinated prompt!
      - Word families (`logic`, `everyday`, etc.): cleanly splits before camelCase continuation
        (e.g. `"YesQuestion:..."` -> `"yes"`, `" animal."` -> `"animal"`).
    """
    if family in ("math", "code"):
        m = re.match(r"^\s*([-+]?\d+)", text)
        if not m:
            return ""
        # Canonicalize "+37" -> "37", "-0" -> "0"
        return str(int(m.group(1)))
    if family == "everyday":
        # Strip optional leading English article (" A puppy.\n" -> "puppy") without leaking later words!
        t_clean = re.sub(r"^\s*(?:a|an|the)\s+", "", text, flags=re.IGNORECASE)
        m = re.match(r"^[^A-Za-z0-9]*([A-Z][a-z]+|[a-z]+|[A-Z]+|\d+)", t_clean)
        if m:
            return m.group(1).lower()
    m = re.match(r"^[^A-Za-z0-9]*([A-Z][a-z]+|[a-z]+|[A-Z]+|\d+)", text)
    if m:
        return m.group(1).lower()
    return text.strip().lower()


def run_math_scorer_unit_test() -> Dict[str, Any]:
    """Verify the fixed Math/Code/Word leading-token scorer on all tricky edge cases."""
    cases = [
        ("math", "37Question: What is 10 + 20?", " 37", "37", True),
        ("math", " 37\nQuestion: What is 5 + 5?", " 37", "37", True),
        ("math", "37.", " 37", "37", True),
        ("math", "-12Question: next", " -12", "-12", True),
        ("math", " +42foo", " 42", "42", True),
        ("math", "Question: What is 23 + 14? 37", " 37", "", False),
        ("code", "12Question: In Python...", " 12", "12", True),
        ("code", "  0\n", " 0", "0", True),
        ("logic", " YesQuestion: If all...", " Yes", "yes", True),
        ("logic", " No.", " No", "no", True),
        ("everyday", " animalQuestion: Is a cat...", " animal", "animal", True),
        ("everyday", " A puppy.\n", " puppy", "puppy", True),
        ("everyday", " Tuesday\nQuestion:", " Tuesday", "tuesday", True),
    ]
    results = []
    all_ok = True
    for fam, raw_gen, gold, expected_pred, expected_match in cases:
        pred = score_generated_answer(raw_gen, fam)
        gold_norm = score_generated_answer(gold, fam)
        matched = (pred == gold_norm)
        ok = (pred == expected_pred) and (matched == expected_match)
        all_ok = all_ok and ok
        results.append(dict(
            family=fam,
            raw_gen=raw_gen,
            gold=gold,
            pred=pred,
            gold_norm=gold_norm,
            matched=matched,
            ok=ok,
        ))
    return {"pass": all_ok, "n_cases": len(cases), "cases": results}


# =============================================================================
# 2. Standalone Pure-PyTorch Utilities (Zero Legacy Imports, Zero Scipy)
# =============================================================================
def _auroc_torch(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Exact Mann-Whitney AUROC in pure PyTorch (zero scipy!)."""
    p = pos_scores.float().reshape(-1)
    n = neg_scores.float().reshape(-1)
    if p.numel() == 0 or n.numel() == 0:
        return 0.5
    if p.numel() > 20000:
        p = p[torch.linspace(0, p.numel() - 1, 20000).long()]
    if n.numel() > 20000:
        n = n[torch.linspace(0, n.numel() - 1, 20000).long()]
    vals = torch.cat([p, n], dim=0)
    labels = torch.cat([torch.ones_like(p), torch.zeros_like(n)], dim=0)
    # Deterministic stable sort
    order = torch.argsort(vals, stable=True)
    sorted_vals = vals[order]
    sorted_labels = labels[order]
    # Exact tie-aware average ranks! (Prevents tie-order AUROC artifacts!)
    N_tot = vals.numel()
    ranks = torch.arange(1, N_tot + 1, dtype=torch.float64)
    # Identify tie runs cleanly in O(N) without scipy
    is_new = torch.ones(N_tot, dtype=torch.bool)
    is_new[1:] = sorted_vals[1:] != sorted_vals[:-1]
    starts = torch.nonzero(is_new, as_tuple=False).squeeze(1)
    ends = torch.cat([starts[1:], torch.tensor([N_tot], dtype=torch.long)])
    lengths = ends - starts
    if bool((lengths > 1).any().item()):
        # Assign exact midrank to every tied group
        avg_ranks = 0.5 * (starts.double() + 1.0 + ends.double())
        ranks = torch.repeat_interleave(avg_ranks, lengths)
    pos_rank_sum = float(ranks[sorted_labels > 0.5].sum().item())
    np_ = float(p.numel())
    nn_ = float(n.numel())
    auc = (pos_rank_sum - np_ * (np_ + 1.0) / 2.0) / max(1.0, np_ * nn_)
    return round(auc, 4)


def unpack_sym_triu(triu_1d: torch.Tensor, M: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Unpack strict upper-triangle (offset=1) or upper-triangle-with-diag (offset=0) to (M, M) symmetric."""
    out = torch.eye(M, dtype=dtype, device=triu_1d.device)
    n_strict = M * (M - 1) // 2
    n_full = M * (M + 1) // 2
    if triu_1d.numel() == n_strict:
        iu = torch.triu_indices(M, M, offset=1, device=triu_1d.device)
        vals = triu_1d.to(dtype)
        out[iu[0], iu[1]] = vals
        out[iu[1], iu[0]] = vals
    elif triu_1d.numel() == n_full:
        iu = torch.triu_indices(M, M, offset=0, device=triu_1d.device)
        vals = triu_1d.to(dtype)
        out[iu[0], iu[1]] = vals
        out[iu[1], iu[0]] = vals
    else:
        raise ValueError(f"Unexpected triu_1d length {triu_1d.numel()} for M={M}")
    return out


def make_qwen35_pos_and_masks(text_model: nn.Module, B: int, T: int, dtype: torch.dtype, dev: torch.device):
    """Build exact Qwen3.5 mRoPE position embeddings + causal/recurrent attention masks."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        create_causal_mask,
        create_recurrent_attention_mask,
    )

    pos4 = torch.arange(T, device=dev, dtype=torch.long).view(1, 1, T).expand(4, B, T)
    text_pos = pos4[0]
    rope_pos = pos4[1:]
    dummy = torch.empty((B, T, text_model.config.hidden_size), device=dev, dtype=dtype)
    pos_emb = text_model.rotary_emb(dummy, rope_pos)

    mask_kwargs = {
        "config": text_model.config,
        "inputs_embeds": dummy,
        "attention_mask": None,
        "past_key_values": None,
        "position_ids": text_pos,
    }
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    return text_pos, pos_emb, masks


def load_local_pack_weights(pack_dir: str) -> Dict[str, Any]:
    """Standalone loader for real frozen Qwen3.5-2B Layer-22/23 weights in `local_pack` (zero legacy imports)."""
    p1 = torch.load(os.path.join(pack_dir, "tail_l22_part1.pt"), map_location="cpu", weights_only=False)
    p2a = torch.load(os.path.join(pack_dir, "tail_l23_attn.pt"), map_location="cpu", weights_only=False)
    p2m = torch.load(os.path.join(pack_dir, "tail_l23_mlp.pt"), map_location="cpu", weights_only=False)
    cfg = dict(p1["config"])
    l22_mlp = p1["l22_mlp"]
    l22_ln = p1["l22_post_attn_ln"]
    l23_a = p2a["l23_attn"]
    l23_m = p2m["l23_mlp"]
    return dict(
        config=cfg,
        l22=dict(
            Wg=l22_mlp["gate_proj.weight"].float().clone(),
            Wu=l22_mlp["up_proj.weight"].float().clone(),
            Wd=l22_mlp["down_proj.weight"].float().clone(),
            nw=l22_ln["weight"].float().clone(),
        ),
        l23=dict(
            in_nw=l23_a["input_layernorm.weight"].float().clone(),
            q_proj=l23_a["self_attn.q_proj.weight"].float().clone(),
            k_proj=l23_a["self_attn.k_proj.weight"].float().clone(),
            v_proj=l23_a["self_attn.v_proj.weight"].float().clone(),
            o_proj=l23_a["self_attn.o_proj.weight"].float().clone(),
            q_norm=l23_a["self_attn.q_norm.weight"].float().clone(),
            k_norm=l23_a["self_attn.k_norm.weight"].float().clone(),
            nw=l23_a["post_attention_layernorm.weight"].float().clone(),
            Wg=l23_m["mlp.gate_proj.weight"].float().clone(),
            Wu=l23_m["mlp.up_proj.weight"].float().clone(),
            Wd=l23_m["mlp.down_proj.weight"].float().clone(),
        ),
    )


def _dag_rung_summary(vec: torch.Tensor) -> Dict[str, Any]:
    v = vec.detach().float().reshape(-1)
    if v.numel() == 0:
        return dict(n=0, min=0.0, p10=0.0, p25=0.0, med=0.0, p75=0.0, p90=0.0, max=0.0, zero_frac=1.0, unique_frac=0.0)
    qs = torch.quantile(v, torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90]))
    zero_frac = float((v.abs() < 1e-6).float().mean().item())
    # Exact float32 uniqueness (avoids artificial 1e-4 rounding collisions on tight continuous spans!)
    n_uniq = int(torch.unique(v).numel())
    return dict(
        n=int(v.numel()),
        min=round(float(v.min().item()), 5),
        p10=round(float(qs[0].item()), 5),
        p25=round(float(qs[1].item()), 5),
        med=round(float(qs[2].item()), 5),
        p75=round(float(qs[3].item()), 5),
        p90=round(float(qs[4].item()), 5),
        max=round(float(v.max().item()), 5),
        zero_frac=round(zero_frac, 5),
        unique_frac=round(n_uniq / float(v.numel()), 5),
    )


def _extract_tensor_any(d: Dict[str, Any], keys: Sequence[str]) -> Optional[torch.Tensor]:
    for k in keys:
        if k in d and d[k] is not None:
            v = d[k]
            return v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
    return None


def _compute_row_corr_stats(C_a: torch.Tensor, C_b: torch.Tensor) -> Dict[str, float]:
    """Exact per-neuron off-diagonal row Pearson correlation (`min`, `p01`, `p10`, `med`)."""
    M = C_a.shape[0]
    eye = torch.eye(M, dtype=torch.bool, device=C_a.device)
    A = C_a.float().masked_fill(eye, 0.0)
    B = C_b.float().masked_fill(eye, 0.0)
    # Row means over the M-1 off-diagonal entries
    denom = float(M - 1)
    ma = A.sum(dim=1, keepdim=True) / denom
    mb = B.sum(dim=1, keepdim=True) / denom
    Ac = (A - ma).masked_fill(eye, 0.0)
    Bc = (B - mb).masked_fill(eye, 0.0)
    num = (Ac * Bc).sum(dim=1)
    den = (Ac.norm(dim=1) * Bc.norm(dim=1)).clamp_min(1e-12)
    rc = (num / den).clamp(-1.0, 1.0).cpu()
    qs = torch.quantile(rc, torch.tensor([0.01, 0.10, 0.50]))
    return dict(
        row_corr_min=round(float(rc.min().item()), 5),
        row_corr_p01=round(float(qs[0].item()), 5),
        row_corr_p10=round(float(qs[1].item()), 5),
        row_corr_med=round(float(qs[2].item()), 5),
    )


def _pair_metrics(C_pred: torch.Tensor, C_ref: torch.Tensor) -> Dict[str, float]:
    """Exact all-off-diagonal pair correlation, MAE, sign acc (>0.15 and >0.05), and row stats."""
    M = C_pred.shape[0]
    iu = torch.triu_indices(M, M, offset=1, device=C_pred.device)
    va = C_pred[iu[0], iu[1]].double()
    vb = C_ref[iu[0], iu[1]].double()
    vac = va - va.mean()
    vbc = vb - vb.mean()
    corr = float((vac @ vbc / (vac.norm() * vbc.norm()).clamp_min(1e-12)).item())
    mae = float((va - vb).abs().mean().item())
    m15 = vb.abs() > 0.15
    m05 = vb.abs() > 0.05
    sign15 = float(((va[m15] * vb[m15]) > 0).float().mean().item()) if bool(m15.any().item()) else 1.0
    sign05 = float(((va[m05] * vb[m05]) > 0).float().mean().item()) if bool(m05.any().item()) else 1.0
    out = dict(
        offdiag_corr=round(corr, 5),
        offdiag_mae=round(mae, 5),
        sign_acc_gt15=round(sign15, 5),
        sign_acc_gt05=round(sign05, 5),
        n_pairs_gt15=int(m15.sum().item()),
        n_pairs_gt05=int(m05.sum().item()),
    )
    out.update(_compute_row_corr_stats(C_pred, C_ref))
    return out


# =============================================================================
# 3. Local Symmetry, Determinism, Zero-Tie, & Scorer Gate (`--mode local_sym`)
# =============================================================================
def _make_block_orthogonal_Q(d: int, block_size: int = 64, seed: int = 2026) -> List[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.linalg.qr(torch.randn(block_size, block_size, generator=g))[0] for _ in range(d // block_size)]


def _rot_rows(X: torch.Tensor, Q_blocks: List[torch.Tensor]) -> torch.Tensor:
    bs = Q_blocks[0].shape[0]
    out = torch.empty_like(X)
    for bi, Qb in enumerate(Q_blocks):
        st = bi * bs
        out[:, st:st + bs] = X[:, st:st + bs] @ Qb.T
    return out


def _rot_cols(W: torch.Tensor, Q_blocks: List[torch.Tensor]) -> torch.Tensor:
    bs = Q_blocks[0].shape[0]
    out = torch.empty_like(W)
    for bi, Qb in enumerate(Q_blocks):
        st = bi * bs
        out[st:st + bs, :] = Qb @ W[st:st + bs, :]
    return out


@torch.no_grad()
def _verify_tree_core_symmetry(lp: Dict[str, Any], dev: torch.device) -> Dict[str, Any]:
    """Test `tree_core.py` for 0.0 determinism, <1e-4 D_c/Pi/Q invariance, exact conservation law,
    and zero-tie continuous `dag_rung` directly on real frozen Qwen3.5-2B L22/L23 weights!
    """
    try:
        import tree_core as tc
    except Exception as e:
        return {"available": False, "pass_all": False, "error": f"Import tree_core failed: {e}"}

    tc.set_exact_determinism()
    M_sub = 128
    Wg22 = lp["l22"]["Wg"][:M_sub].to(dev)
    Wu22 = lp["l22"]["Wu"][:M_sub].to(dev)
    Wd22 = lp["l22"]["Wd"][:, :M_sub].to(dev)
    nw22 = lp["l22"]["nw"].to(dev)

    Wg23 = lp["l23"]["Wg"][:M_sub].to(dev)
    Wu23 = lp["l23"]["Wu"][:M_sub].to(dev)
    Wd23 = lp["l23"]["Wd"][:, :M_sub].to(dev)
    nw23 = lp["l23"]["nw"].to(dev)

    # Real 3rd rung from distinct real Qwen3.5-2B L22 switches [128:256]
    Wg24 = lp["l22"]["Wg"][M_sub:2 * M_sub].to(dev)
    Wu24 = lp["l22"]["Wu"][M_sub:2 * M_sub].to(dev)
    Wd24 = lp["l22"]["Wd"][:, M_sub:2 * M_sub].to(dev)
    d = int(Wg22.shape[1])

    # Real-weight input states (V=384 rows directly from real Qwen3.5-2B weight matrices — zero noise!)
    H0 = torch.cat([Wg22, Wu22, Wg23], dim=0).clone()
    H0 = H0 / H0.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)

    def _run_3rung(
        H_in: torch.Tensor,
        rungs_w: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> Dict[str, Any]:
        eps = 1e-6
        H_pa_list: List[torch.Tensor] = []
        stats_list: List[Dict[str, Any]] = []
        H_cur = H_in
        for nw, Wg, Wu, Wd in rungs_w:
            H_pa_list.append(H_cur)
            st = tc.extract_rung_switch_stats(
                H_cur, nw, eps, Wg, Wu, Wd,
                dev=dev, top_edges=16, bs=256,
                compute_routes=True, dense_sibling_pairs=True,
                return_next_H=True, return_A_fp16=True,
            )
            stats_list.append(st)
            H_cur = st["_H_next"]

        # Exact multi-layer causal push: Embed Root -> each rung, adjacent (0->1, 1->2), AND skip (0->2)!
        root_pushes: List[Dict[str, torch.Tensor]] = []
        pair_pushes: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
        dag_rungs: List[torch.Tensor] = []
        conservation_errs: List[float] = []

        for r in range(len(rungs_w)):
            nw_r, Wg_r, Wu_r, _ = rungs_w[r]
            st_r = stats_list[r]
            rp = tc.compute_vector_source_causal_push(
                H_pa_list[r], H_in, nw_r, eps, Wg_r, Wu_r,
                st_r["_g_pos_e2"], st_r["_g_neg_e2"], st_r["_u_e2"], st_r["_f_open"],
                dev=dev, bs=256,
            )
            root_pushes.append(rp)
            root_mass = rp["total_push"].abs()
            sw_mass = torch.zeros(M_sub, dtype=torch.float64, device=dev)
            sw_wdepth = torch.zeros(M_sub, dtype=torch.float64, device=dev)

            # Conservation check: sum of signed gate_open_push over root + all r' < r == 1.0 (for open switches)
            sum_open = rp["gate_open_push"].clone()
            sum_msg = rp["msg_push"].clone()

            for r_src in range(r):
                nw_s, Wg_s, Wu_s, Wd_s = rungs_w[r_src]
                pp = tc.compute_layer_pair_causal_push(
                    H_pa_list[r], nw_r, eps, Wg_r, Wu_r,
                    st_r["_g_pos_e2"], st_r["_g_neg_e2"], st_r["_u_e2"], st_r["_f_open"],
                    Wd_s, dev=dev,
                    A_src_cpu=None,  # exact fp32 recompute for strict <1e-4 symmetry gate!
                    H_pa_src_cpu=H_pa_list[r_src],
                    src_norm_w=nw_s, src_Wg=Wg_s, src_Wu=Wu_s,
                    bs=256,
                )
                pair_pushes[(r_src, r)] = pp
                w_abs = pp["total_push"].abs()  # (M_c, M_p)
                sw_mass = sw_mass + w_abs.sum(dim=1)
                sw_wdepth = sw_wdepth + (w_abs * (dag_rungs[r_src].double().unsqueeze(0) + 1.0)).sum(dim=1)
                sum_open = sum_open + pp["gate_open_push"].sum(dim=1)
                sum_msg = sum_msg + pp["msg_push"].sum(dim=1)

            has_open = st_r["_g_pos_e2"] > 1e-12
            if bool(has_open.any().item()):
                conservation_errs.append(float((sum_open[has_open] - 1.0).abs().max().item()))
            conservation_errs.append(float((sum_msg - 1.0).abs().max().item()))

            dr_pack = tc.compute_continuous_dag_rung(
                root_mass=root_mass,
                head_mass=torch.zeros_like(root_mass),
                head_weighted_depth=torch.zeros_like(root_mass),
                switch_mass=sw_mass,
                switch_weighted_depth=sw_wdepth,
            )
            dag_rungs.append(dr_pack["dag_rung_f32"])

        return dict(
            H_next_last=H_cur,
            pi_facets=[s["pi_facets_f32"] for s in stats_list],
            write_energy=[s["neuron_write_energy_f32"] for s in stats_list],
            open_rate=[s["neuron_open_rate_f32"] for s in stats_list],
            regime_energy_frac=[s["neuron_regime_energy_frac_f32"] for s in stats_list],
            cone_cohesion=[s["neuron_cone_cohesion_f32"] for s in stats_list],
            route1_mass=[s["neuron_route1_mass_f32"] for s in stats_list],
            route_cos=[s["neuron_route_cos_f32"] for s in stats_list],
            R_opp=[s["_R_opp"] for s in stats_list],
            sibling_corr_mat=[tc.unpack_sym_triu(s["sibling_corr_triu_fp16"], M_sub, dtype=torch.float32) for s in stats_list],
            h_facets=[s["h_facets_fp16"].float() for s in stats_list],
            h_facet_r1=[s["_routes_pack"]["h_facet_route1_fp16"].float() for s in stats_list],
            h_facet_r2=[s["_routes_pack"]["h_facet_route2_fp16"].float() for s in stats_list],
            mu_unit=[s["mu_unit_f32"] for s in stats_list],
            root_total_push=[rp["total_push"].float() for rp in root_pushes],
            adj_01_open=pair_pushes[(0, 1)]["gate_open_push"].float(),
            adj_01_veto=pair_pushes[(0, 1)]["gate_veto_push"].float(),
            adj_01_msg=pair_pushes[(0, 1)]["msg_push"].float(),
            adj_01_total=pair_pushes[(0, 1)]["total_push"].float(),
            skip_02_open=pair_pushes[(0, 2)]["gate_open_push"].float(),
            skip_02_veto=pair_pushes[(0, 2)]["gate_veto_push"].float(),
            skip_02_msg=pair_pushes[(0, 2)]["msg_push"].float(),
            skip_02_total=pair_pushes[(0, 2)]["total_push"].float(),
            dag_rungs=dag_rungs,
            conservation_max_err=max(conservation_errs) if conservation_errs else 0.0,
        )

    rungs_base = [(nw22, Wg22, Wu22, Wd22), (nw23, Wg23, Wu23, Wd23), (nw22, Wg24, Wu24, Wd24)]
    out_a = _run_3rung(H0, rungs_base)
    out_b = _run_3rung(H0, rungs_base)

    # Keys quantized to fp16 in storage (1-ULP relative tolerance ~2e-3); all fp32/f64 keys strictly < 1e-4!
    FP16_KEYS = {"sibling_corr_mat", "h_facets", "h_facet_r1", "h_facet_r2"}
    UNNORM_KEYS = {"write_energy", "H_next_last", "h_facets", "h_facet_r1", "h_facet_r2"}

    def _rel_or_abs(xa: torch.Tensor, xb: torch.Tensor, key: str) -> float:
        diff = float((xa.float() - xb.float()).abs().max().item())
        if key in UNNORM_KEYS:
            denom = max(1.0, float(xa.float().abs().max().item()))
            return diff / denom
        return diff

    def _diff_dicts(da: Dict[str, Any], db: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, float]]:
        f32_d, f16_d = {}, {}
        for k, va in da.items():
            if k == "conservation_max_err" or k not in db or va is None or db[k] is None:
                continue
            vb = db[k]
            if isinstance(va, torch.Tensor) and va.is_floating_point():
                val = _rel_or_abs(va, vb, k)
            elif isinstance(va, list) and len(va) == len(vb) and isinstance(va[0], torch.Tensor):
                val = max(_rel_or_abs(xa, xb, k) for xa, xb in zip(va, vb))
            else:
                continue
            (f16_d if k in FP16_KEYS else f32_d)[k] = val
        return f32_d, f16_d

    det_f32, det_f16 = _diff_dicts(out_a, out_b)
    det_max = max(list(det_f32.values()) + list(det_f16.values()))

    # 2) D_c wire rescaling (c in [0.1, 10.0]) on ALL 3 rungs!
    g_rng = torch.Generator().manual_seed(777)
    rungs_dc = []
    for nw, Wg, Wu, Wd in rungs_base:
        c = torch.linspace(-2.302585, 2.302585, M_sub)[torch.randperm(M_sub, generator=g_rng)].exp().to(dev)
        rungs_dc.append((nw, Wg, Wu * c.unsqueeze(1), Wd / c.unsqueeze(0)))
    out_dc = _run_3rung(H0, rungs_dc)
    dc_f32, dc_f16 = _diff_dicts(out_a, out_dc)
    dc_f32_max = max(dc_f32.values())
    dc_f16_max = max(dc_f16.values())

    # 3) Pi neuron permutation on ALL 3 rungs!
    perms = [torch.randperm(M_sub, generator=g_rng) for _ in rungs_base]
    inv_p = [torch.argsort(p) for p in perms]
    rungs_pi = [(nw, Wg[p], Wu[p], Wd[:, p]) for (nw, Wg, Wu, Wd), p in zip(rungs_base, perms)]
    out_pi = _run_3rung(H0, rungs_pi)

    pi_f32, pi_f16 = {}, {}
    for k, va in out_a.items():
        if k == "conservation_max_err":
            continue
        vb = out_pi[k]
        if k == "H_next_last":
            val = _rel_or_abs(va, vb, k)
        elif k.startswith("adj_01_"):
            val = float((va.float() - vb[inv_p[1]][:, inv_p[0]].float()).abs().max().item())
        elif k.startswith("skip_02_"):
            val = float((va.float() - vb[inv_p[2]][:, inv_p[0]].float()).abs().max().item())
        elif isinstance(va, list):
            mx = 0.0
            for ri, (xa, xb) in enumerate(zip(va, vb)):
                ip = inv_p[ri]
                if k == "mu_unit":
                    xb_u = xb
                elif xa.ndim == 2 and xa.shape == (M_sub, M_sub):
                    xb_u = xb[ip][:, ip]
                else:
                    xb_u = xb[ip]
                mx = max(mx, _rel_or_abs(xa, xb_u, k))
            val = mx
        else:
            continue
        (pi_f16 if k in FP16_KEYS else pi_f32)[k] = val
    pi_f32_max = max(pi_f32.values())
    pi_f16_max = max(pi_f16.values())

    # 4) Q orthogonal highway rotation (RMSNorm gamma absorbed so Q commutes strictly!)
    Q_blocks = _make_block_orthogonal_Q(d, block_size=64, seed=2026)
    nw_zero = torch.zeros_like(nw22)
    rungs_q0 = [(nw_zero, Wg * (1.0 + nw).unsqueeze(0), Wu * (1.0 + nw).unsqueeze(0), Wd) for nw, Wg, Wu, Wd in rungs_base]
    rungs_q1 = [(nw_zero, _rot_rows(Wg, Q_blocks), _rot_rows(Wu, Q_blocks), _rot_cols(Wd, Q_blocks)) for _, Wg, Wu, Wd in rungs_q0]
    out_q0 = _run_3rung(H0, rungs_q0)
    out_q1 = _run_3rung(_rot_rows(H0, Q_blocks), rungs_q1)

    q_f32, q_f16 = {}, {}
    for k, va in out_q0.items():
        if k == "conservation_max_err":
            continue
        vb = out_q1[k]
        if k == "H_next_last":
            val = _rel_or_abs(_rot_rows(va, Q_blocks), vb, k)
        elif k in ("h_facets", "h_facet_r1", "h_facet_r2", "mu_unit"):
            val = max(
                _rel_or_abs(_rot_rows(xa.reshape(-1, d), Q_blocks).reshape(xa.shape), xb, k)
                for xa, xb in zip(va, vb)
            )
        elif isinstance(va, list):
            val = max(_rel_or_abs(xa, xb, k) for xa, xb in zip(va, vb))
        elif isinstance(va, torch.Tensor):
            val = _rel_or_abs(va, vb, k)
        else:
            continue
        (q_f16 if k in FP16_KEYS else q_f32)[k] = val
    q_f32_max = max(q_f32.values())
    q_f16_max = max(q_f16.values())

    # 5) Zero-tie continuous Tree Rung check across blocks 1 & 2 (no artificial 0.000 cliff!)
    by_blk = [_dag_rung_summary(dr) for dr in out_a["dag_rungs"]]
    late_zero_max = max(b["zero_frac"] for b in by_blk[1:])
    late_uniq_min = min(b["unique_frac"] for b in by_blk[1:])
    zt_pass = (late_zero_max == 0.0) and (late_uniq_min > 0.80) and (by_blk[2]["med"] > by_blk[1]["med"] > by_blk[0]["med"] - 1e-6)
    zero_tie_info = {
        "pass": bool(zt_pass),
        "zero_frac_after_b0": round(late_zero_max, 5),
        "unique_frac_min_after_b0": round(late_uniq_min, 5),
        "by_block": by_blk,
    }
    cons_err = float(out_a["conservation_max_err"])

    passed = (
        det_max == 0.0
        and cons_err < 1e-4
        and dc_f32_max < 1e-4 and dc_f16_max < 2e-3
        and pi_f32_max < 1e-4 and pi_f16_max < 2e-3
        and q_f32_max < 1e-4 and q_f16_max < 2e-3
        and bool(zt_pass)
    )
    return dict(
        available=True,
        pass_all=passed,
        det_diff=det_max,
        conservation_law_max_err=round(cons_err, 7),
        scale_gauge_Dc=dict(
            max_diff_f32=round(dc_f32_max, 7),
            max_diff_fp16_storage=round(dc_f16_max, 6),
            detail_f32={k: round(v, 7) for k, v in dc_f32.items()},
        ),
        perm_Pi=dict(
            max_diff_f32=round(pi_f32_max, 7),
            max_diff_fp16_storage=round(pi_f16_max, 6),
            detail_f32={k: round(v, 7) for k, v in pi_f32.items()},
        ),
        rot_Q=dict(
            max_diff_f32=round(q_f32_max, 7),
            max_diff_fp16_storage=round(q_f16_max, 6),
            detail_f32={k: round(v, 7) for k, v in q_f32.items()},
        ),
        zero_tie_dag_rung=zero_tie_info,
    )


@torch.no_grad()
def _verify_head_skeleton_symmetry(lp: Dict[str, Any], dev: torch.device) -> Dict[str, Any]:
    """Test `head_static_skeleton.py` 4-Door head operators for 0.0 det, <1e-4 D_c/Pi/Q, & shared-KV separation!"""
    try:
        import head_static_skeleton as hss
    except Exception as e:
        return {"available": False, "pass_all": False, "error": f"Import head_static_skeleton failed: {e}"}

    hss.set_exact_determinism()
    M_sub = 128
    cfg = lp["config"]
    d = int(cfg["hidden_size"])
    hd = int(cfg["head_dim"])

    l22_base = {
        "Wg": lp["l22"]["Wg"][:M_sub].to(dev),
        "Wu": lp["l22"]["Wu"][:M_sub].to(dev),
        "Wd": lp["l22"]["Wd"][:, :M_sub].to(dev),
        "nw": lp["l22"]["nw"].to(dev),
    }
    l23_base = {
        "in_nw": lp["l23"]["in_nw"].to(dev),
        "q_proj": lp["l23"]["q_proj"].to(dev),
        "k_proj": lp["l23"]["k_proj"].to(dev),
        "v_proj": lp["l23"]["v_proj"].to(dev),
        "o_proj": lp["l23"]["o_proj"].to(dev),
        "q_norm": lp["l23"]["q_norm"].to(dev),
        "k_norm": lp["l23"]["k_norm"].to(dev),
        "nw": lp["l23"]["nw"].to(dev),
        "Wg": lp["l23"]["Wg"][:M_sub].to(dev),
        "Wu": lp["l23"]["Wu"][:M_sub].to(dev),
        "Wd": lp["l23"]["Wd"][:, :M_sub].to(dev),
    }

    def _run_skeleton(l22_w: Dict[str, torch.Tensor], l23_w: Dict[str, torch.Tensor], fold_ln: bool = True) -> Dict[str, Any]:
        # Build a 2-block real-weight network (Block 0 has 8 Full-Attn heads + L22 MLP; Block 1 has 8 Full-Attn heads + L23 MLP)
        # so ALL 4 Head Doors (Source, Query+Gate, Downstream Write, AND causal Rung0->Rung1 Head-to-Head!) are exercised!
        in_nw = l23_w["in_nw"] if fold_ln else None
        doors_r0 = hss.extract_full_attn_head_doors(
            q_w=l23_w["q_proj"], k_w=l23_w["k_proj"], v_w=l23_w["v_proj"], o_w=l23_w["o_proj"],
            in_ln_w=in_nw, q_norm_w=l23_w["q_norm"], k_norm_w=l23_w["k_norm"],
            head_dim=hd, rung=0, zero_centered_rmsnorm=True,
        )
        doors_r1 = hss.extract_full_attn_head_doors(
            q_w=l23_w["q_proj"], k_w=l23_w["k_proj"], v_w=l23_w["v_proj"], o_w=l23_w["o_proj"],
            in_ln_w=in_nw, q_norm_w=l23_w["q_norm"], k_norm_w=l23_w["k_norm"],
            head_dim=hd, rung=1, zero_centered_rmsnorm=True,
        )
        all_doors = doors_r0 + doors_r1

        g22 = (1.0 + l22_w["nw"]) if fold_ln else torch.ones_like(l22_w["nw"])
        g23 = (1.0 + l23_w["nw"]) if fold_ln else torch.ones_like(l23_w["nw"])
        mlp_blocks = [
            {
                "rung": 0,
                "W_gate_folded": l22_w["Wg"] * g22.unsqueeze(0),
                "W_up_folded": l22_w["Wu"] * g22.unsqueeze(0),
                "W_down": l22_w["Wd"],
            },
            {
                "rung": 1,
                "W_gate_folded": l23_w["Wg"] * g23.unsqueeze(0),
                "W_up_folded": l23_w["Wu"] * g23.unsqueeze(0),
                "W_down": l23_w["Wd"],
            },
        ]
        sk = hss.compute_skeleton_from_doors_and_mlps(
            all_doors, mlp_blocks, dev=dev, keep_full_switch_profiles=True, k_max=6
        )
        # Also spot-check pairwise direct operators (`compute_door_switch_coupling`, `compute_door_cka`, `compute_head_to_head_composition`)
        wd0_u = F.normalize(l22_w["Wd"], p=2, dim=0, eps=1e-12)
        wg1_u = F.normalize(mlp_blocks[1]["W_gate_folded"], p=2, dim=1, eps=1e-12)
        c_read_q = hss.compute_door_switch_coupling(doors_r1[0]["Q"], wd0_u, mode="read")
        c_write_o = hss.compute_door_switch_coupling(doors_r0[0]["O"], wg1_u, mode="write")
        cka_q01 = torch.tensor(hss.compute_door_cka(doors_r1[0]["Q"], doors_r1[1]["Q"]), dtype=torch.float64)
        h2h_01 = torch.tensor(hss.compute_head_to_head_composition(doors_r0[0], doors_r1[1])["total"], dtype=torch.float64)

        mats = sk["matrices_np"]
        out = {
            "S_unified": torch.as_tensor(mats["S_unified"], dtype=torch.float64),
            "S_src": torch.as_tensor(mats["S_src"], dtype=torch.float64),
            "S_qry": torch.as_tensor(mats["S_qry"], dtype=torch.float64),
            "S_write": torch.as_tensor(mats["S_write"], dtype=torch.float64),
            "S_h2h_role": torch.as_tensor(mats["S_h2h_role"], dtype=torch.float64),
            "H2H_total": torch.as_tensor(mats["H2H_total"], dtype=torch.float64),
            "CKA_src": torch.as_tensor(mats["CKA_src"], dtype=torch.float64),
            "CKA_qry": torch.as_tensor(mats["CKA_qry"], dtype=torch.float64),
            "CKA_write": torch.as_tensor(mats["CKA_write"], dtype=torch.float64),
            "direct_read_q": c_read_q.double(),
            "direct_write_o": c_write_o.double(),
            "direct_cka_q01": cka_q01,
            "direct_h2h_01": h2h_01,
        }
        return out

    out_a = _run_skeleton(l22_base, l23_base, fold_ln=True)
    out_b = _run_skeleton(l22_base, l23_base, fold_ln=True)

    def _dict_diff(da: Dict[str, torch.Tensor], db: Dict[str, torch.Tensor]) -> Dict[str, float]:
        return {k: float((da[k] - db[k]).abs().max().item()) for k in da}

    det_diffs = _dict_diff(out_a, out_b)
    det_max = max(det_diffs.values())

    # 2) D_c wire rescaling on L22 and L23 MLPs (c in [0.1, 10.0])!
    g_rng = torch.Generator().manual_seed(888)
    c22 = torch.linspace(-2.302585, 2.302585, M_sub)[torch.randperm(M_sub, generator=g_rng)].exp().to(dev)
    c23 = torch.linspace(-2.302585, 2.302585, M_sub)[torch.randperm(M_sub, generator=g_rng)].exp().to(dev)
    l22_dc = dict(l22_base, Wu=l22_base["Wu"] * c22.unsqueeze(1), Wd=l22_base["Wd"] / c22.unsqueeze(0))
    l23_dc = dict(l23_base, Wu=l23_base["Wu"] * c23.unsqueeze(1), Wd=l23_base["Wd"] / c23.unsqueeze(0))
    out_dc = _run_skeleton(l22_dc, l23_dc, fold_ln=True)
    dc_diffs = _dict_diff(out_a, out_dc)
    dc_max = max(dc_diffs.values())

    # 3) Pi neuron permutation on L22 and L23 MLPs!
    p22 = torch.randperm(M_sub, generator=g_rng)
    p23 = torch.randperm(M_sub, generator=g_rng)
    inv_p22 = torch.argsort(p22)
    inv_p23 = torch.argsort(p23)
    l22_pi = dict(l22_base, Wg=l22_base["Wg"][p22], Wu=l22_base["Wu"][p22], Wd=l22_base["Wd"][:, p22])
    l23_pi = dict(l23_base, Wg=l23_base["Wg"][p23], Wu=l23_base["Wu"][p23], Wd=l23_base["Wd"][:, p23])
    out_pi = _run_skeleton(l22_pi, l23_pi, fold_ln=True)
    pi_diffs = {}
    for k, va in out_a.items():
        vb = out_pi[k]
        if k == "direct_read_q":
            pi_diffs[k] = float((va - vb[inv_p22]).abs().max().item())
        elif k == "direct_write_o":
            pi_diffs[k] = float((va - vb[inv_p23]).abs().max().item())
        else:
            pi_diffs[k] = float((va - vb).abs().max().item())
    pi_max = max(pi_diffs.values())

    # 4) Q orthogonal highway rotation (RMSNorm gamma pre-folded into weights so Q commutes strictly!)
    Q_blocks = _make_block_orthogonal_Q(d, block_size=64, seed=2027)
    nw_z = torch.zeros_like(l22_base["nw"])
    gi23 = (1.0 + l23_base["in_nw"]).unsqueeze(0)
    gp23 = (1.0 + l23_base["nw"]).unsqueeze(0)
    gp22 = (1.0 + l22_base["nw"]).unsqueeze(0)
    l22_q0 = dict(nw=nw_z, Wg=l22_base["Wg"] * gp22, Wu=l22_base["Wu"] * gp22, Wd=l22_base["Wd"])
    l23_q0 = dict(
        in_nw=nw_z,
        q_proj=l23_base["q_proj"] * gi23,
        k_proj=l23_base["k_proj"] * gi23,
        v_proj=l23_base["v_proj"] * gi23,
        o_proj=l23_base["o_proj"],
        q_norm=l23_base["q_norm"],
        k_norm=l23_base["k_norm"],
        nw=nw_z,
        Wg=l23_base["Wg"] * gp23,
        Wu=l23_base["Wu"] * gp23,
        Wd=l23_base["Wd"],
    )
    l22_q1 = dict(nw=nw_z, Wg=_rot_rows(l22_q0["Wg"], Q_blocks), Wu=_rot_rows(l22_q0["Wu"], Q_blocks), Wd=_rot_cols(l22_q0["Wd"], Q_blocks))
    l23_q1 = dict(
        in_nw=nw_z,
        q_proj=_rot_rows(l23_q0["q_proj"], Q_blocks),
        k_proj=_rot_rows(l23_q0["k_proj"], Q_blocks),
        v_proj=_rot_rows(l23_q0["v_proj"], Q_blocks),
        o_proj=_rot_cols(l23_q0["o_proj"], Q_blocks),
        q_norm=l23_q0["q_norm"],
        k_norm=l23_q0["k_norm"],
        nw=nw_z,
        Wg=_rot_rows(l23_q0["Wg"], Q_blocks),
        Wu=_rot_rows(l23_q0["Wu"], Q_blocks),
        Wd=_rot_cols(l23_q0["Wd"], Q_blocks),
    )
    out_q0 = _run_skeleton(l22_q0, l23_q0, fold_ln=False)
    out_q1 = _run_skeleton(l22_q1, l23_q1, fold_ln=False)
    q_diffs = _dict_diff(out_q0, out_q1)
    q_max = max(q_diffs.values())

    # 5) Shared-KV Head Separation Audit on real Qwen3.5-2B Layer-23 Full Attention (H_q=8, H_kv=2)!
    H_q = int(cfg["num_attention_heads"])
    H_kv = int(cfg["num_key_value_heads"])
    grp = H_q // H_kv
    S_src = out_a["S_src"][:H_q, :H_q]
    S_qry = out_a["S_qry"][:H_q, :H_q]
    S_uni = out_a["S_unified"][:H_q, :H_q]
    same_kv_src, same_kv_qry, same_kv_uni = [], [], []
    for g_idx in range(H_kv):
        st = g_idx * grp
        for i in range(st, st + grp):
            for j in range(i + 1, st + grp):
                same_kv_src.append(float(S_src[i, j].item()))
                same_kv_qry.append(float(S_qry[i, j].item()))
                same_kv_uni.append(float(S_uni[i, j].item()))
    max_qry_sim = max(same_kv_qry)
    max_uni_sim = max(same_kv_uni)
    shared_kv_pass = (max_qry_sim < 0.90) and (max_uni_sim < 0.90)
    shared_kv_info = {
        "pass": bool(shared_kv_pass),
        "mean_same_kv_S_src": round(float(np.mean(same_kv_src)), 5),
        "max_same_kv_S_qry": round(max_qry_sim, 5),
        "max_same_kv_S_unified": round(max_uni_sim, 5),
        "n_same_kv_pairs": len(same_kv_qry),
    }

    passed = (
        det_max == 0.0
        and dc_max < 1e-4
        and pi_max < 1e-4
        and q_max < 1e-4
        and bool(shared_kv_pass)
    )
    return dict(
        available=True,
        pass_all=passed,
        det_diff=det_max,
        scale_gauge_Dc=dict(max_diff=round(dc_max, 7), detail={k: round(v, 7) for k, v in dc_diffs.items()}),
        perm_Pi=dict(max_diff=round(pi_max, 7), detail={k: round(v, 7) for k, v in pi_diffs.items()}),
        rot_Q=dict(max_diff=round(q_max, 7), detail={k: round(v, 7) for k, v in q_diffs.items()}),
        shared_kv_separation=shared_kv_info,
    )


@torch.no_grad()
def run_local_sym(pack_dir: str, out_json: str, require_both: bool = True) -> Dict[str, Any]:
    """Run the fast Mac CPU local certification gate (< 20s)."""
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    math_res = run_math_scorer_unit_test()
    lp = load_local_pack_weights(pack_dir)
    tc_res = _verify_tree_core_symmetry(lp, dev)
    hss_res = _verify_head_skeleton_symmetry(lp, dev)

    tc_ok = bool(tc_res.get("pass_all", False))
    hss_ok = bool(hss_res.get("pass_all", False))
    if require_both:
        pass_all = bool(math_res["pass"] and tc_ok and hss_ok)
    else:
        pass_all = bool(math_res["pass"] and (tc_ok or not tc_res.get("available")) and (hss_ok or not hss_res.get("available")))

    res = dict(
        mode="local_sym",
        pass_all=pass_all,
        math_scorer_unit_test=math_res,
        tree_core=tc_res,
        head_static_skeleton=hss_res,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json + ".tmp", "w") as f:
        json.dump(res, f, indent=2)
    os.replace(out_json + ".tmp", out_json)

    print(
        f"[Local Sym Gate] PASS={pass_all} | math_unit={math_res['pass']} | "
        f"tree_core={tc_ok} (avail={tc_res.get('available')}) | "
        f"head_skeleton={hss_ok} (avail={hss_res.get('available')}) | {res['elapsed_sec']}s",
        flush=True,
    )
    if not pass_all:
        print(json.dumps(res, indent=2), flush=True)
        if require_both:
            sys.exit(1)
    return res


# =============================================================================
# 4. Cluster 5-Gate Real-Model Certifier & 3-Level Causal Knock-Out Lab
# =============================================================================
def _check_shard_nans(rp: Dict[str, Any], is_heads_shard: bool = False) -> Tuple[bool, List[str]]:
    """Return `(has_unexpected_nan, bad_keys)`.
    For `heads_*.pt`, `head_alpha_mean_f32`/`head_beta_mean_f32` legitimately store NaN on Full-Attention
    heads (which lack DeltaNet alpha/beta doors) — strictly verify ALL DeltaNet entries are finite!
    """
    bad_keys: List[str] = []
    dn_mask = None
    if is_heads_shard:
        hm = rp.get("head_meta") or rp.get("heads_meta")
        if isinstance(hm, list) and len(hm) > 0:
            dn_mask = torch.tensor(["full" not in str(h.get("kind", "")) for h in hm], dtype=torch.bool)
    for k, v in rp.items():
        if not (isinstance(v, torch.Tensor) and v.is_floating_point()):
            continue
        if is_heads_shard and k in ("head_alpha_mean_f32", "head_beta_mean_f32") and dn_mask is not None and v.shape[0] == dn_mask.numel():
            sub = v[dn_mask]
            if bool(torch.isnan(sub).any().item()) or bool(torch.isinf(sub).any().item()):
                bad_keys.append(k)
        else:
            if bool(torch.isnan(v).any().item()) or bool(torch.isinf(v).any().item()):
                bad_keys.append(k)
    return (len(bad_keys) > 0), bad_keys


def _get_skip_parents_and_vetoes(
    rp: Dict[str, Any],
    src_rung: int,
    k: int,
    M: int,
) -> Tuple[List[List[int]], List[List[int]], bool]:
    """Extract per-child top-k skip Parents and skip Vetoes strictly from `src_rung`.
    Supports BOTH the unified multi-layer skip format AND legacy `global_parent_*` format.
    Returns `(parents_per_child, vetoes_per_child, has_vetoes)`.
    """
    # Align with `@compiler` #15 schema (`skip_total_parent_*`, `skip_parent_open_*`, `skip_parent_veto_*`)
    # plus legacy `global_parent_*` fallback!
    gp_r = _extract_tensor_any(rp, ("skip_total_parent_rungs", "skip_parent_open_rungs", "skip_parent_rungs", "global_parent_rungs"))
    gp_i = _extract_tensor_any(rp, ("skip_total_parent_idx", "skip_parent_open_idx", "skip_parent_idx", "global_parent_idx"))
    gp_v = _extract_tensor_any(rp, ("skip_total_parent_val", "skip_parent_open_val", "skip_parent_val", "global_parent_val"))

    gv_r = _extract_tensor_any(rp, ("skip_parent_veto_rungs", "skip_veto_rungs", "global_veto_rungs"))
    gv_i = _extract_tensor_any(rp, ("skip_parent_veto_idx", "skip_veto_idx", "global_veto_idx"))
    gv_v = _extract_tensor_any(rp, ("skip_parent_veto_val", "skip_veto_val", "global_veto_val"))

    # Also support per-source-rung dicts if compiler stores `skip_by_src[src_rung]`
    if gp_r is None and isinstance(rp.get("skip_by_src"), dict) and src_rung in rp["skip_by_src"]:
        sub = rp["skip_by_src"][src_rung]
        pi = sub["parent_idx"].long()
        vi = sub.get("veto_idx")
        p_lists = [pi[c, :k].tolist() for c in range(M)]
        if vi is not None:
            v_lists = [vi[c, :k].long().tolist() for c in range(M)]
            return p_lists, v_lists, True
        return p_lists, [[] for _ in range(M)], False

    p_lists: List[List[int]] = [[] for _ in range(M)]
    v_lists: List[List[int]] = [[] for _ in range(M)]
    if gp_r is not None and gp_i is not None:
        gp_r_l = gp_r.long()
        gp_i_l = gp_i.long()
        gp_v_f = gp_v.float() if gp_v is not None else torch.ones_like(gp_i_l, dtype=torch.float32)
        for c in range(M):
            mask = (gp_r_l[c] == src_rung) & (gp_i_l[c] >= 0) & (gp_i_l[c] < M) & (gp_v_f[c] > 0)
            if bool(mask.any().item()):
                idxs = gp_i_l[c][mask]
                vals = gp_v_f[c][mask]
                ord_ = torch.argsort(vals, descending=True)
                p_lists[c] = idxs[ord_[:k]].tolist()

    has_vetoes = False
    if gv_r is not None and gv_i is not None:
        gv_r_l = gv_r.long()
        gv_i_l = gv_i.long()
        gv_v_f = gv_v.float().abs() if gv_v is not None else torch.ones_like(gv_i_l, dtype=torch.float32)
        for c in range(M):
            mask = (gv_r_l[c] == src_rung) & (gv_i_l[c] >= 0) & (gv_i_l[c] < M) & (gv_v_f[c] > 0)
            if bool(mask.any().item()):
                idxs = gv_i_l[c][mask]
                vals = gv_v_f[c][mask]
                ord_ = torch.argsort(vals, descending=True)
                v_lists[c] = idxs[ord_[:k]].tolist()
                has_vetoes = True

    return p_lists, v_lists, has_vetoes


@torch.no_grad()
def _forward_layer_range(
    text_model: nn.Module,
    cfg: Any,
    h_in: torch.Tensor,  # (B, T, D) on dev
    start_rung: int,
    end_rung: int,       # inclusive; returns post-attn (g_pre, u_pre, a) at `end_rung`
    text_pos: torch.Tensor,
    pos_emb: Tuple[torch.Tensor, torch.Tensor],
    masks: Dict[str, Any],
    chunk_b: int = 15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Propagate `h_in` cleanly through frozen layers `start_rung..end_rung` and return `(g_pre, u_pre, a)` at `end_rung`."""
    B_tot = h_in.shape[0]
    g_out, u_out, a_out = [], [], []
    for st in range(0, B_tot, chunk_b):
        ed = min(B_tot, st + chunk_b)
        bb = ed - st
        hb = h_in[st:ed]
        for r in range(start_rung, end_rung + 1):
            blk = text_model.layers[r]
            ltype = cfg.layer_types[r]
            hn = blk.input_layernorm(hb)
            if ltype == "linear_attention":
                hm = blk.linear_attn(hidden_states=hn, cache_params=None, attention_mask=masks["linear_attention"])
            else:
                hm, _ = blk.self_attn(
                    hidden_states=hn,
                    attention_mask=masks["full_attention"],
                    position_ids=text_pos[:bb],
                    past_key_values=None,
                    position_embeddings=(pos_emb[0][:bb], pos_emb[1][:bb]),
                )
            hpa = hb + hm
            u = blk.post_attention_layernorm(hpa)
            gp = blk.mlp.gate_proj(u)
            up = blk.mlp.up_proj(u)
            ac = F.silu(gp) * up
            if r == end_rung:
                g_out.append(gp[:, 1:, :].float())
                u_out.append(up[:, 1:, :].float())
                a_out.append(ac[:, 1:, :].float())
            else:
                hb = hpa + blk.mlp.down_proj(ac)
    return torch.cat(g_out, dim=0), torch.cat(u_out, dim=0), torch.cat(a_out, dim=0)


@torch.no_grad()
def _run_crossword_head_knockout(
    text_model: nn.Module,
    cfg: Any,
    map_dir: str,
    prompts: List[Dict[str, Any]],
    dev: torch.device,
    k_src: int = 8,
    n_heads_test: int = 16,
    heads_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Level 3C: Cross-Word Head-Mediated Causal Knock-Outs (`Early-word Switch -> Pointer Head -> Late-word Switch`).

    Silences predicted upstream source switches ONLY at earlier token positions (`0..T-2`, NEVER at `T-1`!)
    so ANY measured shift in the target Pointer Head's output at `T-1` OR in the predicted downstream
    child switch at `T-1` is 100% causally cross-word!
    """
    candidates_h = [heads_file] if heads_file else []
    candidates_h.extend(["heads_336.pt"])
    heads_path = None
    for cf in candidates_h:
        if cf and os.path.exists(os.path.join(map_dir, cf)):
            heads_path = os.path.join(map_dir, cf)
            break
    if heads_path is None:
        return {
            "available": False,
            "reason": "heads shard not present (legacy switch-only tree map)",
            "n_chains_tested": 0,
            "summary": {},
            "by_head": [],
        }

    hp = torch.load(heads_path, map_location="cpu", weights_only=False)
    # Align with `@compiler` #15 schema (`head_src_switch_*`, `head_to_switch_*`, `head_meta` with `local_head`)
    src_rungs = _extract_tensor_any(hp, ("head_src_switch_rungs", "src_switch_rungs", "in_switch_rungs"))
    src_idx = _extract_tensor_any(hp, ("head_src_switch_idx", "src_switch_idx", "in_switch_idx"))
    src_val = _extract_tensor_any(hp, ("head_src_switch_val", "src_switch_val", "in_switch_val"))
    dst_rungs = _extract_tensor_any(hp, ("head_to_switch_rungs", "dst_switch_rungs", "out_switch_rungs"))
    dst_idx = _extract_tensor_any(hp, ("head_to_switch_idx", "dst_switch_idx", "out_switch_idx"))
    dst_val = _extract_tensor_any(hp, ("head_to_switch_total", "head_to_switch_open", "dst_switch_val", "out_switch_val"))
    head_meta = hp.get("head_meta") or hp.get("heads_meta") or hp.get("meta")

    if src_rungs is None or src_idx is None or dst_rungs is None or dst_idx is None or head_meta is None:
        return {
            "available": False,
            "reason": f"Missing Switch->Head->Switch edge tensors in heads_336.pt (keys={list(hp.keys())})",
            "n_chains_tested": 0,
            "summary": {},
            "by_head": [],
        }

    n_heads_tot = len(head_meta)
    M = int(text_model.layers[0].mlp.down_proj.in_features)
    n_rungs = len(text_model.layers)

    # Load per-rung write energy for matched-energy random source controls
    rung_we: Dict[int, np.ndarray] = {}
    rung_rank_order: Dict[int, np.ndarray] = {}
    rung_rank_of: Dict[int, np.ndarray] = {}
    for r in range(n_rungs):
        sp = os.path.join(map_dir, f"rung_{r:02d}.pt")
        if os.path.exists(sp):
            sh = torch.load(sp, map_location="cpu", weights_only=False)
            we = _extract_tensor_any(sh, ("neuron_write_energy_f32", "write_energy_f32", "neuron_rms_f32"))
            if we is not None:
                arr = we.float().numpy()
                ord_ = np.argsort(arr)
                rk = np.empty(M, dtype=np.int64)
                rk[ord_] = np.arange(M)
                rung_we[r] = arr
                rung_rank_order[r] = ord_
                rung_rank_of[r] = rk
            del sh

    # Pick top `n_heads_test` heads spanning both Full-Attention and Gated DeltaNet with strongest src & dst edges
    # (strictly layers >= 2 and <= n_rungs - 2 so both upstream source and downstream child exist!)
    cand_heads = []
    for hi, hm in enumerate(head_meta):
        hr = int(hm["rung"] if "rung" in hm else hm["layer"])
        kind = str(hm.get("kind", cfg.layer_types[hr]))
        h_local = int(hm["local_head"] if "local_head" in hm else (hm["head"] if "head" in hm else hm["head_idx"]))
        if hr < 2 or hr > n_rungs - 2:
            continue
        sr_h = src_rungs[hi].long()
        si_h = src_idx[hi].long()
        sv_h = src_val[hi].float().abs() if src_val is not None else torch.ones_like(si_h, dtype=torch.float32)
        dr_h = dst_rungs[hi].long()
        di_h = dst_idx[hi].long()
        dv_h = dst_val[hi].float().abs() if dst_val is not None else torch.ones_like(di_h, dtype=torch.float32)
        s_valid = (sr_h >= 0) & (sr_h < hr) & (si_h >= 0) & (si_h < M) & (sv_h > 0)
        d_valid = (dr_h >= hr) & (dr_h < n_rungs) & (di_h >= 0) & (di_h < M) & (dv_h > 0)
        if int(s_valid.sum().item()) >= 4 and int(d_valid.sum().item()) >= 1:
            score = float(sv_h[s_valid][:k_src].sum().item() * dv_h[d_valid][:4].sum().item())
            cand_heads.append((score, hi, hr, kind, h_local))
    cand_heads.sort(key=lambda x: x[0], reverse=True)
    # Balance Full-Attention and DeltaNet heads cleanly
    fa_cands = [x for x in cand_heads if "full" in x[3]]
    dn_cands = [x for x in cand_heads if "full" not in x[3]]
    selected = fa_cands[: n_heads_test // 2] + dn_cands[: n_heads_test - min(len(fa_cands), n_heads_test // 2)]
    if len(selected) < n_heads_test:
        used = {x[1] for x in selected}
        for x in cand_heads:
            if x[1] not in used and len(selected) < n_heads_test:
                selected.append(x)
                used.add(x[1])

    # Build real prompts from Holdout encyclopedia + open-book twins (strictly real cross-word recall!)
    prompt_seqs = []
    for it in prompts[:12]:
        prompt_seqs.append(it["closed_real_ids"])
        prompt_seqs.append(it["open_novel_ids"])

    def _capture_head_and_children(
        ids_list: List[List[int]],
        target_layer: int,
        target_kind: str,
        target_h: int,
        child_specs: List[Tuple[int, int]],
        silence_src_by_layer: Optional[Dict[int, List[int]]] = None,
        neutralize_target_head: bool = False,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Run exact forward passes with optional early-token-only switch silencing (`0..T-2` ONLY!)."""
        head_outs: List[torch.Tensor] = []
        child_acts: List[torch.Tensor] = []
        child_layers = sorted({r for r, _ in child_specs})
        for ids in ids_list:
            T_len = len(ids)
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            cap_h_pre = {}
            cap_child = {}
            hooks = []

            if silence_src_by_layer:
                for sr, n_list in silence_src_by_layer.items():
                    blk_s = text_model.layers[sr]
                    mask_vec = torch.ones(M, dtype=blk_s.mlp.down_proj.weight.dtype, device=dev)
                    mask_vec[torch.tensor(n_list, dtype=torch.long, device=dev)] = 0.0
                    def _sil_early(m, inp, mv=mask_vec, tlen=T_len):
                        a = inp[0].clone()
                        # STRICTLY silence ONLY earlier words `0..T-2` — NEVER the final word `T-1`!
                        a[:, : tlen - 1, :] = a[:, : tlen - 1, :] * mv.view(1, 1, -1)
                        return (a,)
                    hooks.append(blk_s.mlp.down_proj.register_forward_pre_hook(_sil_early))

            blk_t = text_model.layers[target_layer]
            if "full" in target_kind:
                hd = int(blk_t.self_attn.head_dim)
                def _cap_or_neut_fa(m, inp, hi=target_h, hd_=hd, do_neut=neutralize_target_head):
                    pre = inp[0]
                    cap_h_pre["v"] = pre[0, -1, hi * hd_ : (hi + 1) * hd_].detach().float().cpu()
                    if do_neut:
                        t = pre.clone()
                        t[:, :, hi * hd_ : (hi + 1) * hd_] = 0.0
                        return (t,)
                hooks.append(blk_t.self_attn.o_proj.register_forward_pre_hook(_cap_or_neut_fa))
            else:
                hv = int(blk_t.linear_attn.head_v_dim)
                def _cap_or_neut_dn(m, inp, hi=target_h, hv_=hv, do_neut=neutralize_target_head):
                    pre = inp[0]
                    cap_h_pre["v"] = pre[0, -1, hi * hv_ : (hi + 1) * hv_].detach().float().cpu()
                    if do_neut:
                        t = pre.clone()
                        t[:, :, hi * hv_ : (hi + 1) * hv_] = 0.0
                        return (t,)
                hooks.append(blk_t.linear_attn.out_proj.register_forward_pre_hook(_cap_or_neut_dn))

            for cr in child_layers:
                blk_c = text_model.layers[cr]
                def _cap_c(m, inp, rr=cr):
                    cap_child[rr] = inp[0][0, -1, :].detach().float().cpu()
                hooks.append(blk_c.mlp.down_proj.register_forward_pre_hook(_cap_c))

            try:
                _ = text_model(input_ids=x, use_cache=False)
            finally:
                for hk in hooks:
                    hk.remove()

            head_outs.append(cap_h_pre["v"])
            child_acts.append(torch.tensor([float(cap_child[cr][ci].item()) for cr, ci in child_specs], dtype=torch.float32))
        return head_outs, child_acts

    by_head = []
    h_pred_list, h_rand_list = [], []
    c_pred_list, c_rand_list = [], []
    d_pred_list, d_rand_list = [], []

    for rank_pos, (_, hi, hr, kind, h_local) in enumerate(selected):
        sr_h = src_rungs[hi].long()
        si_h = src_idx[hi].long()
        sv_h = src_val[hi].float().abs() if src_val is not None else torch.ones_like(si_h, dtype=torch.float32)
        s_valid = (sr_h >= 0) & (sr_h < hr) & (si_h >= 0) & (si_h < M) & (sv_h > 0)
        s_ord = torch.argsort(sv_h[s_valid], descending=True)[:k_src]
        pred_srcs = list(zip(sr_h[s_valid][s_ord].tolist(), si_h[s_valid][s_ord].tolist()))

        dr_h = dst_rungs[hi].long()
        di_h = dst_idx[hi].long()
        dv_h = dst_val[hi].float().abs() if dst_val is not None else torch.ones_like(di_h, dtype=torch.float32)
        d_valid = (dr_h >= hr) & (dr_h < n_rungs) & (di_h >= 0) & (di_h < M) & (dv_h > 0)
        d_ord = torch.argsort(dv_h[d_valid], descending=True)[:4]
        pred_dsts = list(zip(dr_h[d_valid][d_ord].tolist(), di_h[d_valid][d_ord].tolist()))

        # Build matched-energy random source switches in the EXACT same source layers!
        pred_src_by_layer: Dict[int, List[int]] = {}
        rand_src_by_layer: Dict[int, List[int]] = {}
        for sr, si in pred_srcs:
            pred_src_by_layer.setdefault(sr, []).append(si)
        for sr, sil in pred_src_by_layer.items():
            excl = set(sil)
            rl = []
            for j_idx, si in enumerate(sil):
                if sr in rung_rank_of:
                    rk = (int(rung_rank_of[sr][si]) + 197 + rank_pos * 11 + j_idx * 3) % M
                    while int(rung_rank_order[sr][rk]) in excl or int(rung_rank_order[sr][rk]) in rl:
                        rk = (rk + 1) % M
                    rl.append(int(rung_rank_order[sr][rk]))
                else:
                    cand = (si + 257 + rank_pos * 13) % M
                    while cand in excl or cand in rl:
                        cand = (cand + 1) % M
                    rl.append(cand)
            rand_src_by_layer[sr] = rl

        # Also build matched-energy random downstream children in the exact same destination layers (for direct Head->Child test!)
        rand_dsts: List[Tuple[int, int]] = []
        dst_excl = set(pred_dsts)
        for j_idx, (cr, ci) in enumerate(pred_dsts):
            if cr in rung_rank_of:
                rk = (int(rung_rank_of[cr][ci]) + 211 + rank_pos * 17 + j_idx * 5) % M
                while (cr, int(rung_rank_order[cr][rk])) in dst_excl or (cr, int(rung_rank_order[cr][rk])) in rand_dsts:
                    rk = (rk + 1) % M
                rand_dsts.append((cr, int(rung_rank_order[cr][rk])))
            else:
                rand_dsts.append((cr, (ci + 313 + j_idx) % M))

        all_child_specs = pred_dsts + rand_dsts
        n_pd = len(pred_dsts)

        base_h, base_c = _capture_head_and_children(prompt_seqs, hr, kind, h_local, all_child_specs)
        pred_h, pred_c = _capture_head_and_children(prompt_seqs, hr, kind, h_local, all_child_specs, silence_src_by_layer=pred_src_by_layer)
        rand_h, rand_c = _capture_head_and_children(prompt_seqs, hr, kind, h_local, all_child_specs, silence_src_by_layer=rand_src_by_layer)
        _, neut_c = _capture_head_and_children(prompt_seqs, hr, kind, h_local, all_child_specs, neutralize_target_head=True)

        # Relative L2 shift on Head output at T-1 (cross-word!)
        bh_stack = torch.stack(base_h, dim=0)  # (N, hd)
        ph_stack = torch.stack(pred_h, dim=0)
        rh_stack = torch.stack(rand_h, dim=0)
        base_h_norm = bh_stack.norm(dim=-1).clamp_min(1e-6)
        h_shift_pred = float(((ph_stack - bh_stack).norm(dim=-1) / base_h_norm).mean().item())
        h_shift_rand = float(((rh_stack - bh_stack).norm(dim=-1) / base_h_norm).mean().item())

        # Relative L2 shift on predicted downstream child switches at T-1 (cross-word!)
        bc_stack = torch.stack(base_c, dim=0)  # (N, 2*n_pd)
        pc_stack = torch.stack(pred_c, dim=0)
        rc_stack = torch.stack(rand_c, dim=0)
        nc_stack = torch.stack(neut_c, dim=0)
        bc_rms = bc_stack.pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        c_shift_pred = float(((pc_stack[:, :n_pd] - bc_stack[:, :n_pd]).pow(2).mean(dim=0).sqrt() / bc_rms[:n_pd]).mean().item())
        c_shift_rand = float(((rc_stack[:, :n_pd] - bc_stack[:, :n_pd]).pow(2).mean(dim=0).sqrt() / bc_rms[:n_pd]).mean().item())

        # Direct Head -> Child shift when neutralizing Head h: predicted children vs matched-energy random children!
        d_shift_pred = float(((nc_stack[:, :n_pd] - bc_stack[:, :n_pd]).pow(2).mean(dim=0).sqrt() / bc_rms[:n_pd]).mean().item())
        d_shift_rand = float(((nc_stack[:, n_pd:] - bc_stack[:, n_pd:]).pow(2).mean(dim=0).sqrt() / bc_rms[n_pd:]).mean().item())

        h_pred_list.append(h_shift_pred); h_rand_list.append(h_shift_rand)
        c_pred_list.append(c_shift_pred); c_rand_list.append(c_shift_rand)
        d_pred_list.append(d_shift_pred); d_rand_list.append(d_shift_rand)
        by_head.append(dict(
            layer=hr, kind=kind, head=h_local,
            head_shift_pred=round(h_shift_pred, 5),
            head_shift_rand=round(h_shift_rand, 5),
            child_shift_pred=round(c_shift_pred, 5),
            child_shift_rand=round(c_shift_rand, 5),
            direct_head_to_child_pred=round(d_shift_pred, 5),
            direct_head_to_child_rand=round(d_shift_rand, 5),
        ))

    if not by_head:
        return {"available": True, "n_chains_tested": 0, "summary": {}, "by_head": []}

    hp_a, hr_a = np.asarray(h_pred_list), np.asarray(h_rand_list)
    cp_a, cr_a = np.asarray(c_pred_list), np.asarray(c_rand_list)
    dp_a, dr_a = np.asarray(d_pred_list), np.asarray(d_rand_list)
    return dict(
        available=True,
        n_chains_tested=len(by_head),
        summary=dict(
            head_shift_predicted_med=round(float(np.median(hp_a)), 5),
            head_shift_random_med=round(float(np.median(hr_a)), 5),
            head_shift_winrate=round(float(np.mean(hp_a > hr_a)), 4),
            child_shift_predicted_med=round(float(np.median(cp_a)), 5),
            child_shift_random_med=round(float(np.median(cr_a)), 5),
            child_shift_winrate=round(float(np.mean(cp_a > cr_a)), 4),
            head_to_child_direct_predicted_med=round(float(np.median(dp_a)), 5),
            head_to_child_direct_random_med=round(float(np.median(dr_a)), 5),
            head_to_child_direct_winrate=round(float(np.mean(dp_a > dr_a)), 4),
        ),
        by_head=by_head,
    )


@torch.no_grad()
def _run_h2h_bridge_knockouts(
    text_model: nn.Module,
    cfg: Any,
    skeleton_dict: Dict[str, Any],
    prompts: List[Dict[str, Any]],
    dev: torch.device,
    n_bridges: int = 16,
) -> Dict[str, Any]:
    """Level 3D: Direct Head-to-Head Wire Bridge Causal Knock-Out Audit!

    Tests whether the top frozen-weight H2H direct wire bridges discovered in `head_static_skeleton.json`
    (e.g. `L01_DNh07 -> L02_DNh12`, `L01_DNh07 -> L04_DNh12`, `L08_DNh06 -> L17_DNh12`) are CAUSALLY real:
    zeroing the predicted source head `h1` must shift destination head `h2`'s live output vector on real
    Holdout prompts far more than zeroing a matched-layer control head in `h1`'s own layer!
    """
    bridges = skeleton_dict.get("top_100_h2h_bridges") or []
    heads_list = skeleton_dict.get("heads") or []
    if not bridges or not heads_list:
        return {"available": False, "n_bridges_tested": 0, "summary": {}, "by_bridge": []}

    id_to_meta = {h["id"]: h for h in heads_list}
    # Select top bridges including both top-8 overall + up to 8 multi-layer skip bridges (dst_rung - src_rung >= 2)
    top_sel: List[Dict[str, Any]] = []
    seen_pairs = set()
    for b in bridges:
        if len(top_sel) >= n_bridges // 2:
            break
        pair = (b["src"], b["dst"])
        if pair not in seen_pairs and b["src"] in id_to_meta and b["dst"] in id_to_meta:
            top_sel.append(b)
            seen_pairs.add(pair)
    for b in bridges:
        if len(top_sel) >= n_bridges:
            break
        pair = (b["src"], b["dst"])
        if (b["dst_rung"] - b["src_rung"] >= 2) and pair not in seen_pairs and b["src"] in id_to_meta and b["dst"] in id_to_meta:
            top_sel.append(b)
            seen_pairs.add(pair)
    for b in bridges:
        if len(top_sel) >= n_bridges:
            break
        pair = (b["src"], b["dst"])
        if pair not in seen_pairs and b["src"] in id_to_meta and b["dst"] in id_to_meta:
            top_sel.append(b)
            seen_pairs.add(pair)

    # Also ensure key mid-to-late encyclopedia / late-cascade bridges if present in top_100
    prompt_seqs = [it["closed_real_ids"] for it in prompts[:8]] + [it["open_novel_ids"] for it in prompts[:8]]

    def _run_with_head_zero(
        src_r: int, src_kind: str, src_h: Optional[int],
        dst_r: int, dst_kind: str, dst_h: int,
    ) -> torch.Tensor:
        outs = []
        for ids in prompt_seqs:
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            cap = {}
            hooks = []
            if src_h is not None:
                blk_s = text_model.layers[src_r]
                if "full" in src_kind:
                    hd_s = int(blk_s.self_attn.head_dim)
                    def _z_fa(m, inp, hi=src_h, hd_=hd_s):
                        t = inp[0].clone()
                        t[:, :, hi * hd_ : (hi + 1) * hd_] = 0.0
                        return (t,)
                    hooks.append(blk_s.self_attn.o_proj.register_forward_pre_hook(_z_fa))
                else:
                    hv_s = int(blk_s.linear_attn.head_v_dim)
                    def _z_dn(m, inp, hi=src_h, hv_=hv_s):
                        t = inp[0].clone()
                        t[:, :, hi * hv_ : (hi + 1) * hv_] = 0.0
                        return (t,)
                    hooks.append(blk_s.linear_attn.out_proj.register_forward_pre_hook(_z_dn))

            blk_d = text_model.layers[dst_r]
            if "full" in dst_kind:
                hd_d = int(blk_d.self_attn.head_dim)
                def _c_fa(m, inp, hi=dst_h, hd_=hd_d):
                    cap["v"] = inp[0][0, :, hi * hd_ : (hi + 1) * hd_].detach().float().cpu()
                hooks.append(blk_d.self_attn.o_proj.register_forward_pre_hook(_c_fa))
            else:
                hv_d = int(blk_d.linear_attn.head_v_dim)
                def _c_dn(m, inp, hi=dst_h, hv_=hv_d):
                    cap["v"] = inp[0][0, :, hi * hv_ : (hi + 1) * hv_].detach().float().cpu()
                hooks.append(blk_d.linear_attn.out_proj.register_forward_pre_hook(_c_dn))

            try:
                _ = text_model(input_ids=x, use_cache=False)
            finally:
                for hk in hooks:
                    hk.remove()
            outs.append(cap["v"])  # (T, hd)
        return torch.cat(outs, dim=0)  # (sum_T, hd)

    # Precompute live per-head output RMS for every needed source layer on the baseline prompts (`@skeleton` #50!)
    # so same-layer controls match LIVE output loudness (not just static O_norm!).
    needed_src_layers = sorted({int(id_to_meta[b["src"]]["rung"]) for b in top_sel})
    live_head_rms: Dict[Tuple[int, int], float] = {}
    for sr_l in needed_src_layers:
        blk_s = text_model.layers[sr_l]
        is_fa = hasattr(blk_s, "self_attn")
        hd_s = int(blk_s.self_attn.head_dim) if is_fa else int(blk_s.linear_attn.head_v_dim)
        Wo_s = (blk_s.self_attn.o_proj.weight if is_fa else blk_s.linear_attn.out_proj.weight).detach().float()
        H_s = Wo_s.shape[1] // hd_s
        Wo_h = Wo_s.view(-1, H_s, hd_s)  # (D, H, hd)
        sq_acc = torch.zeros(H_s, dtype=torch.float64)
        nt_s = 0
        for ids in prompt_seqs:
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            cap_s = {}
            def _cap_all(m, inp):
                cap_s["pre"] = inp[0][0].detach().float()  # (T, H*hd)
            hk = (blk_s.self_attn.o_proj if is_fa else blk_s.linear_attn.out_proj).register_forward_pre_hook(_cap_all)
            try:
                _ = text_model(input_ids=x, use_cache=False)
            finally:
                hk.remove()
            pre_h = cap_s["pre"].view(-1, H_s, hd_s)  # (T, H, hd)
            # Exact per-head 2048-D live output L2 norm squared: sum_d (Wo_h[:, h, :] @ pre_h[t, h, :])^2
            ho = torch.einsum("dhk,thk->thd", Wo_h.to(dev), pre_h)  # (T, H, D)
            sq_acc += ho.pow(2).sum(dim=(0, 2)).double().cpu()
            nt_s += int(pre_h.shape[0])
        rms_vec = (sq_acc / float(max(1, nt_s))).sqrt()
        for hi_s in range(H_s):
            live_head_rms[(sr_l, hi_s)] = float(rms_vec[hi_s].item())

    by_bridge = []
    pred_shifts, ctrl_shifts, norm_adj_ratios = [], [], []
    # Cache baselines per destination head to avoid duplicate forward passes!
    base_cache: Dict[str, torch.Tensor] = {}

    for b_idx, b in enumerate(top_sel):
        sm = id_to_meta[b["src"]]
        dm = id_to_meta[b["dst"]]
        sr, sk, sh = int(sm["rung"]), str(sm["kind"]), int(sm["head"])
        dr, dk, dh = int(dm["rung"]), str(dm["kind"]), int(dm["head"])

        if b["dst"] not in base_cache:
            base_cache[b["dst"]] = _run_with_head_zero(sr, sk, None, dr, dk, dh)
        base_v = base_cache[b["dst"]]
        base_rms = float(base_v.pow(2).mean().sqrt().clamp_min(1e-6).item())

        # Matched-LIVE-RMS same-layer control head in `sr` (not `sh`, not itself a top-100 bridge to `dst`!)
        top_srcs_for_dst = {bb["src"] for bb in bridges if bb["dst"] == b["dst"]}
        sh_live = live_head_rms.get((sr, sh), 1.0)
        same_layer_cands = [
            hh for hh in heads_list
            if int(hh["rung"]) == sr and int(hh["head"]) != sh and hh["id"] not in top_srcs_for_dst
        ]
        if not same_layer_cands:
            same_layer_cands = [hh for hh in heads_list if int(hh["rung"]) == sr and int(hh["head"]) != sh]
        same_layer_cands.sort(key=lambda hh: abs(live_head_rms.get((sr, int(hh["head"])), 1.0) - sh_live))
        ctrl_h = int(same_layer_cands[0]["head"])
        ctrl_live = live_head_rms.get((sr, ctrl_h), 1.0)

        pred_v = _run_with_head_zero(sr, sk, sh, dr, dk, dh)
        ctrl_v = _run_with_head_zero(sr, sk, ctrl_h, dr, dk, dh)

        s_pred = float((pred_v - base_v).pow(2).mean().sqrt().item()) / base_rms
        s_ctrl = float((ctrl_v - base_v).pow(2).mean().sqrt().item()) / base_rms
        adj_ratio = (s_pred / max(sh_live, 1e-6)) / max(s_ctrl / max(ctrl_live, 1e-6), 1e-6)
        pred_shifts.append(s_pred)
        ctrl_shifts.append(s_ctrl)
        norm_adj_ratios.append(adj_ratio)
        by_bridge.append(dict(
            src=b["src"], dst=b["dst"],
            src_rung=sr, dst_rung=dr, skip_dist=dr - sr,
            static_h2h_total=b.get("total"),
            src_live_rms=round(sh_live, 5),
            ctrl_head=int(ctrl_h),
            ctrl_live_rms=round(ctrl_live, 5),
            dst_rel_shift_pred=round(s_pred, 5),
            dst_rel_shift_ctrl=round(s_ctrl, 5),
            ratio=round(s_pred / max(s_ctrl, 1e-6), 3),
            live_norm_adjusted_ratio=round(adj_ratio, 3),
            pred_beats_ctrl=bool(s_pred > s_ctrl),
            pred_beats_ctrl_norm_adjusted=bool(adj_ratio > 1.0),
        ))

    pa, ca, na = np.asarray(pred_shifts), np.asarray(ctrl_shifts), np.asarray(norm_adj_ratios)
    return dict(
        available=True,
        n_bridges_tested=len(by_bridge),
        summary=dict(
            pred_shift_med=round(float(np.median(pa)), 5),
            ctrl_shift_med=round(float(np.median(ca)), 5),
            ratio_med=round(float(np.median(pa / np.maximum(ca, 1e-6))), 3),
            pred_beats_ctrl_winrate=round(float(np.mean(pa > ca)), 4),
            live_norm_adjusted_ratio_med=round(float(np.median(na)), 3),
            live_norm_adjusted_winrate=round(float(np.mean(na > 1.0)), 4),
        ),
        by_bridge=by_bridge,
    )


@torch.no_grad()
def _l22_coarsen_cholesky_check(
    G_map: torch.Tensor,         # (M, M) map's Gram matrix `E[a a^T]` on dev
    A_real_test: torch.Tensor,   # (N_tok, M) held-out real L22 activations on dev
    Wd_l22: torch.Tensor,        # (d, M) frozen L22 down_proj weight on dev
    D_idx: List[int],
    K_idx: List[int],
    ridge: float = 1e-4,
    ridges_sweep: Sequence[float] = (1e-4, 1e-3, 1e-2),
) -> Dict[str, Any]:
    """Fast write-only Cholesky repair of a 25% cut using ONLY the Tree Map's Gram matrix,
    graded strictly on held-out real 5-suite Layer-22 MLP output recovery (`R^2`), including
    a 3-point ridge sweep `{1e-4, 1e-3, 1e-2}` to transparently separate finite-N conditioning!
    """
    K_t = torch.tensor(K_idx, dtype=torch.long, device=G_map.device)
    D_t = torch.tensor(D_idx, dtype=torch.long, device=G_map.device)

    G_kk_base = G_map.index_select(0, K_t).index_select(1, K_t).double()
    G_kd = G_map.index_select(0, K_t).index_select(1, D_t).double()
    diag_scale = float(G_kk_base.diagonal().mean().clamp_min(1e-12).item())

    Wd_f = Wd_l22.float()
    A_K = A_real_test[:, K_t].float()
    Y_true = A_real_test.float() @ Wd_f.T
    Y_zero = A_K @ Wd_f[:, K_t].T
    var_tot = float((Y_true - Y_true.mean(dim=0, keepdim=True)).pow(2).sum().item())
    mse_zero = float((Y_true - Y_zero).pow(2).sum().item())
    r2_zero = 1.0 - mse_zero / max(var_tot, 1e-12)

    ridge_sweep_r2: Dict[str, float] = {}
    r2_default = r2_zero
    dmg_default = 0.0
    for rg in ridges_sweep:
        G_kk = G_kk_base.clone()
        G_kk.diagonal().add_(float(rg) * diag_scale)
        L = torch.linalg.cholesky(G_kk)
        T_kd = torch.cholesky_solve(G_kd, L).float()
        Wd_K_rep = Wd_f[:, K_t] + Wd_f[:, D_t] @ T_kd.T
        Y_rep = A_K @ Wd_K_rep.T
        mse_rep = float((Y_true - Y_rep).pow(2).sum().item())
        r2_rep = 1.0 - mse_rep / max(var_tot, 1e-12)
        ridge_sweep_r2[f"{rg:.0e}"] = round(r2_rep, 5)
        if abs(rg - ridge) < 1e-12:
            r2_default = r2_rep
            dmg_default = (mse_zero - mse_rep) / max(mse_zero, 1e-12)

    best_r2 = max(ridge_sweep_r2.values()) if ridge_sweep_r2 else r2_default
    best_dmg = (best_r2 - r2_zero) / max(1.0 - r2_zero, 1e-12)
    return dict(
        cut_frac=round(len(D_idx) / float(len(D_idx) + len(K_idx)), 4),
        zero_cut_r2=round(r2_zero, 5),
        repaired_r2=round(r2_default, 5),
        damage_repaired_frac=round(dmg_default, 5),
        ridge_sweep_r2=ridge_sweep_r2,
        best_ridge_r2=round(best_r2, 5),
        best_ridge_damage_repaired_frac=round(best_dmg, 5),
    )


@torch.no_grad()
def _greedy_generate_short(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok: Any,
    ids: List[int],
    dev: torch.device,
    max_new: int = 6,
) -> str:
    cur = torch.tensor([ids], dtype=torch.long, device=dev)
    gen_ids = []
    for _ in range(max_new):
        out = text_model(input_ids=cur, use_cache=False)
        h_last = out.last_hidden_state[0, -1, :]
        nxt = int((h_last @ lm_head.weight.T).argmax().item())
        gen_ids.append(nxt)
        if nxt == tok.eos_token_id:
            break
        piece = tok.decode([nxt])
        if "\n" in piece and len(gen_ids) >= 2:
            break
        cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    return tok.decode(gen_ids, skip_special_tokens=True)


@torch.no_grad()
def _capture_mlp_acts_at_pos(
    text_model: nn.Module,
    token_ids: List[int],
    pos: int,
    dev: torch.device,
) -> torch.Tensor:
    n_blocks = len(text_model.layers)
    M = int(text_model.layers[0].mlp.down_proj.in_features)
    acts = torch.zeros((n_blocks, M), dtype=torch.float32)
    hooks = []
    for b, blk in enumerate(text_model.layers):
        def _hk(m, inp, bb=b):
            acts[bb] = inp[0][0, pos, :].detach().float().cpu()
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_hk))
    try:
        x = torch.tensor([token_ids], dtype=torch.long, device=dev)
        _ = text_model(input_ids=x, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return acts


@torch.no_grad()
def _collect_twin_switch_energies(
    text_model: nn.Module,
    twins: List[Dict[str, Any]],
    suites: Dict[str, List[Dict[str, Any]]],
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Collect read-only per-switch energies across Encyclopedia, Open-Book, Reasoning, and Everyday."""
    n_blocks = len(text_model.layers)
    M = int(text_model.layers[0].mlp.down_proj.in_features)
    ent_diff_e = torch.zeros((n_blocks, M), dtype=torch.float32)
    open_e = torch.zeros((n_blocks, M), dtype=torch.float32)
    reas_e = torch.zeros((n_blocks, M), dtype=torch.float32)
    ev_e = torch.zeros((n_blocks, M), dtype=torch.float32)

    for it in twins:
        ar_e = _capture_mlp_acts_at_pos(text_model, it["closed_real_ids"], it["entity_last_pos"], dev)
        an_e = _capture_mlp_acts_at_pos(text_model, it["closed_nonsense_ids"], it["entity_last_pos"], dev)
        ao_f = _capture_mlp_acts_at_pos(text_model, it["open_novel_ids"], it["on_final_pos"], dev)
        ent_diff_e += (ar_e - an_e).pow(2)
        open_e += ao_f.pow(2)
    n_t = float(max(1, len(twins)))
    ent_diff_e /= n_t
    open_e /= n_t

    n_r = 0
    for fam in ("logic", "math", "code"):
        for it in suites[fam]:
            a = _capture_mlp_acts_at_pos(text_model, it["ids"], it["final_pos"], dev)
            reas_e += a.pow(2)
            n_r += 1
    reas_e /= float(max(1, n_r))

    for it in suites["everyday"]:
        a = _capture_mlp_acts_at_pos(text_model, it["ids"], it["final_pos"], dev)
        ev_e += a.pow(2)
    ev_e /= float(max(1, len(suites["everyday"])))

    enc_ratio = ent_diff_e / (reas_e + open_e + ev_e + 1e-4)
    reas_ratio = reas_e / (ent_diff_e + 1e-4)
    is_enc = (ent_diff_e >= float(torch.quantile(ent_diff_e.reshape(-1), 0.98).item())) & (enc_ratio > 2.0)
    is_reas = (reas_e >= float(torch.quantile(reas_e.reshape(-1), 0.98).item())) & (reas_ratio > 2.0)
    is_ev = (ev_e >= float(torch.quantile(ev_e.reshape(-1), 0.98).item())) & (ev_e > 2.0 * ent_diff_e)
    return dict(is_enc=is_enc, is_reas=is_reas, is_ev=is_ev)


def _grade_tree_axes(
    map_dir: str,
    n_blocks: int,
    M: int,
    labels: Dict[str, torch.Tensor],
) -> Dict[str, Dict[str, float]]:
    """Grade intrinsic Tree Map axes vs human layer index on read-only Discovery or Holdout labels."""
    open_rate = torch.zeros((n_blocks, M), dtype=torch.float32)
    dag_rung = torch.zeros((n_blocks, M), dtype=torch.float32)
    parent_in = torch.zeros((n_blocks, M), dtype=torch.float32)
    veto_in = torch.zeros((n_blocks, M), dtype=torch.float32)
    twin_str = torch.zeros((n_blocks, M), dtype=torch.float32)
    rival_str = torch.zeros((n_blocks, M), dtype=torch.float32)
    child_fanout = torch.zeros((n_blocks, M), dtype=torch.float32)
    cone_coh = torch.zeros((n_blocks, M), dtype=torch.float32)
    has_native_dag = False

    for b in range(n_blocks):
        sp = os.path.join(map_dir, f"rung_{b:02d}.pt")
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        or_t = _extract_tensor_any(sh, ("neuron_open_rate_f32", "open_rate_f32"))
        if or_t is not None:
            open_rate[b] = or_t.float()
        cc_t = _extract_tensor_any(sh, ("neuron_cone_cohesion_f32", "cone_cohesion_f32"))
        if cc_t is not None:
            cone_coh[b] = cc_t.float()
        tw_t = _extract_tensor_any(sh, ("twin_top_val",))
        if tw_t is not None:
            twin_str[b] = tw_t[:, :8].float().clamp_min(0.0).mean(dim=1)
        rv_t = _extract_tensor_any(sh, ("rival_top_val",))
        if rv_t is not None:
            rival_str[b] = rv_t[:, :8].float().abs().mean(dim=1)
        po_t = _extract_tensor_any(sh, ("skip_total_parent_val", "skip_parent_open_val", "parent_open_val"))
        if po_t is not None:
            parent_in[b] = po_t[:, :8].float().clamp_min(0.0).mean(dim=1)
        pv_t = _extract_tensor_any(sh, ("skip_parent_veto_val", "parent_veto_val"))
        if pv_t is not None:
            veto_in[b] = pv_t[:, :8].float().abs().mean(dim=1)
        dr_t = _extract_tensor_any(sh, ("dag_rung_f32", "dag_rung", "tree_rung_f32"))
        if dr_t is not None:
            dag_rung[b] = dr_t.float()
            has_native_dag = True

        # Accumulate child fanout from skip/global parents
        gp_r = _extract_tensor_any(sh, ("skip_total_parent_rungs", "skip_parent_open_rungs", "skip_parent_rungs", "global_parent_rungs"))
        gp_i = _extract_tensor_any(sh, ("skip_total_parent_idx", "skip_parent_open_idx", "skip_parent_idx", "global_parent_idx"))
        gp_v = _extract_tensor_any(sh, ("skip_total_parent_val", "skip_parent_open_val", "skip_parent_val", "global_parent_val"))
        if b > 0 and gp_r is not None and gp_i is not None and gp_v is not None:
            gr, gi, gv = gp_r.long(), gp_i.long(), gp_v.float()
            valid = (gr >= 0) & (gr < b) & (gi >= 0) & (gi < M) & (gv > 0.0)
            if bool(valid.any().item()):
                flat = gr[valid] * M + gi[valid]
                child_fanout.view(-1).index_add_(0, flat, gv[valid])
            if not has_native_dag:
                # Continuous zero-cutoff DAG fallback for legacy map (for fair apples-to-apples grading!)
                pm = (gr[:, :8] >= 0) & (gr[:, :8] < b) & (gi[:, :8] >= 0) & (gi[:, :8] < M) & (gv[:, :8] > 0.0)
                pw = gv[:, :8].clamp_min(0.0) * pm.float()
                pws = pw.sum(dim=1)
                pd = dag_rung[gr[:, :8].clamp(0, max(0, b - 1)), gi[:, :8].clamp(0, M - 1)]
                mean_pd = torch.where(pws > 1e-8, (pd * pw).sum(dim=1) / pws.clamp_min(1e-8), torch.zeros(M))
                # Share vs root: total incoming weight / (1 + total incoming weight)
                share_in = pws / (pws + 1.0)
                dag_rung[b] = share_in * (mean_pd + 1.0)
        del sh

    layer_grid = torch.arange(n_blocks, dtype=torch.float32).view(n_blocks, 1).expand(n_blocks, M)
    early_mask = layer_grid <= (n_blocks * 5 // 8)  # 0..15 for 24 blocks, generalizes to any depth!
    is_enc, is_reas, is_ev = labels["is_enc"], labels["is_reas"], labels["is_ev"]

    axes = {
        "human_layer (-layer)": -layer_grid,
        "continuous_dag_rung": dag_rung,
        "tree_narrowness (-open_rate)": -open_rate,
        "tree_dead_end (-child_fanout)": -child_fanout,
        "tree_parent_in": parent_in,
        "tree_veto_in": veto_in,
        "tree_twin_str": twin_str,
        "tree_rival_str": rival_str,
        "tree_cone_cohesion": cone_coh,
    }
    out = {}
    for nm, g in axes.items():
        out[nm] = dict(
            auc_all_enc_vs_reas=_auroc_torch(g[is_enc], g[is_reas]),
            auc_all_enc_vs_ev=_auroc_torch(g[is_enc], g[is_ev]),
            auc_early_enc_vs_reas=_auroc_torch(g[is_enc & early_mask], g[is_reas & early_mask]),
            auc_early_enc_vs_ev=_auroc_torch(g[is_enc & early_mask], g[is_ev & early_mask]),
        )
    return out


@torch.no_grad()
def run_cluster_5gate(
    model_path: str,
    mode_dirs: Dict[str, str],
    eval_bundle_path: str,
    out_json: str,
    skeleton_json: str = "",
    audit_rungs: Sequence[int] = (2, 8, 15, 19, 22),
    skip_pairs: Sequence[Tuple[int, int]] = ((2, 8), (5, 15), (10, 22)),
    self_conv_pairs: Optional[Dict[str, Tuple[str, str]]] = None,
    n_seqs_per_suite: int = 32,
    n_child_adj: int = 96,
    n_child_skip: int = 48,
    k_ko: int = 8,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Run the full Non-Circular 5-Gate Real-Model Certification across all Tree Map modes."""
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    text_model, lm_head, tok, cfg, mdtype = load_qwen35_backbone(model_path, dev)

    n_rungs = len(text_model.layers)
    M = int(text_model.layers[0].mlp.down_proj.in_features)
    d = int(cfg.hidden_size)
    if smoke:
        n_seqs_per_suite = 8
        n_child_adj = 16
        n_child_skip = 12
        audit_rungs = (2, 22)
        skip_pairs = ((2, 8),)

    print(
        f"[5-Gate Certifier] dev={dev} dtype={mdtype} n_rungs={n_rungs} M={M} d={d} "
        f"modes={list(mode_dirs.keys())} smoke={smoke}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STEP A: Single Clean Real-Traffic Pass on Read-Only Held-Out 5-Suite Thermometer
    #         Computes Real 24-Block Profile + Exact `HalfA_vs_HalfB` Ceiling + L22 Oracle!
    # -------------------------------------------------------------------------
    eb = torch.load(eval_bundle_path, map_location="cpu", weights_only=False)
    suites = tuple(sn for sn in SUITES_5 if sn in eb["test_suites"])
    # Ensure even count per suite so Half A and Half B are strictly disjoint & balanced!
    n_per = (n_seqs_per_suite // 2) * 2
    half_n = n_per // 2
    suite_ids = {sn: eb["test_suites"][sn][:n_per] for sn in suites}
    all_ids = torch.cat([suite_ids[sn] for sn in suites], dim=0)  # (len(suites)*n_per, T)
    N_all, T_seq = all_ids.shape
    # Standardized even/odd split (`0::2` = Half A, `1::2` = Half B) matching `unified_tree_compiler.py` (`[AUD-12]`)!
    is_half_a = torch.zeros(N_all, dtype=torch.bool)
    for si in range(len(suites)):
        is_half_a[si * n_per : (si + 1) * n_per : 2] = True

    text_pos, pos_emb, masks = make_qwen35_pos_and_masks(text_model, 16, T_seq, mdtype, dev)

    needed_hpa = set(audit_rungs) | {r - 1 for r in audit_rungs if r > 0} | {s for s, _ in skip_pairs} | {t for _, t in skip_pairs}
    H_cur = torch.empty((N_all, T_seq, d), dtype=mdtype, device="cpu")
    for st in range(0, N_all, 16):
        ed = min(N_all, st + 16)
        H_cur[st:ed] = text_model.embed_tokens(all_ids[st:ed].to(dev)).cpu()

    real_hpa_cache: Dict[int, torch.Tensor] = {}
    real_24rung_stats = []
    real_mu_by_rung: Dict[int, torch.Tensor] = {}

    # Real pair Gram matrices (Full, Half B strictly disjoint from Half A!) & per-suite energies at `audit_rungs`!
    real_C_full: Dict[int, torch.Tensor] = {}
    real_Ropp_full: Dict[int, torch.Tensor] = {}
    real_C_halfB: Dict[int, torch.Tensor] = {}
    real_Ropp_halfB: Dict[int, torch.Tensor] = {}
    real_suite_triu_fp16: Dict[int, Dict[str, torch.Tensor]] = {}
    real_cross_suite_corr: Dict[str, Any] = {}
    real_suite_e2: Dict[int, Dict[str, torch.Tensor]] = {}
    real_e2_diag: Dict[int, torch.Tensor] = {}
    halfA_vs_halfB: Dict[str, Dict[str, Any]] = {}
    l22_halfA_G: Optional[torch.Tensor] = None
    l22_halfA_nt: int = 0
    l22_halfB_A: Optional[torch.Tensor] = None

    for r in range(n_rungs):
        blk = text_model.layers[r]
        ltype = cfg.layer_types[r]
        H_pa_r = torch.empty_like(H_cur)
        H_next_r = torch.empty_like(H_cur)

        mu_sum = torch.zeros(d, dtype=torch.float64, device=dev)
        cov_sum = torch.zeros((d, d), dtype=torch.float64, device=dev)
        raw_rms2 = 0.0
        open_sum = torch.zeros(M, dtype=torch.float64, device=dev)
        reg_pp = 0.0; reg_pn = 0.0; reg_dn = 0.0; reg_np = 0.0
        nt_tot = 0

        is_aud = (r in audit_rungs)
        if is_aud:
            G_A = torch.zeros((M, M), dtype=torch.float64, device=dev)
            G_B = torch.zeros((M, M), dtype=torch.float64, device=dev)
            G_opp = torch.zeros((M, M), dtype=torch.float64, device=dev)
            gp_e2 = torch.zeros(M, dtype=torch.float64, device=dev)
            gn_e2 = torch.zeros(M, dtype=torch.float64, device=dev)
            G_opp_A = torch.zeros((M, M), dtype=torch.float64, device=dev)
            gp_e2_A = torch.zeros(M, dtype=torch.float64, device=dev)
            gn_e2_A = torch.zeros(M, dtype=torch.float64, device=dev)
            G_opp_B = torch.zeros((M, M), dtype=torch.float64, device=dev)
            gp_e2_B = torch.zeros(M, dtype=torch.float64, device=dev)
            gn_e2_B = torch.zeros(M, dtype=torch.float64, device=dev)
            s_e2 = {sn: torch.zeros(M, dtype=torch.float64, device=dev) for sn in suites}
            s_G = {sn: torch.zeros((M, M), dtype=torch.float32, device=dev) for sn in suites}
            s_G_B = {sn: torch.zeros((M, M), dtype=torch.float32, device=dev) for sn in suites}
            s_nt = {sn: 0 for sn in suites}
            s_nt_B = {sn: 0 for sn in suites}
            nt_A = 0; nt_B = 0
            l22_b_chunks = []

        for st in range(0, N_all, 16):
            ed = min(N_all, st + 16)
            B = ed - st
            hb = H_cur[st:ed].to(device=dev, dtype=mdtype)
            hn = blk.input_layernorm(hb)
            if ltype == "linear_attention":
                hm = blk.linear_attn(hidden_states=hn, cache_params=None, attention_mask=masks["linear_attention"])
            else:
                hm, _ = blk.self_attn(
                    hidden_states=hn,
                    attention_mask=masks["full_attention"],
                    position_ids=text_pos[:B],
                    past_key_values=None,
                    position_embeddings=(pos_emb[0][:B], pos_emb[1][:B]),
                )
            hpa = hb + hm
            H_pa_r[st:ed] = hpa.cpu()
            u = blk.post_attention_layernorm(hpa)
            g_pre = blk.mlp.gate_proj(u)
            u_pre = blk.mlp.up_proj(u)
            a = F.silu(g_pre) * u_pre
            H_next_r[st:ed] = (hpa + blk.mlp.down_proj(a)).cpu()

            h_use = hpa[:, 1:, :].reshape(-1, d).float()
            raw_rms2 += float(h_use.pow(2).mean(dim=-1).sum().item())
            hu = h_use / h_use.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
            mu_sum.add_(hu.double().sum(dim=0))
            cov_sum.add_(hu.double().T @ hu.double())

            gp_f = g_pre[:, 1:, :].reshape(-1, M).float()
            up_f = u_pre[:, 1:, :].reshape(-1, M).float()
            a_f = a[:, 1:, :].reshape(-1, M).float()
            open_sum.add_((gp_f > 0).double().sum(dim=0))
            a2 = a_f.pow(2)
            reg_pp += float(a2[(gp_f > 0) & (up_f > 0)].sum().item())
            reg_pn += float(a2[(gp_f > 0) & (up_f <= 0)].sum().item())
            reg_dn += float(a2[(gp_f <= 0) & (up_f <= 0)].sum().item())
            reg_np += float(a2[(gp_f <= 0) & (up_f > 0)].sum().item())
            nt_tot += int(h_use.shape[0])

            if is_aud:
                # Split batch cleanly into Half A vs Half B and per-suite energies
                a_3d = a[:, 1:, :].float()
                gp_3d = g_pre[:, 1:, :].float()
                gp_r = F.relu(gp_3d.reshape(-1, M))
                gn_r = F.relu(-gp_3d.reshape(-1, M))
                G_opp.add_((gp_r.T @ gn_r).double())
                gp_e2.add_(gp_r.pow(2).double().sum(dim=0))
                gn_e2.add_(gn_r.pow(2).double().sum(dim=0))
                for bi in range(B):
                    gi = st + bi
                    ab = a_3d[bi]  # (T-1, M)
                    sn = suites[gi // n_per]
                    s_e2[sn].add_(ab.pow(2).double().sum(dim=0))
                    s_G[sn].add_(ab.T @ ab)
                    s_nt[sn] += int(ab.shape[0])
                    if bool(is_half_a[gi].item()):
                        G_A.add_((ab.T @ ab).double())
                        gp_a = F.relu(gp_3d[bi])
                        gn_a = F.relu(-gp_3d[bi])
                        G_opp_A.add_((gp_a.T @ gn_a).double())
                        gp_e2_A.add_(gp_a.pow(2).double().sum(dim=0))
                        gn_e2_A.add_(gn_a.pow(2).double().sum(dim=0))
                        nt_A += int(ab.shape[0])
                    else:
                        G_B.add_((ab.T @ ab).double())
                        s_G_B[sn].add_(ab.T @ ab)
                        s_nt_B[sn] += int(ab.shape[0])
                        gp_b = F.relu(gp_3d[bi])
                        gn_b = F.relu(-gp_3d[bi])
                        G_opp_B.add_((gp_b.T @ gn_b).double())
                        gp_e2_B.add_(gp_b.pow(2).double().sum(dim=0))
                        gn_e2_B.add_(gn_b.pow(2).double().sum(dim=0))
                        nt_B += int(ab.shape[0])
                        if r == n_rungs - 2 and len(l22_b_chunks) < 32:
                            # Keep compact held-out Half B activations for L22 Cholesky repair test
                            l22_b_chunks.append(ab[::2].half().cpu())

        mu_r = mu_sum / float(nt_tot)
        C_u = 0.5 * ((cov_sum / float(nt_tot)) + (cov_sum / float(nt_tot)).T)
        C_c = 0.5 * ((C_u - torch.outer(mu_r, mu_r)) + (C_u - torch.outer(mu_r, mu_r)).T)
        ev_c = torch.linalg.eigvalsh(C_c).clamp_min(1e-12)
        p_c = ev_c / ev_c.sum()
        cen_rank = float(1.0 / (p_c * p_c).sum().item())
        off_frac = float((mu_r.pow(2).mean() / C_u.diagonal().mean().clamp_min(1e-12)).item())
        reg_tot = max(reg_pp + reg_pn + reg_dn + reg_np, 1e-12)
        real_mu_by_rung[r] = mu_r.cpu()
        real_24rung_stats.append(dict(
            rung=r,
            block_type=ltype,
            raw_rms=round(math.sqrt(raw_rms2 / float(nt_tot)), 5),
            offset_frac=round(off_frac, 5),
            cen_eff_rank=round(cen_rank, 2),
            open_med=round(float((open_sum / float(nt_tot)).median().item()), 5),
            regime_fracs=dict(
                pos_pos=round(reg_pp / reg_tot, 4),
                pos_neg=round(reg_pn / reg_tot, 4),
                dbl_neg=round(reg_dn / reg_tot, 4),
                neg_pos=round(reg_np / reg_tot, 4),
            ),
        ))

        if is_aud:
            G_full = (G_A + G_B) / float(nt_A + nt_B)
            G_A_n = G_A / float(max(1, nt_A))
            G_B_n = G_B / float(max(1, nt_B))
            d_f = G_full.diagonal().clamp_min(1e-24).sqrt()
            d_a = G_A_n.diagonal().clamp_min(1e-24).sqrt()
            d_b = G_B_n.diagonal().clamp_min(1e-24).sqrt()
            C_f = (G_full / (d_f.unsqueeze(1) * d_f.unsqueeze(0))).clamp(-1.0, 1.0).float()
            C_a = (G_A_n / (d_a.unsqueeze(1) * d_a.unsqueeze(0))).clamp(-1.0, 1.0).float()
            C_b = (G_B_n / (d_b.unsqueeze(1) * d_b.unsqueeze(0))).clamp(-1.0, 1.0).float()

            G_opp.div_(float(nt_A + nt_B))
            gpr = (gp_e2 / float(nt_A + nt_B)).clamp_min(1e-24).sqrt()
            gnr = (gn_e2 / float(nt_A + nt_B)).clamp_min(1e-24).sqrt()
            R_opp = (0.5 * (
                (G_opp / (gpr.unsqueeze(1) * gnr.unsqueeze(0)))
                + (G_opp.T / (gpr.unsqueeze(0) * gnr.unsqueeze(1)))
            )).float()

            # Strictly disjoint Half-A & Half-B gate opposition for apples-to-apples Rival ceiling!
            G_opp_A.div_(float(max(1, nt_A)))
            gpr_a = (gp_e2_A / float(max(1, nt_A))).clamp_min(1e-24).sqrt()
            gnr_a = (gn_e2_A / float(max(1, nt_A))).clamp_min(1e-24).sqrt()
            R_opp_A = (0.5 * (
                (G_opp_A / (gpr_a.unsqueeze(1) * gnr_a.unsqueeze(0)))
                + (G_opp_A.T / (gpr_a.unsqueeze(0) * gnr_a.unsqueeze(1)))
            )).float()

            G_opp_B.div_(float(max(1, nt_B)))
            gpr_b = (gp_e2_B / float(max(1, nt_B))).clamp_min(1e-24).sqrt()
            gnr_b = (gn_e2_B / float(max(1, nt_B))).clamp_min(1e-24).sqrt()
            R_opp_B = (0.5 * (
                (G_opp_B / (gpr_b.unsqueeze(1) * gnr_b.unsqueeze(0)))
                + (G_opp_B.T / (gpr_b.unsqueeze(0) * gnr_b.unsqueeze(1)))
            )).float()

            # Compute exact HalfA vs HalfB real split-half ceiling!
            pm_ab = _pair_metrics(C_a, C_b)
            # Top-16 Twins (by C_a) & Top-16 Rivals (by R_opp_A, 100% matching Tree Maps!) evaluated strictly on Half B!
            C_a_nodiag = C_a.clone().fill_diagonal_(-2.0)
            tw_a = torch.topk(C_a_nodiag, k=16, dim=1).indices
            R_opp_a_nodiag = R_opp_A.clone().fill_diagonal_(-2.0)
            rv_a = torch.topk(R_opp_a_nodiag, k=16, dim=1).indices
            row_ids = torch.arange(M, device=dev).unsqueeze(1).expand_as(tw_a)
            pm_ab["top16_twin_real_corr"] = round(float(C_b[row_ids, tw_a].mean().item()), 5)
            pm_ab["top16_rival_real_corr"] = round(float(C_b[row_ids, rv_a].mean().item()), 5)
            pm_ab["top16_twin_real_opp"] = round(float(R_opp_B[row_ids, tw_a].mean().item()), 5)
            pm_ab["top16_rival_real_opp"] = round(float(R_opp_B[row_ids, rv_a].mean().item()), 5)
            halfA_vs_halfB[f"rung_{r:02d}"] = pm_ab
            del G_opp_A, R_opp_A
            real_C_full[r] = C_f.cpu()
            real_Ropp_full[r] = R_opp.cpu()
            real_C_halfB[r] = C_b.cpu()
            real_Ropp_halfB[r] = R_opp_B.cpu()
            real_e2_diag[r] = G_full.diagonal().float().cpu()
            real_suite_e2[r] = {sn: (s_e2[sn] / float(max(1, s_nt[sn]))).cpu() for sn in suites}

            # Compute 5x5 Real Cross-Suite Pair-Correlation Matrix (Full 5-suite)
            # AND store strictly disjoint Half-B per-suite upper triangles so ALL modes (including real_yardstick/half_a!)
            # are graded apples-to-apples with ZERO Half-A overlap on `by_suite_corr`!
            iu_r = torch.triu_indices(M, M, offset=1, device=dev)
            suite_vecs_gpu: Dict[str, torch.Tensor] = {}
            real_suite_triu_fp16[r] = {}
            for sn in suites:
                gs = s_G[sn] / float(max(1, s_nt[sn]))
                ds = gs.diagonal().clamp_min(1e-24).sqrt()
                cs = (gs / (ds.unsqueeze(1) * ds.unsqueeze(0))).clamp(-1.0, 1.0)
                vs = cs[iu_r[0], iu_r[1]]
                vc = vs.float() - vs.float().mean()
                suite_vecs_gpu[sn] = vc / vc.norm().clamp_min(1e-12)
                del gs, cs, vs

                gs_b = s_G_B[sn] / float(max(1, s_nt_B[sn]))
                ds_b = gs_b.diagonal().clamp_min(1e-24).sqrt()
                cs_b = (gs_b / (ds_b.unsqueeze(1) * ds_b.unsqueeze(0))).clamp(-1.0, 1.0)
                real_suite_triu_fp16[r][sn] = cs_b[iu_r[0], iu_r[1]].to(torch.float16).cpu().clone()
                del gs_b, cs_b
            cs_mat: Dict[str, Dict[str, float]] = {}
            off_vals = []
            for s1 in suites:
                cs_mat[s1] = {}
                for s2 in suites:
                    rr_12 = float((suite_vecs_gpu[s1] @ suite_vecs_gpu[s2]).item())
                    cs_mat[s1][s2] = round(rr_12, 5)
                    if s1 < s2:
                        off_vals.append(rr_12)
            real_cross_suite_corr[f"rung_{r:02d}"] = dict(
                matrix=cs_mat,
                offdiag_mean=round(float(np.mean(off_vals)), 5) if off_vals else 1.0,
                offdiag_min=round(float(np.min(off_vals)), 5) if off_vals else 1.0,
                offdiag_max=round(float(np.max(off_vals)), 5) if off_vals else 1.0,
            )
            del s_G, s_G_B, suite_vecs_gpu, iu_r
            if r == n_rungs - 2:
                l22_halfA_G = G_A_n.float().cpu()
                l22_halfA_nt = int(nt_A)
                l22_halfB_A = torch.cat(l22_b_chunks, dim=0)

            print(
                f"  [Real Ceiling Rung {r:02d}] HalfA_vs_HalfB r={pm_ab['offdiag_corr']:.4f} "
                f"sign15={pm_ab['sign_acc_gt15']:.4f} sign05={pm_ab['sign_acc_gt05']:.4f} "
                f"row_med={pm_ab['row_corr_med']:.4f} row_p01={pm_ab['row_corr_p01']:.4f}",
                flush=True,
            )
            del G_A, G_B, G_full, G_A_n, G_B_n, G_opp, G_opp_B, C_f, C_a, C_b, R_opp, R_opp_B

        if r in needed_hpa:
            real_hpa_cache[r] = H_pa_r
        del H_cur
        H_cur = H_next_r
        torch.cuda.empty_cache()

    # Compute real exit top-16 logit energy focus evenly across ALL 5 suites!
    exit_top16_list = []
    for st in range(0, N_all, 4):
        ed = min(N_all, st + 4)
        hf = text_model.norm(H_cur[st:ed].to(device=dev, dtype=mdtype))[:, 1:, :].reshape(-1, d)
        lg = (hf @ lm_head.weight.T).float()
        probs = F.softmax(lg, dim=-1)
        top16 = torch.topk(probs, k=16, dim=-1).values.sum(dim=-1)
        exit_top16_list.append(float(top16.mean().item()))
    real_exit_focus = round(float(np.mean(exit_top16_list)), 5)
    del H_cur
    torch.cuda.empty_cache()

    # Compute L22 25% weight-norm cut & HalfA oracle repair ceiling
    l22_r = n_rungs - 2
    mlp22 = text_model.layers[l22_r].mlp
    wn_score = (
        mlp22.gate_proj.weight.float().norm(dim=1)
        * mlp22.up_proj.weight.float().norm(dim=1)
        * mlp22.down_proj.weight.float().norm(dim=0)
    ).cpu().numpy()
    wn_ord = np.argsort(wn_score, kind="mergesort")
    nD_25 = int(round(M * 0.25))
    D_l22 = sorted(int(x) for x in wn_ord[:nD_25])
    K_l22 = sorted(int(x) for x in wn_ord[nD_25:])
    l22_oracle: Dict[str, Any] = dict(cut_frac=0.25, zero_cut_r2=0.0, repaired_r2=0.0, damage_repaired_frac=0.0, best_ridge_r2=0.0)
    if l22_halfA_G is not None and l22_halfB_A is not None:
        l22_oracle = _l22_coarsen_cholesky_check(
            l22_halfA_G.to(dev),
            l22_halfB_A.to(dev),
            mlp22.down_proj.weight.detach().to(dev),
            D_l22,
            K_l22,
        )
        l22_oracle["n_states"] = l22_halfA_nt
        print(
            f"  [L22 25%-Cut Oracle HalfA->HalfB (N={l22_halfA_nt})] zero_r2={l22_oracle['zero_cut_r2']:.4f} "
            f"-> r2(1e-4)={l22_oracle['repaired_r2']:.4f} best_ridge={l22_oracle['best_ridge_r2']:.4f} {l22_oracle['ridge_sweep_r2']}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # STEP B: Read-Only Discovery & Holdout Twin Energies + Fixed-Math Generation!
    # -------------------------------------------------------------------------
    disj = verify_disjointness()
    disc_twins = build_encyclopedia_twins(tok, split="discovery")
    hold_twins = build_encyclopedia_twins(tok, split="holdout")
    rs_suites = build_reasoning_and_everyday_suites(tok)
    if smoke:
        disc_twins = disc_twins[:6]
        hold_twins = hold_twins[:6]
        rs_suites = {k: v[:6] for k, v in rs_suites.items()}

    disc_labels = _collect_twin_switch_energies(text_model, disc_twins, rs_suites, dev)
    hold_labels = _collect_twin_switch_energies(text_model, hold_twins, rs_suites, dev)

    # Untouched Holdout generation with FIXED Math leading-digit scorer!
    def _choice_score(ids: List[int], gold_tid: int, foil_tids: List[int]) -> Tuple[float, int, int]:
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        h_last = text_model(input_ids=x, use_cache=False).last_hidden_state[0, -1, :]
        lg = (h_last @ lm_head.weight.T).float()
        f1 = int(int(lg.argmax().item()) == gold_tid)
        g = float(lg[gold_tid].item())
        fm = float(lg[foil_tids].max().item())
        return g - fm, int(g > fm), f1

    tr_c, on_c, oc_c = [], [], []
    for it in hold_twins:
        _, c1, _ = _choice_score(it["closed_real_ids"], it["gold_tid"], it["foil_tids"])
        _, c2, _ = _choice_score(it["open_novel_ids"], it["novel_tid"], [it["gold_tid"]] + it["foil_tids"])
        _, c3, _ = _choice_score(it["open_counterfactual_ids"], it["novel_tid"], [it["gold_tid"]] + it["foil_tids"])
        tr_c.append(c1); on_c.append(c2); oc_c.append(c3)

    gen_scores: Dict[str, Any] = {}
    sample_gens_by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for fam in ("logic", "math", "code", "everyday"):
        ok = 0
        samps = []
        for idx_i, it in enumerate(rs_suites[fam]):
            raw_gen = _greedy_generate_short(text_model, lm_head, tok, it["ids"], dev, max_new=6)
            pred = score_generated_answer(raw_gen, fam)
            gold = score_generated_answer(it["gold"], fam)
            if pred == gold:
                ok += 1
            if idx_i < 6:
                samps.append(dict(prompt=it["prompt"], raw_gen=raw_gen, parsed=pred, gold=gold, ok=(pred == gold)))
        gen_scores[f"{fam}_gen"] = round(ok / float(len(rs_suites[fam])), 4)
        sample_gens_by_fam[fam] = samps
    untouched_holdout = dict(
        disjointness=disj,
        holdout_trivia_c10=round(float(np.mean(tr_c)), 4),
        holdout_open_novel_c10=round(float(np.mean(on_c)), 4),
        holdout_cf_override_c10=round(float(np.mean(oc_c)), 4),
        **gen_scores,
        reasoning_gen_mean=round((gen_scores["logic_gen"] + gen_scores["math_gen"] + gen_scores["code_gen"]) / 3.0, 4),
        sample_math_generations=sample_gens_by_fam["math"],
        sample_generations_by_family=sample_gens_by_fam,
    )
    print(
        f"  [Gate 5 Untouched Holdout Fixed Scorer] Trivia={untouched_holdout['holdout_trivia_c10']*100:.1f}% "
        f"OpenBook={untouched_holdout['holdout_open_novel_c10']*100:.1f}% "
        f"Logic={untouched_holdout['logic_gen']*100:.1f}% Math={untouched_holdout['math_gen']*100:.1f}% "
        f"Code={untouched_holdout['code_gen']*100:.1f}% Everyday={untouched_holdout['everyday_gen']*100:.1f}%",
        flush=True,
    )

    # Precompute balanced Half-B (odd indices `1::2`) knock-out subsets so even `real_yardstick/half_a` is 100% disjoint!
    k_per_suite = 2 if smoke else 6
    ko_idx = torch.cat([torch.arange(si * n_per + 1, si * n_per + 1 + 2 * k_per_suite, 2) for si in range(len(suites))])
    skip_k_per = 2 if smoke else 3
    skip_ko_idx = torch.cat([torch.arange(si * n_per + 1, si * n_per + 1 + 2 * skip_k_per, 2) for si in range(len(suites))])

    # -------------------------------------------------------------------------
    # STEP C: Evaluate EVERY Mode Side-by-Side Across All 5 Gates!
    # -------------------------------------------------------------------------
    by_mode: Dict[str, Any] = {}
    for mode_name, map_dir in mode_dirs.items():
        if not os.path.isdir(map_dir) or not os.path.exists(os.path.join(map_dir, "manifest.json")):
            print(f"[SKIP] Mode `{mode_name}` missing at {map_dir}", flush=True)
            continue
        t_m = time.perf_counter()
        print(f"\n=== Auditing Mode: {mode_name} ({map_dir}) ===", flush=True)
        with open(os.path.join(map_dir, "manifest.json")) as f:
            manifest = json.load(f)

        # ---- GATE 1 & GATE 2: Completeness + 24-Block Origami & Continuous Tree Rungs ----
        max_shard_mb = 0.0
        total_alive = 0
        total_open_any = 0
        any_nan = False
        g2_by_rung = []
        zero_tie_bad_rungs = 0

        nan_tensor_keys: List[str] = []
        for r in range(n_rungs):
            sp = os.path.join(map_dir, f"rung_{r:02d}.pt")
            assert os.path.exists(sp), f"Missing {sp}"
            mb = os.path.getsize(sp) / (1024.0 * 1024.0)
            max_shard_mb = max(max_shard_mb, mb)
            rp = torch.load(sp, map_location="cpu", weights_only=False)
            has_nan, b_keys = _check_shard_nans(rp, is_heads_shard=False)
            any_nan = any_nan or has_nan
            for bk in b_keys:
                nan_tensor_keys.append(f"rung_{r:02d}:{bk}")
            s = rp.get("summary", {})
            n_al = int(s.get("n_alive", M))
            n_op = int(s.get("n_open_any", n_al))
            total_alive += n_al
            total_open_any += n_op

            mu_map = _extract_tensor_any(rp, ("mu_unit_f32", "mu_unit"))
            mu_cos = 0.0
            if mu_map is not None:
                mm = mu_map.double()
                mr = real_mu_by_rung[r].double()
                mu_cos = float((mm @ mr / (mm.norm() * mr.norm()).clamp_min(1e-12)).item())

            dr_t = _extract_tensor_any(rp, ("dag_rung_f32", "dag_rung", "tree_rung_f32"))
            dr_stats = _dag_rung_summary(dr_t) if dr_t is not None else None
            if r > 0 and dr_stats is not None and (dr_stats["zero_frac"] > 0.05 or dr_stats["unique_frac"] < 0.50):
                zero_tie_bad_rungs += 1

            reg_s = s.get("regime_fracs", {})
            if not reg_s and "regime_energy_mean" in s and len(s["regime_energy_mean"]) >= 4:
                rf = s["regime_energy_mean"]
                reg_s = dict(pos_pos=round(rf[0], 4), pos_neg=round(rf[1], 4), dbl_neg=round(rf[2], 4), neg_pos=round(rf[3], 4))
            elif not reg_s:
                rf_t = _extract_tensor_any(rp, ("neuron_regime_energy_frac_f32", "regime_energy_fracs_f32"))
                if rf_t is not None:
                    rf = rf_t.float().mean(dim=0).tolist()
                    if len(rf) >= 4:
                        reg_s = dict(pos_pos=round(rf[0], 4), pos_neg=round(rf[1], 4), dbl_neg=round(rf[2], 4), neg_pos=round(rf[3], 4))

            rs_real = real_24rung_stats[r]
            g2_by_rung.append(dict(
                rung=r,
                block_type=str(rp.get("block_type", cfg.layer_types[r])),
                shard_mb=round(mb, 2),
                spine_cos=round(mu_cos, 5),
                map_rms=s.get("raw_rms", 0.0),
                real_rms=rs_real["raw_rms"],
                map_offset_frac=s.get("offset_frac", 0.0),
                real_offset_frac=rs_real["offset_frac"],
                map_cen_eff_rank=s.get("cen_eff_rank", 0.0),
                real_cen_eff_rank=rs_real["cen_eff_rank"],
                map_open_med=s.get("open_rate_med", 0.0),
                real_open_med=rs_real["open_med"],
                regime_fracs=reg_s,
                dag_rung_stats=dr_stats,
            ))
            del rp

        # Check heads shard completeness & head dag_rung (architecture-agnostic via `manifest["heads_file"]`)
        total_heads = sum(
            int(text_model.layers[r].self_attn.q_proj.out_features // (2 * text_model.layers[r].self_attn.head_dim))
            if cfg.layer_types[r] == "full_attention"
            else int(text_model.layers[r].linear_attn.num_v_heads)
            for r in range(n_rungs)
        )
        heads_fname = manifest.get("heads_file") or f"heads_{total_heads}.pt"
        heads_pt = os.path.join(map_dir, heads_fname)
        heads_alive = 0
        heads_dag_stats = None
        if os.path.exists(heads_pt):
            mb_h = os.path.getsize(heads_pt) / (1024.0 * 1024.0)
            max_shard_mb = max(max_shard_mb, mb_h)
            hp = torch.load(heads_pt, map_location="cpu", weights_only=False)
            has_h_nan, h_bkeys = _check_shard_nans(hp, is_heads_shard=True)
            any_nan = any_nan or has_h_nan
            for bk in h_bkeys:
                nan_tensor_keys.append(f"{heads_fname}:{bk}")
            h_al = hp.get("n_heads_alive")
            if h_al is not None:
                heads_alive = int(h_al)
            elif "head_write_rms_f32" in hp:
                heads_alive = int((hp["head_write_rms_f32"].float() > 0).sum().item())
            elif "head_rms_f32" in hp:
                heads_alive = int((hp["head_rms_f32"].float() > 0).sum().item())
            elif "head_meta" in hp:
                heads_alive = len(hp["head_meta"])
            elif "heads_meta" in hp:
                heads_alive = len(hp["heads_meta"])
            hdr = _extract_tensor_any(hp, ("head_dag_rung_f32", "dag_rung_f32", "dag_rung"))
            if hdr is not None:
                heads_dag_stats = _dag_rung_summary(hdr)
            del hp

        # Exit top-16 focus from manifest (supports both old & new manifest key styles)
        ex_m = manifest.get("exit_switches", {})
        exit_focus = ex_m.get(
            "exit_top16_mass",
            ex_m.get("top16_mass_mean", ex_m.get("exit_top16_focus", manifest.get("exit_top16_focus", None))),
        )

        # ---- GATE 4: All-18.87M-Pair & Twin/Rival Parity + Starved Switch Counts ----
        # For `real_yardstick` (compiled on Half A), grade STRICTLY against disjoint Half B (`[AUD-12]`)!
        use_halfB_ref = ("real_yardstick" in mode_name) or ("half_a" in map_dir)
        gate4_pairs: Dict[str, Any] = {}
        starved_by_rung_suite: Dict[str, Dict[str, Any]] = {}
        l22_repair_res: Dict[str, Any] = {}

        for r in audit_rungs:
            rp = torch.load(os.path.join(map_dir, f"rung_{r:02d}.pt"), map_location="cpu", weights_only=False)
            triu = _extract_tensor_any(rp, ("sibling_corr_triu_fp16", "sibling_corr_triu_f32", "pair_corr_triu_fp16"))
            C_map = unpack_sym_triu(triu, M, dtype=torch.float32).to(dev)
            C_real = (real_C_halfB[r] if use_halfB_ref else real_C_full[r]).to(dev)
            R_opp = (real_Ropp_halfB[r] if use_halfB_ref else real_Ropp_full[r]).to(dev)

            pm = _pair_metrics(C_map, C_real)
            pm["reference_split"] = "half_b_disjoint" if use_halfB_ref else "full_5suite_disjoint"
            tw_idx = rp["twin_top_idx"][:, :16].long().to(dev)
            rv_idx = rp["rival_top_idx"][:, :16].long().to(dev)
            row_ids = torch.arange(M, device=dev).unsqueeze(1).expand_as(tw_idx)
            pm["top16_twin_real_corr"] = round(float(C_real[row_ids, tw_idx].mean().item()), 5)
            pm["top16_rival_real_corr"] = round(float(C_real[row_ids, rv_idx].mean().item()), 5)
            pm["top16_twin_real_opp"] = round(float(R_opp[row_ids, tw_idx].mean().item()), 5)
            pm["top16_rival_real_opp"] = round(float(R_opp[row_ids, rv_idx].mean().item()), 5)
            ceil_r = halfA_vs_halfB[f"rung_{r:02d}"]["offdiag_corr"]
            pm["pct_of_halfA_halfB_ceiling"] = round(100.0 * pm["offdiag_corr"] / max(ceil_r, 1e-6), 2)

            # Per-suite pair correlation (how well this Tree Map matches EACH real domain vs how real domains match each other!)
            iu_m = torch.triu_indices(M, M, offset=1, device=dev)
            vm = C_map[iu_m[0], iu_m[1]].float()
            vm_c = vm - vm.mean()
            vm_u = vm_c / vm_c.norm().clamp_min(1e-12)
            by_s_corr: Dict[str, float] = {}
            for sn in suites:
                vs = real_suite_triu_fp16[r][sn].to(device=dev, dtype=torch.float32)
                vs_c = vs - vs.mean()
                by_s_corr[sn] = round(float((vm_u @ (vs_c / vs_c.norm().clamp_min(1e-12))).item()), 5)
            pm["by_suite_corr"] = by_s_corr
            pm["by_suite_corr_split"] = "half_b_disjoint"
            pm["mean_vs_individual_suites"] = round(float(np.mean(list(by_s_corr.values()))), 5)
            pm["real_cross_suite_offdiag_mean"] = real_cross_suite_corr[f"rung_{r:02d}"]["offdiag_mean"]
            # Carry through in-pass intrinsic self-convergence from manifest if present!
            m_rungs = manifest.get("rungs") or []
            if r < len(m_rungs) and isinstance(m_rungs[r], dict):
                if "self_half_pair_corr" in m_rungs[r]:
                    pm["self_half_pair_corr"] = m_rungs[r]["self_half_pair_corr"]
                if "self_half_sign15" in m_rungs[r]:
                    pm["self_half_sign15"] = m_rungs[r]["self_half_sign15"]
            del iu_m, vm, vm_c, vm_u
            gate4_pairs[f"rung_{r:02d}"] = pm

            # Per-suite starved active switches (< 0.25x and < 0.50x)
            rms_t = _extract_tensor_any(rp, ("neuron_rms_f32", "rms_f32"))
            map_e2 = rms_t.double().pow(2)
            map_e2_norm = map_e2 / map_e2.mean().clamp_min(1e-24)
            cov_s = {}
            for sn in suites:
                re_ = real_suite_e2[r][sn].double()
                re_norm = re_ / re_.mean().clamp_min(1e-24)
                ratio = map_e2_norm / re_norm.clamp_min(1e-12)
                active_m = re_norm > 0.05
                cov_s[sn] = dict(
                    n_under_025x=int((ratio[active_m] < 0.25).sum().item()),
                    n_under_050x=int((ratio[active_m] < 0.50).sum().item()),
                    rms_corr=round(float(np.corrcoef(map_e2.sqrt().numpy(), re_.sqrt().numpy())[0, 1]), 5),
                )
            starved_by_rung_suite[f"rung_{r:02d}"] = cov_s

            # Gate 5 L22 25%-cut Cholesky repair utility check!
            if r == l22_r and l22_halfB_A is not None:
                rms_dev = rms_t.float().to(dev)
                G_map_l22 = C_map * (rms_dev.unsqueeze(1) * rms_dev.unsqueeze(0))
                l22_repair_res = _l22_coarsen_cholesky_check(
                    G_map_l22,
                    l22_halfB_A.to(dev),
                    mlp22.down_proj.weight.detach().to(dev),
                    D_l22,
                    K_l22,
                )
                l22_repair_res["n_states"] = manifest.get("n_states")
                l22_repair_res["pct_of_oracle_r2"] = round(
                    100.0 * l22_repair_res["repaired_r2"] / max(l22_oracle["repaired_r2"], 1e-6), 2
                )
                l22_repair_res["pct_of_best_ridge_oracle_r2"] = round(
                    100.0 * l22_repair_res["best_ridge_r2"] / max(l22_oracle.get("best_ridge_r2", l22_oracle["repaired_r2"]), 1e-6), 2
                )
                if "real_yardstick" in mode_name:
                    l22_repair_res["split_transparency_note"] = (
                        f"Graded on held-out Half B; yardstick mode={manifest.get('mode', mode_name)} "
                        f"split={manifest.get('split', 'check_if_full_vs_halfA')}"
                    )
                del G_map_l22

            print(
                f"  [Gate 4 Rung {r:02d}] r={pm['offdiag_corr']:.4f} ({pm['pct_of_halfA_halfB_ceiling']:.1f}% of ceil) "
                f"sign15={pm['sign_acc_gt15']:.4f} sign05={pm['sign_acc_gt05']:.4f} "
                f"row_med={pm['row_corr_med']:.4f} | Tw/Rv={pm['top16_twin_real_corr']:.3f}/{pm['top16_rival_real_corr']:.3f} "
                f"| For<0.25x={cov_s.get('foreign_struct', {}).get('n_under_025x', -1)}",
                flush=True,
            )
            del rp, C_map, C_real, R_opp
            torch.cuda.empty_cache()

        # Summary starved counts at L22 (or deepest audited rung)
        deepest_k = f"rung_{max(audit_rungs):02d}"
        starved_summary = {sn: starved_by_rung_suite[deepest_k][sn]["n_under_025x"] for sn in suites}

        gate1 = dict(
            n_rungs=n_rungs,
            total_switches=n_rungs * M,
            switches_alive=total_alive,
            switches_open_any=total_open_any,
            total_heads=total_heads,
            heads_alive=heads_alive,
            all_awake=(total_alive == n_rungs * M) and (heads_alive == total_heads),
            any_nan=any_nan,
            nan_tensor_keys=nan_tensor_keys,
            max_shard_mb=round(max_shard_mb, 2),
            all_under_85mb=(max_shard_mb < 85.0),
            exit_top16_focus=exit_focus,
            starved_under_025x_by_rung_suite=starved_by_rung_suite,
            starved_under_025x_summary=starved_summary,
        )
        gate2 = dict(
            by_rung=g2_by_rung,
            heads_dag_rung_stats=heads_dag_stats,
            zero_tie_pass=(zero_tie_bad_rungs == 0) and any(x["dag_rung_stats"] is not None for x in g2_by_rung),
            n_zero_tie_bad_rungs=zero_tie_bad_rungs,
        )

        # ---- GATE 3A: Adjacent `r-1 -> r` Causal Knock-Outs (architecture-agnostic across `audit_rungs`) ----
        level3a: Dict[str, Any] = {}
        adj_rungs = [r for r in audit_rungs if r > 0]
        for r in adj_rungs:
            rp = torch.load(os.path.join(map_dir, f"rung_{r:02d}.pt"), map_location="cpu", weights_only=False)
            rp_prev = torch.load(os.path.join(map_dir, f"rung_{r - 1:02d}.pt"), map_location="cpu", weights_only=False)
            prev_we = _extract_tensor_any(rp_prev, ("neuron_write_energy_f32", "write_energy_f32", "neuron_rms_f32")).float().numpy()
            prev_ord = np.argsort(prev_we)
            rank_prev = np.empty(M, dtype=np.int64)
            rank_prev[prev_ord] = np.arange(M)
            del rp_prev

            blk_prev = text_model.layers[r - 1]
            hpa_prev = real_hpa_cache[r - 1][ko_idx].to(device=dev, dtype=mdtype)
            u_prev = blk_prev.post_attention_layernorm(hpa_prev)
            a_prev_base = F.silu(blk_prev.mlp.gate_proj(u_prev)) * blk_prev.mlp.up_proj(u_prev)
            h_mid_base = hpa_prev + blk_prev.mlp.down_proj(a_prev_base)
            Wd_prev = blk_prev.mlp.down_proj.weight.detach()

            g_base, _, a_base = _forward_layer_range(text_model, cfg, h_mid_base, r, r, text_pos, pos_emb, masks, chunk_b=15)
            base_e2 = a_base.pow(2).mean(dim=(0, 1))
            base_gopen = g_base.clamp_min(0.0).mean(dim=(0, 1))

            order_c = torch.argsort(real_e2_diag[r], descending=True)
            child_sel = order_c[torch.linspace(0, M // 2 - 1, n_child_adj, dtype=torch.long)].tolist()
            p_idx_mat = _extract_tensor_any(rp, ("parent_open_idx", "adj_parent_open_idx")).long()
            v_idx_mat = _extract_tensor_any(rp, ("parent_veto_idx", "adj_parent_veto_idx")).long()

            pe, re_l, ve = [], [], []
            ps, rs_l, vs = [], [], []
            pg, rg, vg = [], [], []
            for ci_pos, c_idx in enumerate(child_sel):
                be = float(base_e2[c_idx].item())
                bg = float(base_gopen[c_idx].item())
                if be < 1e-10:
                    continue
                b_rms = math.sqrt(be)
                a_c_base = a_base[:, :, c_idx]
                # Strict [0, M) bounds filter (`[AUD-03]`) so `-1` padding NEVER indexes neuron `M-1`!
                p_top = [int(x) for x in p_idx_mat[c_idx].tolist() if 0 <= int(x) < M][:k_ko]
                v_top = [int(x) for x in v_idx_mat[c_idx].tolist() if 0 <= int(x) < M][:k_ko]
                if not p_top or not v_top:
                    continue
                excl = set(p_top) | set(v_top)
                r_ctrl = []
                for pid in p_top:
                    rk = (int(rank_prev[pid]) + 173 + ci_pos * 7) % M
                    while int(prev_ord[rk]) in excl or int(prev_ord[rk]) in r_ctrl:
                        rk = (rk + 1) % M
                    r_ctrl.append(int(prev_ord[rk]))
                for grp_ids, e_l, s_l, g_l in ((p_top, pe, ps, pg), (r_ctrl, re_l, rs_l, rg), (v_top, ve, vs, vg)):
                    ids_t = torch.tensor(grp_ids, dtype=torch.long, device=dev)
                    delta = a_prev_base[:, :, ids_t] @ Wd_prev[:, ids_t].T
                    g_k, _, a_k = _forward_layer_range(text_model, cfg, h_mid_base - delta, r, r, text_pos, pos_emb, masks, chunk_b=15)
                    ac_k = a_k[:, :, c_idx]
                    ke = float(ac_k.pow(2).mean().item())
                    ks = float((ac_k - a_c_base).pow(2).mean().sqrt().item()) / b_rms
                    e_l.append((ke - be) / be)
                    s_l.append(ks)
                    if bg >= 1e-6:
                        kg = float(g_k[:, :, c_idx].clamp_min(0.0).mean().item())
                        g_l.append((kg - bg) / bg)

            pa, ra, va = np.asarray(pe), np.asarray(re_l), np.asarray(ve)
            psa, rsa, vsa = np.asarray(ps), np.asarray(rs_l), np.asarray(vs)
            pga, rga, vga = np.asarray(pg), np.asarray(rg), np.asarray(vg)
            level3a[f"rung_{r:02d}"] = dict(
                n_children=int(len(pa)),
                n_children_open_gate=int(len(pga)),
                k_silenced=k_ko,
                parent_e2_med=round(float(np.median(pa)), 5),
                rand_e2_med=round(float(np.median(ra)), 5),
                veto_e2_med=round(float(np.median(va)), 5),
                parent_rms_shift_med=round(float(np.median(psa)), 5),
                rand_rms_shift_med=round(float(np.median(rsa)), 5),
                veto_rms_shift_med=round(float(np.median(vsa)), 5),
                parent_rms_shift_winrate=round(float(np.mean(psa > rsa)), 4),
                parent_gate_med=round(float(np.median(pga)), 5) if len(pga) else None,
                rand_gate_med=round(float(np.median(rga)), 5) if len(rga) else None,
                veto_gate_med=round(float(np.median(vga)), 5) if len(vga) else None,
                parent_e2_winrate=round(float(np.mean(pa < ra)), 4),
                parent_gate_winrate=round(float(np.mean(pga < rga)), 4) if len(pga) else None,
                veto_above_parent_winrate=round(float(np.mean(vga > pga)), 4) if len(pga) else None,
            )
            del rp, hpa_prev, a_prev_base, h_mid_base, g_base, a_base
            torch.cuda.empty_cache()

        # ---- GATE 3B: Multi-Layer Skip Parent & Skip Veto Knock-Outs (L2->L8, L5->L15, L10->L22) ----
        level3b: Dict[str, Any] = {}
        for r_src, r_tgt in skip_pairs:
            rp_tgt = torch.load(os.path.join(map_dir, f"rung_{r_tgt:02d}.pt"), map_location="cpu", weights_only=False)
            rp_src = torch.load(os.path.join(map_dir, f"rung_{r_src:02d}.pt"), map_location="cpu", weights_only=False)
            src_we = _extract_tensor_any(rp_src, ("neuron_write_energy_f32", "write_energy_f32", "neuron_rms_f32")).float().numpy()
            src_ord = np.argsort(src_we)
            rank_src = np.empty(M, dtype=np.int64)
            rank_src[src_ord] = np.arange(M)
            del rp_src

            p_skip_all, v_skip_all, has_skip_veto = _get_skip_parents_and_vetoes(rp_tgt, r_src, k_ko, M)
            del rp_tgt

            blk_src = text_model.layers[r_src]
            hpa_src = real_hpa_cache[r_src][skip_ko_idx].to(device=dev, dtype=mdtype)
            u_src = blk_src.post_attention_layernorm(hpa_src)
            a_src_base = F.silu(blk_src.mlp.gate_proj(u_src)) * blk_src.mlp.up_proj(u_src)
            h_mid_src = hpa_src + blk_src.mlp.down_proj(a_src_base)
            Wd_src = blk_src.mlp.down_proj.weight.detach()

            g_base_t, _, a_base_t = _forward_layer_range(
                text_model, cfg, h_mid_src, r_src + 1, r_tgt, text_pos, pos_emb, masks, chunk_b=15
            )
            base_e2_t = a_base_t.pow(2).mean(dim=(0, 1))
            base_go_t = g_base_t.clamp_min(0.0).mean(dim=(0, 1))

            # Pick deterministic stratified children that HAVE skip parents from `r_src` (all 3 regimes included!)
            valid_cs = [c for c in range(M) if len(p_skip_all[c]) >= 2 and float(base_e2_t[c].item()) > 1e-10]
            valid_cs.sort(key=lambda c: float(base_e2_t[c].item()), reverse=True)
            if len(valid_cs) > n_child_skip:
                sel_pos = torch.linspace(0, min(len(valid_cs) - 1, max(n_child_skip, len(valid_cs) // 2)), n_child_skip, dtype=torch.long).tolist()
                child_sel_s = [valid_cs[i] for i in sel_pos]
            else:
                child_sel_s = valid_cs

            spe, sre, sve = [], [], []
            sps, srs, svs = [], [], []
            spg, srg, svg_paired, spg_paired = [], [], [], []
            for ci_pos, c_idx in enumerate(child_sel_s):
                p_top = p_skip_all[c_idx][:k_ko]
                v_top = v_skip_all[c_idx][:k_ko] if (has_skip_veto and len(v_skip_all[c_idx]) >= 1) else []
                excl = set(p_top) | set(v_top)
                r_ctrl = []
                for pid in p_top:
                    rk = (int(rank_src[pid]) + 181 + ci_pos * 9) % M
                    while int(src_ord[rk]) in excl or int(src_ord[rk]) in r_ctrl:
                        rk = (rk + 1) % M
                    r_ctrl.append(int(src_ord[rk]))

                be = float(base_e2_t[c_idx].item())
                b_rms = math.sqrt(be)
                bg = float(base_go_t[c_idx].item())
                a_c_base = a_base_t[:, :, c_idx]
                p_g_val = None
                for grp_name, grp_ids in (("p", p_top), ("r", r_ctrl), ("v", v_top)):
                    if not grp_ids:
                        continue
                    ids_t = torch.tensor(grp_ids, dtype=torch.long, device=dev)
                    delta = a_src_base[:, :, ids_t] @ Wd_src[:, ids_t].T
                    g_k, _, a_k = _forward_layer_range(
                        text_model, cfg, h_mid_src - delta, r_src + 1, r_tgt, text_pos, pos_emb, masks, chunk_b=15
                    )
                    ac_k = a_k[:, :, c_idx]
                    ke = float(ac_k.pow(2).mean().item())
                    ks = float((ac_k - a_c_base).pow(2).mean().sqrt().item()) / b_rms
                    de = (ke - be) / be
                    dg = (float(g_k[:, :, c_idx].clamp_min(0.0).mean().item()) - bg) / bg if bg >= 1e-6 else None
                    if grp_name == "p":
                        spe.append(de); sps.append(ks)
                        if dg is not None:
                            spg.append(dg); p_g_val = dg
                    elif grp_name == "r":
                        sre.append(de); srs.append(ks)
                        if dg is not None:
                            srg.append(dg)
                    else:
                        sve.append(de); svs.append(ks)
                        if dg is not None and p_g_val is not None:
                            svg_paired.append(dg); spg_paired.append(p_g_val)

            key_s = f"L{r_src:02d}_to_L{r_tgt:02d}"
            if len(spe) > 0:
                pa, ra = np.asarray(spe), np.asarray(sre)
                psa, rsa = np.asarray(sps), np.asarray(srs)
                pga, rga = np.asarray(spg), np.asarray(srg)
                entry = dict(
                    src_rung=r_src, tgt_rung=r_tgt,
                    n_children=int(len(pa)), n_children_open_gate=int(len(pga)),
                    n_children_with_veto=int(len(sve)), k_silenced=k_ko,
                    has_skip_veto=bool(len(sve) > 0),
                    skip_parent_e2_med=round(float(np.median(pa)), 5),
                    rand_e2_med=round(float(np.median(ra)), 5),
                    skip_parent_rms_shift_med=round(float(np.median(psa)), 5),
                    rand_rms_shift_med=round(float(np.median(rsa)), 5),
                    skip_parent_rms_shift_winrate=round(float(np.mean(psa > rsa)), 4),
                    skip_parent_gate_med=round(float(np.median(pga)), 5) if len(pga) else None,
                    rand_gate_med=round(float(np.median(rga)), 5) if len(rga) else None,
                    skip_parent_e2_winrate=round(float(np.mean(pa < ra)), 4),
                    skip_parent_gate_winrate=round(float(np.mean(pga < rga)), 4) if len(pga) else None,
                )
                if len(sve) > 0:
                    va, vsa = np.asarray(sve), np.asarray(svs)
                    entry["skip_veto_e2_med"] = round(float(np.median(va)), 5)
                    entry["skip_veto_rms_shift_med"] = round(float(np.median(vsa)), 5)
                    if len(svg_paired) > 0:
                        vga = np.asarray(svg_paired)
                        pgv = np.asarray(spg_paired)
                        entry["skip_veto_gate_med"] = round(float(np.median(vga)), 5)
                        entry["skip_veto_above_parent_winrate"] = round(float(np.mean(vga > pgv)), 4)
                    else:
                        entry["skip_veto_gate_med"] = None
                        entry["skip_veto_above_parent_winrate"] = None
                else:
                    entry["skip_veto_e2_med"] = None
                    entry["skip_veto_rms_shift_med"] = None
                    entry["skip_veto_gate_med"] = None
                    entry["skip_veto_above_parent_winrate"] = None
            else:
                entry = dict(src_rung=r_src, tgt_rung=r_tgt, n_children=0, has_skip_veto=False)
            level3b[key_s] = entry
            print(
                f"  [Gate 3B Skip {key_s}] n={entry['n_children']} "
                f"p_e2={entry.get('skip_parent_e2_med')} vs rand={entry.get('rand_e2_med')} "
                f"e2_win={entry.get('skip_parent_e2_winrate')} gate_win={entry.get('skip_parent_gate_winrate')} "
                f"veto_win={entry.get('skip_veto_above_parent_winrate')}",
                flush=True,
            )
            del hpa_src, a_src_base, h_mid_src, g_base_t, a_base_t
            torch.cuda.empty_cache()

        # ---- GATE 3C: Cross-Word Head-Mediated Causal Knock-Outs ----
        level3c = _run_crossword_head_knockout(
            text_model, cfg, map_dir, hold_twins, dev,
            k_src=k_ko, n_heads_test=6 if smoke else 16, heads_file=heads_fname,
        )
        print(f"  [Gate 3C Cross-Word Heads] avail={level3c.get('available')} n={level3c.get('n_chains_tested')} sum={level3c.get('summary')}", flush=True)

        # ---- GATE 5: Downstream Utility (Discovery/Holdout Branch Axes + L22 Repair) ----
        axis_disc = _grade_tree_axes(map_dir, n_rungs, M, disc_labels)
        axis_hold = _grade_tree_axes(map_dir, n_rungs, M, hold_labels)

        by_mode[mode_name] = dict(
            map_dir=map_dir,
            is_legacy_old_tree=(mode_name == "old_pw_tree"),
            gate1_completeness=gate1,
            gate2_origami_and_rungs=gate2,
            gate3_causal_knockouts=dict(
                level3a_adjacent=level3a,
                level3b_skip=level3b,
                level3c_crossword_heads=level3c,
            ),
            gate4_pairs_and_twins=gate4_pairs,
            gate5_downstream_utility=dict(
                axis_separation_discovery=axis_disc,
                axis_separation_holdout=axis_hold,
                l22_coarsen_25pct_repair=l22_repair_res,
            ),
            mode_elapsed_sec=round(time.perf_counter() - t_m, 2),
        )
        gc.collect()
        torch.cuda.empty_cache()

    # Optional: include Unsupervised 336-Head Cluster Overlay summary + Level 3D H2H Bridge Knock-Outs!
    skel_overlay = None
    gate3d_h2h = {"available": False, "n_bridges_tested": 0, "summary": {}, "by_bridge": []}
    if skeleton_json and os.path.exists(skeleton_json):
        with open(skeleton_json) as f:
            sk = json.load(f)
        uc = sk.get("unsupervised_clustering", {})
        skel_overlay = dict(
            skeleton_json=skeleton_json,
            n_heads=sk.get("meta", {}).get("n_heads", sk.get("n_heads")),
            selected_k=uc.get("selected_k", {}),
            shared_kv_audit=sk.get("shared_kv_audit"),
            cluster_summary=sk.get("posthoc_functional_overlay", sk.get("cluster_functional_overlay")),
        )
        gate3d_h2h = _run_h2h_bridge_knockouts(
            text_model, cfg, sk, hold_twins, dev, n_bridges=6 if smoke else 16
        )
        print(f"  [Gate 3D H2H Bridges] n={gate3d_h2h['n_bridges_tested']} sum={gate3d_h2h['summary']}", flush=True)

    # Optional: self-convergence HalfA_vs_HalfB check for any mode (e.g. `natural_trails_v2`)!
    self_convergence: Dict[str, Any] = {}
    if self_conv_pairs:
        for sc_name, (dir_a, dir_b) in self_conv_pairs.items():
            if not (os.path.isdir(dir_a) and os.path.isdir(dir_b)):
                continue
            sc_rungs = {}
            for r in audit_rungs:
                pa_f = os.path.join(dir_a, f"rung_{r:02d}.pt")
                pb_f = os.path.join(dir_b, f"rung_{r:02d}.pt")
                if not (os.path.exists(pa_f) and os.path.exists(pb_f)):
                    continue
                ra = torch.load(pa_f, map_location="cpu", weights_only=False)
                rb = torch.load(pb_f, map_location="cpu", weights_only=False)
                ta = _extract_tensor_any(ra, ("sibling_corr_triu_fp16", "sibling_corr_triu_f32"))
                tb = _extract_tensor_any(rb, ("sibling_corr_triu_fp16", "sibling_corr_triu_f32"))
                Ca = unpack_sym_triu(ta, M, dtype=torch.float32).to(dev)
                Cb = unpack_sym_triu(tb, M, dtype=torch.float32).to(dev)
                sc_rungs[f"rung_{r:02d}"] = _pair_metrics(Ca, Cb)
                del ra, rb, Ca, Cb
                torch.cuda.empty_cache()
            self_convergence[sc_name] = sc_rungs
            print(f"  [Self-Convergence {sc_name}] " + " ".join(f"{k}:{v['offdiag_corr']:.4f}" for k, v in sc_rungs.items()), flush=True)

    out = dict(
        mode="cluster_5gate",
        model_path=model_path,
        device=str(dev),
        dtype=str(mdtype),
        audit_rungs=list(audit_rungs),
        skip_pairs=[list(p) for p in skip_pairs],
        modes_evaluated=list(by_mode.keys()),
        real_ceiling=dict(
            HalfA_vs_HalfB=halfA_vs_halfB,
            real_cross_suite_corr=real_cross_suite_corr,
            real_24rung_stats=real_24rung_stats,
            real_exit_top16_focus=real_exit_focus,
            l22_coarsen_oracle_halfA=l22_oracle,
            l22_coarsen_oracle_halfA_r2=l22_oracle["repaired_r2"],
        ),
        by_mode=by_mode,
        self_convergence=self_convergence,
        gate3d_h2h_bridge_knockouts=gate3d_h2h,
        gate5_holdout_generation_fixed_math=dict(
            untouched=untouched_holdout,
            unsupervised_head_cluster_overlay=skel_overlay,
        ),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json + ".tmp", "w") as f:
        json.dump(out, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    print(f"\n[DONE] 5-Gate Real-Model Certification saved -> {out_json} ({out['elapsed_sec']}s)", flush=True)
    return out


def _parse_modes_arg(modes_str: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in modes_str.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected name=path in --modes, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("local_sym", "cluster_5gate"), default="local_sym")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--allow_partial", action="store_true", help="Allow local_sym to pass available modules before both land.")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument(
        "--modes",
        default=(
            "old_pw_tree=/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b,"
            "zero_rollout_v2=/tmp/gpu_scratch/whole_tree_qwen35_2b/zero_rollout_v2,"
            "natural_trails=/tmp/gpu_scratch/whole_tree_qwen35_2b/natural_trails,"
            "real_yardstick=/tmp/gpu_scratch/whole_tree_qwen35_2b/real_yardstick/half_a"
        ),
    )
    ap.add_argument("--eval_bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--skeleton_json", default="")
    ap.add_argument("--self_conv", default="", help="Optional comma-separated name=dirA:dirB pairs for HalfA_vs_HalfB self-convergence.")
    ap.add_argument("--out_json", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.mode == "local_sym":
        out_p = args.out_json or os.path.join(SCRIPT_DIR, "out", "verify_local_sym.json")
        run_local_sym(args.pack_dir, out_p, require_both=(not args.allow_partial))
    else:
        out_p = args.out_json or os.path.join(SCRIPT_DIR, "out", "verify_5gate_comparison.json")
        mode_dirs = _parse_modes_arg(args.modes)
        sc_pairs: Dict[str, Tuple[str, str]] = {}
        if args.self_conv.strip():
            for item in args.self_conv.split(","):
                item = item.strip()
                if "=" in item and ":" in item:
                    nm, pair_s = item.split("=", 1)
                    da, db = pair_s.split(":", 1)
                    sc_pairs[nm.strip()] = (da.strip(), db.strip())
        run_cluster_5gate(
            model_path=args.model_path,
            mode_dirs=mode_dirs,
            eval_bundle_path=args.eval_bundle,
            out_json=out_p,
            skeleton_json=args.skeleton_json,
            self_conv_pairs=sc_pairs,
            smoke=args.smoke,
        )


if __name__ == "__main__":
    main()
