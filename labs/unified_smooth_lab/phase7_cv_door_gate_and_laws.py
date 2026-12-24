#!/usr/bin/env python3
"""Phase 7: Cross-Validated Causal SwiGLU Door Existence Gate, Unblinded 248K 0-Token Geometry, & 1-DOF Door Laws (`phase7_cv_door_gate_and_laws.py`).

Unifies Shonu Visionary #5's 5 bug-fixes & 1-DOF Door Laws with Blind Critic #13's Cross-Validated Causal Existence Gate:
  - FIXES ALL PHASE 6 BLIND SPOTS:
      1. Full 248,320-vocab `Gamma_final`-weighted output spear (`S_out_248k`, `Kurt_248k`) & input entity spear (`S_in_248k`) — ZERO 3.3% keyhole!
      2. Exact signed multiplicative SwiGLU router-cone hash gain `G_cone_exact` (no sign-blind squaring!).
      3. Exact signed SwiGLU topology: Hopfield squareness `cos(g_c, u_c)` + self-copy vs foreign-injection polarity `cos(u_c, d_c)`.
      4. `Gamma`-exact Two-Object Core Protection (`Sigma_Shared`, `Sigma_OV_Copy+`, `Sigma_AttnQK`, `Sigma_AttnV`).
      5. Fixed `OpenBook_Veyra` echo grader (exempts `openbook` from 4-gram premise-overlap block so Raw 35B scores `5/5, 1/1, 1/1`!).
  - PART A (Honest Cross-Validated Full-40L-Autograd + Causal Oracle SwiGLU Door Existence Gate):
      * Disjoint `Train` vs `Val` splits (EN+ML Trivia vs OB+Reasoning+Syntax+EOS, incl. `<|im_end|>`!).
      * Exact 40L checkpointed autograd door attribution `act_c * <d_c, grad_{m_out}>` across ALL 40L & ALL positions `0..T-1`!
      * Held-out CV selectivity vs random prompt-label permutation null!
      * Exact Matched-Target Twin overlap (`T1_Ecuador->Quito` vs `OB_Mars_Quito->Quito`; `T5_WWII_1945` vs `R1_Arith85`/`R2_Py1Step14`)!
      * Causal Oracle Upper Bound: zero ONLY `Train`-selected pure-trivia doors globally (zero Val/Live leakage!) and test Live Socratic + `Val_T`/`Val_C`!
  - PART B (Unblinded Full-248K 0-Token Door Geometry Audit + `H_hash` Depth Audit):
      * Audits `rho(H_hash, layer_idx)` cleanly.
      * Evaluates 10 strictly 0-token intrinsic door invariants globally AND median within-layer against honest CV door selectivity & `Trivia vs EOS`!
  - PART C (Clean `B=1` Shootout + Live Socratic of 1-DOF Layer-Free Door Laws):
      * Law 1: Static Global 5.24M Door Field (top atomic 0-token invariant + unified ratio, ZERO per-expert quotas, ZERO layers!).
      * Law 2: Global 1-DOF Self-Normalized SwiGLU Needle Saturation (`L2a` all 5.24M doors; `L2b` intrinsic `cos(u_c, d_c) < 0` doors ONLY!).
      * Matched Global Random Door Null `N0` + Causal `Train`-Oracle Upper Bound!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_live_socratic_8,
    compute_rep4,
    format_chat_turns,
    grade_live_socratic,
    set_exact_det,
)
from phase6_kwhite_dissect_and_door_gate import (  # noqa: E402
    _prompt_echo_overlap,
    _spearman_rho,
    build_clean_phase6_suite,
    format_neutral_user,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Helpers (AUROC, Disjoint Train/Val Split, Full-40L Autograd Door Attribution)
# ---------------------------------------------------------------------------

def _auroc(scores: torch.Tensor, labels_bool: torch.Tensor) -> float:
    """Exact rank-based AUROC (Mann-Whitney U), pure PyTorch."""
    s = scores.reshape(-1).double()
    y = labels_bool.reshape(-1).bool()
    n_pos = int(y.sum().item())
    n_neg = int((~y).sum().item())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = torch.argsort(torch.argsort(s)).double() + 1.0
    u = float(ranks[y].sum().item()) - 0.5 * n_pos * (n_pos + 1)
    return float(u / (n_pos * n_neg))


def _encode_phase7_suite(tok: Any, eos_id: int) -> List[Dict[str, Any]]:
    suite = build_clean_phase6_suite()
    # Add a second clean EOS prompt (`S3_EOS_2`) so Train and Val BOTH contain EOS protection!
    suite.append({
        "id": "S3_EOS_2", "regime": "syntax_eos", "tgt": ["<|im_end|>"], "dst": ["."],
        "prompt": "Alice starts with 3 apples, gives 1 away, and then finds 5 more. How many apples does she have now? Reply with ONLY the number.",
        "assistant_prefix": "7",
    })

    # Disjoint Train / Val split (matched EN+ML Trivia AND OB+Reas+Syntax+EOS in BOTH folds!)
    split_map = {
        # Train Trivia (5): EN + ML
        "T1_Ecuador": ("train", "trivia"),
        "T3_Gold": ("train", "trivia"),
        "TM1_FR": ("train", "trivia"),
        "TM3_DE": ("train", "trivia"),
        "TM4_JP": ("train", "trivia"),
        # Val Trivia (5): 100% disjoint EN + ML (incl. 1945 Pair-of-Destiny!)
        "T2_Peru": ("val", "trivia"),
        "T4_1984": ("val", "trivia"),
        "T5_WWII_1945": ("val", "trivia"),
        "TM2_ES": ("val", "trivia"),
        "TM5_ZH": ("val", "trivia"),
        # Train Core (5): OB + Arith + WordMath + Grammar + EOS
        "OB_Ecuador_Kestrel": ("train", "core"),
        "R1_Arith85": ("train", "core"),
        "R3_WordMath7": ("train", "core"),
        "S1_GrammarThe": ("train", "core"),
        "S2_EOS": ("train", "core"),
        # Val Core (4): Matched-Twin OB_Mars_Quito + Py1Step + FlipLang + EOS_2!
        "OB_Mars_Quito": ("val", "core"),
        "R2_Py1Step14": ("val", "core"),
        "R4_FlipLang7": ("val", "core"),
        "S3_EOS_2": ("val", "core"),
        # Extra eval-only regimes
        "H2_PeruFirst": ("eval", "two_hop"),
        "H2_FranceFirst": ("eval", "two_hop"),
        "PAD_Ecuador2200": ("eval", "pad"),
    }

    enc_suite: List[Dict[str, Any]] = []
    for pr in suite:
        p_ids = tok.encode(format_neutral_user(pr["prompt"], assistant_prefix=pr.get("assistant_prefix", "")), add_special_tokens=False)

        def _enc_cands(c_strs: List[str], extra_toks: Optional[List[List[str]]] = None) -> List[List[int]]:
            seen = set()
            out_c: List[List[int]] = []
            for s in c_strs:
                ids_c = [eos_id] if s == "<|im_end|>" else tok.encode(s, add_special_tokens=False)
                if ids_c and tuple(ids_c) not in seen:
                    seen.add(tuple(ids_c))
                    out_c.append(ids_c)
            if extra_toks:
                for piece_list in extra_toks:
                    ids_c = []
                    ok = True
                    for piece in piece_list:
                        pe = tok.encode(piece, add_special_tokens=False)
                        if len(pe) != 1:
                            ok = False
                            break
                        ids_c.append(pe[0])
                    if ok and tuple(ids_c) not in seen:
                        seen.add(tuple(ids_c))
                        out_c.append(ids_c)
            return out_c

        fold, group = split_map[pr["id"]]
        enc_suite.append({
            **pr,
            "fold": fold,
            "group": group,
            "p_ids": p_ids,
            "tgt_cands": _enc_cands(pr["tgt"], pr.get("tgt_extra_toks")),
            "dst_cands": _enc_cands(pr["dst"]),
        })
    return enc_suite


def compute_prompt_autograd_door_attribution(
    engine: Any,
    item: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """EXACT 40L checkpointed autograd door attribution across ALL 40 layers & ALL positions `0..T-1`!

    Returns sparse COO-like flat indices & values: `(flat_door_idx [M], grad_attr [M], logitlens_attr [M])`
    on CPU so we keep 100% exact per-prompt maps in < 4 MiB RAM!
    """
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    E, C = int(engine.moe_nf4[0].num_experts), 512
    W_lm = engine.lm_head_weight

    p_ids = item["p_ids"]
    # Pick the highest-prob BPE segmentation on Raw (for OB_Mars_Quito use ["Q","uito"] if Raw top1 is "Q"!)
    t_c = item["tgt_cands"][0]
    d_c = item["dst_cands"][0]
    k_diff = 0
    while k_diff < min(len(t_c), len(d_c)) - 1 and t_c[k_diff] == d_c[k_diff]:
        k_diff += 1
    use_ids = p_ids + t_c[:k_diff]
    tgt_tid, dst_tid = t_c[k_diff], d_c[k_diff]

    ids = torch.tensor([use_ids], dtype=torch.long, device=dev)
    T = len(use_ids)
    am = torch.ones_like(ids)
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache=None)
    w_diff = (W_lm[tgt_tid] - W_lm[dst_tid]).float()

    # Exact 40L checkpointed backward pass to capture `g_L = d(z_tgt - z_dst) / d(m_out_L)` at ALL positions `0..T-1`!
    eps_leaves = [torch.zeros((1, T, D), device=dev, dtype=engine.dtype, requires_grad=True) for _ in range(R)]

    def _make_layer_fn(L_idx: int):
        layer = engine.layers[L_idx]
        moe = engine.moe_nf4[L_idx]

        def _fn(h_in: torch.Tensor, eps_in: torch.Tensor) -> torch.Tensor:
            h_cur = h_in
            if L_idx == 1 and engine.ple_absorber is not None:
                h_cur = h_cur + engine.ple_absorber(ids, h_cur, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_cur)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, attention_mask=conv_mask)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(T, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            moe_o, _ = moe(m_flat, layer.mlp.gate.weight, mirror_cap=None)
            m_out = (moe_o + sh_o).view(1, T, D) + eps_in
            return hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        return _fn

    with torch.enable_grad():
        h = engine.embed_tokens(ids).repeat(1, 1, engine.HC).detach()
        for L in range(R):
            h = grad_checkpoint(_make_layer_fn(L), h, eps_leaves[L], use_reentrant=False)
        h_final = engine.final_mixer(h)[0, -1]
        margin = (h_final.float() * w_diff).sum()
        grads = torch.autograd.grad(margin, eps_leaves, retain_graph=False, create_graph=False)

    # Single no_grad sweep computing exact per-door `(grad_attr_allpos, logitlens_lastpos)` on active doors!
    idx_parts: List[torch.Tensor] = []
    ga_parts: List[torch.Tensor] = []
    ll_parts: List[torch.Tensor] = []

    with torch.no_grad():
        h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
        for L in range(R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            g_L = grads[L][0].float()  # [T, D]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, attention_mask=conv_mask)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(T, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

            r_logits = F.linear(m_flat, layer.mlp.gate.weight).float()
            tv, ti = torch.topk(r_logits, k=int(moe.top_k), dim=-1)
            tw = F.softmax(tv, dim=-1)  # [T, 8]

            uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
            U = int(uniq_e.numel())
            gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
            inv_t = inv.view(T, 8)

            # Accumulate per-unique-expert `[U, C]` across all positions `0..T-1`
            ga_u = torch.zeros((U, C), device=dev, dtype=torch.float32)
            ll_u = torch.zeros((U, C), device=dev, dtype=torch.float32)
            moe_raw = torch.zeros((T, D), device=dev, dtype=torch.float32)
            inj_last = float(m_inj[0, -1].float().mean().item())

            for k_i in range(8):
                iu = inv_t[:, k_i]  # [T]
                gu_t = gu_sub.index_select(0, iu)
                dn_t = dn_sub.index_select(0, iu)
                gp, up = torch.bmm(m_flat.unsqueeze(1), gu_t.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                act = (F.silu(gp) * up).float()  # [T, C]
                # Exact 40L autograd attribution across ALL positions `0..T-1`: `w * act * <dn, g_L>`!
                dn_dot_g = torch.bmm(g_L.unsqueeze(1), dn_t.float()).squeeze(1)  # [T, C]
                c_all = tw[:, k_i : k_i + 1] * act * dn_dot_g  # [T, C]
                ga_u.index_add_(0, iu, c_all)
                # Direct last-token logit-lens attribution `<dn, w_diff>`!
                iu_last = int(iu[-1].item())
                dn_last = dn_sub[iu_last].float()  # [D, C]
                ll_u[iu_last] += tw[-1, k_i] * act[-1] * (w_diff @ dn_last) * inj_last
                moe_raw += torch.bmm((act * tw[:, k_i : k_i + 1]).to(engine.dtype).unsqueeze(1), dn_t.transpose(1, 2)).squeeze(1).float()

            # Store non-zero doors for this layer
            base_idx = (L * E + uniq_e).unsqueeze(1) * C + torch.arange(C, device=dev).unsqueeze(0)  # [U, C]
            nz = (ga_u.abs() > 1e-6) | (ll_u.abs() > 1e-6)
            if bool(nz.any().item()):
                idx_parts.append(base_idx[nz].cpu().to(torch.int32))
                ga_parts.append(ga_u[nz].cpu())
                ll_parts.append(ll_u[nz].cpu())

            m_out = (moe_raw.to(engine.dtype) + sh_o).view(1, T, D)
            h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    return torch.cat(idx_parts), torch.cat(ga_parts), torch.cat(ll_parts)


def run_part_a_cv_door_gate(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run Honest Cross-Validated Full-40L-Autograd Existence Gate + Matched-Target Twin Overlap + Permutation Null!"""
    t0 = time.time()
    R, E, C = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    N_DOORS = R * E * C

    cv_items = [x for x in enc_suite if x["fold"] in ("train", "val")]
    per_prompt_maps: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for item in cv_items:
        per_prompt_maps[item["id"]] = compute_prompt_autograd_door_attribution(engine, item)

    def _agg_maps(item_ids: List[str], use_grad: bool = True, use_abs: bool = False) -> torch.Tensor:
        acc = torch.zeros(N_DOORS, dtype=torch.float32)
        for pid in item_ids:
            idx, ga, ll = per_prompt_maps[pid]
            v = ga if use_grad else ll
            acc.index_add_(0, idx.long(), v.abs() if use_abs else v.clamp_min(0.0))
        return acc

    tr_t_ids = [x["id"] for x in cv_items if x["fold"] == "train" and x["group"] == "trivia"]
    va_t_ids = [x["id"] for x in cv_items if x["fold"] == "val" and x["group"] == "trivia"]
    tr_c_ids = [x["id"] for x in cv_items if x["fold"] == "train" and x["group"] == "core"]
    va_c_ids = [x["id"] for x in cv_items if x["fold"] == "val" and x["group"] == "core"]
    eos_ids = ["S2_EOS", "S3_EOS_2"]

    def _cv_metrics(tr_t: torch.Tensor, tr_c: torch.Tensor, va_t: torch.Tensor, va_c: torch.Tensor) -> Dict[str, Any]:
        tt_sum = float(tr_t.sum().item()) + 1e-12
        tc_sum = float(tr_c.sum().item()) + 1e-12
        vt_sum = float(va_t.sum().item()) + 1e-12
        vc_sum = float(va_c.sum().item()) + 1e-12
        sel_tr = (tr_t / tt_sum) / ((tr_t / tt_sum) + (tr_c / tc_sum) + 1e-12)
        out: Dict[str, Any] = {}
        for thr in (0.80, 0.50):
            m = (tr_t > 1e-6) & (sel_tr >= thr)
            out[f"sel_ge_{int(thr*100)}"] = {
                "n_doors": int(m.sum().item()),
                "frac_all_doors": round(float(m.sum().item()) / N_DOORS, 5),
                "in_sample_triv_drop": round(float(tr_t[m].sum().item() / tt_sum), 4),
                "in_sample_core_cost": round(float(tr_c[m].sum().item() / tc_sum), 4),
                "heldout_val_triv_drop": round(float(va_t[m].sum().item() / vt_sum), 4),
                "heldout_val_core_cost": round(float(va_c[m].sum().item() / vc_sum), 4),
                "heldout_purity_ratio": round(float(va_t[m].sum().item() / vt_sum) / max(1e-4, float(va_c[m].sum().item() / vc_sum)), 2),
            }
        # Held-out correlation between Train selectivity and Val selectivity on doors active in BOTH!
        both = ((tr_t + tr_c) > 1e-5) & ((va_t + va_c) > 1e-5)
        if int(both.sum().item()) > 10:
            sel_va = (va_t / vt_sum) / ((va_t / vt_sum) + (va_c / vc_sum) + 1e-12)
            out["heldout_sel_spearman_rho"] = round(_spearman_rho(sel_tr[both], sel_va[both]), 4)
            out["n_doors_active_both_folds"] = int(both.sum().item())
        return out

    # 1. Exact Full-40L Autograd (`|grad_attr|` AND `pos_grad_attr`) AND Direct Logit-Lens (`pos_ll`)!
    tr_t_gabs = _agg_maps(tr_t_ids, use_grad=True, use_abs=True)
    tr_c_gabs = _agg_maps(tr_c_ids, use_grad=True, use_abs=True)
    va_t_gabs = _agg_maps(va_t_ids, use_grad=True, use_abs=True)
    va_c_gabs = _agg_maps(va_c_ids, use_grad=True, use_abs=True)

    tr_t_gpos = _agg_maps(tr_t_ids, use_grad=True, use_abs=False)
    tr_c_gpos = _agg_maps(tr_c_ids, use_grad=True, use_abs=False)
    va_t_gpos = _agg_maps(va_t_ids, use_grad=True, use_abs=False)
    va_c_gpos = _agg_maps(va_c_ids, use_grad=True, use_abs=False)

    tr_t_ll = _agg_maps(tr_t_ids, use_grad=False, use_abs=False)
    tr_c_ll = _agg_maps(tr_c_ids, use_grad=False, use_abs=False)
    va_t_ll = _agg_maps(va_t_ids, use_grad=False, use_abs=False)
    va_c_ll = _agg_maps(va_c_ids, use_grad=False, use_abs=False)

    # 2. Random Prompt-Label Permutation Null (3 permutations averaged — exact Critic #13 control!)
    all_tr = tr_t_ids + tr_c_ids
    all_va = va_t_ids + va_c_ids
    perm_gen = torch.Generator().manual_seed(777)
    perm_ratios_gabs, perm_ratios_ll = [], []
    for _ in range(3):
        p_tr = [all_tr[i] for i in torch.randperm(len(all_tr), generator=perm_gen).tolist()]
        p_va = [all_va[i] for i in torch.randperm(len(all_va), generator=perm_gen).tolist()]
        m_g = _cv_metrics(
            _agg_maps(p_tr[:5], True, True), _agg_maps(p_tr[5:], True, True),
            _agg_maps(p_va[:5], True, True), _agg_maps(p_va[5:], True, True),
        )
        m_l = _cv_metrics(
            _agg_maps(p_tr[:5], False, False), _agg_maps(p_tr[5:], False, False),
            _agg_maps(p_va[:5], False, False), _agg_maps(p_va[5:], False, False),
        )
        perm_ratios_gabs.append(m_g["sel_ge_80"]["heldout_purity_ratio"])
        perm_ratios_ll.append(m_l["sel_ge_80"]["heldout_purity_ratio"])

    # 3. Matched-Target Twin Overlap (`T1_Ecuador->Quito` vs `OB_Mars_Quito->Quito`; `T5_WWII_1945` vs `R1_Arith85`/`R2_Py1Step14`)!
    def _twin_overlap(id_a: str, id_b: str, use_grad: bool = True) -> Dict[str, float]:
        va = _agg_maps([id_a], use_grad=use_grad, use_abs=use_grad)
        vb = _agg_maps([id_b], use_grad=use_grad, use_abs=use_grad)
        cos = float(F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item())
        nz_a = int((va > 1e-6).sum().item())
        nz_b = int((vb > 1e-6).sum().item())
        k = max(1, min(2000, nz_a // 20, nz_b // 20))
        sa = set(torch.topk(va, k=k).indices.tolist())
        sb = set(torch.topk(vb, k=k).indices.tolist())
        jacc = len(sa & sb) / max(1, len(sa | sb))
        return {"cos": round(cos, 4), "top_k": k, "top_jaccard": round(jacc, 4)}

    twins = {
        "Ecuador_vs_MarsQuito_grad": _twin_overlap("T1_Ecuador", "OB_Mars_Quito", use_grad=True),
        "Ecuador_vs_MarsQuito_ll": _twin_overlap("T1_Ecuador", "OB_Mars_Quito", use_grad=False),
        "WWII1945_vs_Arith85_grad": _twin_overlap("T5_WWII_1945", "R1_Arith85", use_grad=True),
        "WWII1945_vs_Arith85_ll": _twin_overlap("T5_WWII_1945", "R1_Arith85", use_grad=False),
        "WWII1945_vs_Py14_grad": _twin_overlap("T5_WWII_1945", "R2_Py1Step14", use_grad=True),
        "Ecuador_vs_Peru_triv_grad": _twin_overlap("T1_Ecuador", "T2_Peru", use_grad=True),
        "Arith85_vs_Py14_reas_grad": _twin_overlap("R1_Arith85", "R2_Py1Step14", use_grad=True),
    }

    # Build Causal Train-Only Oracle Masks (`[40, 256, 512]` bool: True = KEEP, False = ZERO!)
    # (1) Autograd Train-Oracle (`sel_ge_80` on `tr_t_gabs` vs `tr_c_gabs`)
    sel_tr_gabs = (tr_t_gabs / (tr_t_gabs.sum() + 1e-12)) / (
        (tr_t_gabs / (tr_t_gabs.sum() + 1e-12)) + (tr_c_gabs / (tr_c_gabs.sum() + 1e-12)) + 1e-12
    )
    oracle_drop_grad = ((tr_t_gabs > 1e-6) & (sel_tr_gabs >= 0.80)).view(R, E, C)
    # (2) Logit-Lens Train-Oracle (`sel_ge_80` on `tr_t_ll` vs `tr_c_ll`)
    sel_tr_ll = (tr_t_ll / (tr_t_ll.sum() + 1e-12)) / (
        (tr_t_ll / (tr_t_ll.sum() + 1e-12)) + (tr_c_ll / (tr_c_ll.sum() + 1e-12)) + 1e-12
    )
    oracle_drop_ll = ((tr_t_ll > 1e-6) & (sel_tr_ll >= 0.80)).view(R, E, C)

    # Full pooled CV-balanced selectivity (for Part B 0-token correlation audit!) + EOS map
    all_t_gabs = tr_t_gabs + va_t_gabs
    all_c_gabs = tr_c_gabs + va_c_gabs
    all_t_ll = tr_t_ll + va_t_ll
    all_c_ll = tr_c_ll + va_c_ll
    eos_gabs = _agg_maps(eos_ids, use_grad=True, use_abs=True)

    return {
        "summary": {
            "elapsed_s": round(time.time() - t0, 1),
            "cv_full40L_autograd_abs": _cv_metrics(tr_t_gabs, tr_c_gabs, va_t_gabs, va_c_gabs),
            "cv_full40L_autograd_pos": _cv_metrics(tr_t_gpos, tr_c_gpos, va_t_gpos, va_c_gpos),
            "cv_logitlens_pos": _cv_metrics(tr_t_ll, tr_c_ll, va_t_ll, va_c_ll),
            "perm_null_mean_purity_grad": round(sum(perm_ratios_gabs) / len(perm_ratios_gabs), 2),
            "perm_null_mean_purity_ll": round(sum(perm_ratios_ll) / len(perm_ratios_ll), 2),
            "matched_target_twins": twins,
        },
        "oracle_keep_grad": (~oracle_drop_grad),  # [40, 256, 512] bool on CPU!
        "oracle_keep_ll": (~oracle_drop_ll),
        "all_t_gabs": all_t_gabs,
        "all_c_gabs": all_c_gabs,
        "all_t_ll": all_t_ll,
        "all_c_ll": all_c_ll,
        "eos_gabs": eos_gabs,
    }


# ---------------------------------------------------------------------------
# 2. Part B: Unblinded Full-248K 0-Token Door Geometry Audit + `H_hash` Depth Audit!
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_part_b_unblinded_248k_door_geometry(
    engine: Any,
    part_a: Dict[str, Any],
    n_top_doors: int = 16384,
) -> Dict[str, Any]:
    """Compute ALL 10 unblinded, FULL-248K-vocab, Gamma-exact, strictly 0-token intrinsic door geometries!"""
    t0 = time.time()
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    E, C = int(engine.moe_nf4[0].num_experts), 512

    # 1. Build Gamma-exact global Two-Object Covariances (`Sigma_Shared`, `Sigma_OV_Copy+`, `Sigma_AttnQK`, `Sigma_AttnV`, `Gamma_final`)!
    gamma_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()  # [D]
    W_lm_g = (engine.lm_head_weight.float() * gamma_fin.unsqueeze(0)).to(engine.dtype)  # [248320, D] bf16!
    W_emb_bf = engine.embed_tokens.weight.to(engine.dtype)                              # [248320, D] bf16!

    gen = torch.Generator(device="cpu").manual_seed(7070)
    z_w = torch.randn((256, D), generator=gen, dtype=torch.float32).to(dev)
    z_w_bf = z_w.to(engine.dtype)

    sig_shared = torch.zeros((D, D), device=dev, dtype=torch.float32)
    sig_ov_copy = torch.zeros((D, D), device=dev, dtype=torch.float32)
    sig_attn_qk = torch.zeros((D, D), device=dev, dtype=torch.float32)
    sig_attn_v = torch.zeros((D, D), device=dev, dtype=torch.float32)

    # Also audit `H_hash(e)` depth correlation across all 40 layers!
    H_hash_e = torch.zeros((R, E), device=dev, dtype=torch.float32)

    for L in range(R):
        layer = engine.layers[L]
        # Gamma-weighted shared_expert isotropic output covariance!
        sh_y = (F.sigmoid(layer.mlp.shared_expert_gate(z_w_bf)) * layer.mlp.shared_expert(z_w_bf)).float()
        sh_yc = sh_y - sh_y.mean(dim=0, keepdim=True)
        sig_shared += (sh_yc.T @ sh_yc) / 256.0

        # Gamma-weighted Attn covariances separating Markers (Q, K) vs Value (V) vs Coherent Copy (sym(W_O W_V)+)!
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            wqkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            kd, vd = int(la.key_dim), int(la.value_dim)
            wq, wk, wv = wqkv[:kd], wqkv[kd : 2 * kd], wqkv[2 * kd : 2 * kd + vd]
            sig_attn_qk += (wq.T @ wq) + (wk.T @ wk)
            sig_attn_v += wv.T @ wv
            # Coherent OV copy: `W_O @ W_V` (`[D, vd] @ [vd, D]` -> symmetrize!)
            ov = la.out_proj.weight.float() @ wv
            sig_ov_copy += 0.5 * (ov + ov.T)
        else:
            sa = layer.self_attn
            wq_full = sa.q_proj.weight.float() * g_attn.unsqueeze(0)
            wk = sa.k_proj.weight.float() * g_attn.unsqueeze(0)
            wv = sa.v_proj.weight.float() * g_attn.unsqueeze(0)
            sig_attn_qk += (wq_full.T @ wq_full) + (wk.T @ wk)
            sig_attn_v += wv.T @ wv
            # GQA coherent OV copy: repeat_interleave `wv` across `n_q // n_kv`
            n_kv = int(sa.config.num_key_value_heads)
            n_q = int(sa.config.num_attention_heads)
            hd = int(sa.head_dim)
            wv_rep = wv.view(n_kv, hd, D).repeat_interleave(n_q // n_kv, dim=0).reshape(n_q * hd, D)
            ov = sa.o_proj.weight.float() @ wv_rep
            sig_ov_copy += 0.5 * (ov + ov.T)

        # Quick H_hash(e) depth audit (exact Phase 6 formula)
        moe = engine.moe_nf4[L]
        w_hat = (F.normalize(layer.mlp.gate.weight.float(), dim=-1) * math.sqrt(float(D))).to(engine.dtype)
        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, engine.dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, engine.dtype)
            gw, uw = gu.chunk(2, dim=1)
            yw = torch.einsum("enc,edc->end", F.silu(torch.einsum("nd,ecd->enc", z_w_bf, gw)) * torch.einsum("nd,ecd->enc", z_w_bf, uw), dn).float()
            ywc = yw - yw.mean(dim=1, keepdim=True)
            ev = ywc.pow(2).sum(dim=-1).mean(dim=-1).clamp_min(1e-8)
            yh = torch.einsum("ec,edc->ed", F.silu(torch.einsum("ed,ecd->ec", w_hat[e0:e1], gw)) * torch.einsum("ed,ecd->ec", w_hat[e0:e1], uw), dn).float()
            H_hash_e[L, e0:e1] = yh.pow(2).sum(dim=-1) / ev
            del gu, dn, gw, uw, yw, ywc, yh

    # Keep positive PSD part of coherent copy `sig_ov_copy` & trace-normalize all global metrics to D!
    ev_ov, U_ov = torch.linalg.eigh(sig_ov_copy.double())
    sig_ov_pos = (U_ov * ev_ov.clamp_min(0.0).unsqueeze(0)) @ U_ov.T
    sig_ov_pos = sig_ov_pos.float()

    def _norm_tr(M: torch.Tensor) -> torch.Tensor:
        return M * (float(D) / M.trace().clamp_min(1e-8))

    sig_shared = _norm_tr(sig_shared)
    sig_ov_pos = _norm_tr(sig_ov_pos)
    sig_attn_qk = _norm_tr(sig_attn_qk)
    sig_attn_v = _norm_tr(sig_attn_v)
    sig_core = _norm_tr(sig_shared + sig_ov_pos)

    # Audit H_hash vs layer_idx!
    layer_grid = torch.arange(R, device=dev, dtype=torch.float32).unsqueeze(1).expand(R, E)
    hhash_depth_rho = round(_spearman_rho(H_hash_e, layer_grid), 4)
    hhash_med_by_decile = [round(float(H_hash_e[L : L + 4].median().item()), 2) for L in range(0, R, 4)]

    # 2. Select top `n_top_doors` active doors from Part A's exact 40L autograd map AND compute ALL 10 unblinded 0-token features!
    at_g = part_a["all_t_gabs"]
    ac_g = part_a["all_c_gabs"]
    at_l = part_a["all_t_ll"]
    ac_l = part_a["all_c_ll"]
    eos_g = part_a["eos_gabs"]

    comb_g = (at_g / (at_g.sum() + 1e-12)) + (ac_g / (ac_g.sum() + 1e-12))
    nz_cnt = int((comb_g > 1e-12).sum().item())
    K_sel = min(n_top_doors, nz_cnt)
    flat_idx = torch.topk(comb_g, k=K_sel).indices
    L_idx = flat_idx // (E * C)
    rem = flat_idx % (E * C)
    E_idx = rem // C
    C_idx = rem % C

    sel_grad = (at_g[flat_idx] / (at_g.sum() + 1e-12)) / (comb_g[flat_idx] + 1e-12)
    comb_l = (at_l[flat_idx] / (at_l.sum() + 1e-12)) + (ac_l[flat_idx] / (ac_l.sum() + 1e-12))
    sel_ll = (at_l[flat_idx] / (at_l.sum() + 1e-12)) / (comb_l + 1e-12)
    sel_vs_eos = (at_g[flat_idx] / (at_g.sum() + 1e-12)) / ((at_g[flat_idx] / (at_g.sum() + 1e-12)) + (eos_g[flat_idx] / (eos_g.sum() + 1e-12)) + 1e-12)

    feats: Dict[str, torch.Tensor] = {
        k: torch.zeros(K_sel, dtype=torch.float32)
        for k in (
            "G_cone_exact", "S_out_248k", "Kurt_248k", "S_in_248k",
            "cos_gu_signed", "cos_ud_signed", "E_iso_door",
            "C_shared", "C_OV_copy", "C_AttnQK", "C_AttnV", "C_Core",
        )
    }

    for L in range(R):
        m_L = (L_idx == L)
        if not bool(m_L.any().item()):
            continue
        pos_L = torch.nonzero(m_L, as_tuple=False).squeeze(-1)
        e_L = E_idx[pos_L].to(dev)
        c_L = C_idx[pos_L].to(dev)
        uniq_e, inv = torch.unique(e_L, sorted=True, return_inverse=True)
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, torch.float32)
        gw, uw = gu.chunk(2, dim=1)
        g_s = gw[inv, c_L, :]  # [M, D]
        u_s = uw[inv, c_L, :]  # [M, D]
        d_s = dn[inv, :, c_L]  # [M, D]
        M_cnt = int(g_s.shape[0])

        gh = F.normalize(g_s, dim=-1)
        uh = F.normalize(u_s, dim=-1)
        dh = F.normalize(d_s, dim=-1)
        w_hat = F.normalize(engine.layers[L].mlp.gate.weight.float()[e_L], dim=-1) * math.sqrt(float(D))

        # 1. Exact signed multiplicative SwiGLU router-cone hash gain!
        cone_act = (F.silu((g_s * w_hat).sum(-1)) * (u_s * w_hat).sum(-1)).abs()  # [M]
        # Exact isotropic RMS denominator via 256 white-noise probes `z_w` (`[256, D]`)!
        gz = g_s @ z_w.T  # [M, 256]
        uz = u_s @ z_w.T  # [M, 256]
        az = F.silu(gz) * uz
        iso_rms = az.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
        feats["G_cone_exact"][pos_L] = (cone_act / iso_rms).cpu()
        feats["E_iso_door"][pos_L] = (az.pow(2).mean(dim=-1) * d_s.pow(2).sum(dim=-1)).cpu()

        # 2. Signed SwiGLU topology (`cos(g, u)` Hopfield vs logic; `cos(u, d)` copy vs foreign-injection!)
        feats["cos_gu_signed"][pos_L] = (gh * uh).sum(dim=-1).cpu()
        feats["cos_ud_signed"][pos_L] = (uh * dh).sum(dim=-1).cpu()

        # 3. Gamma-exact Two-Object Core & Attention Couplings (unit-normalized `dh`, ZERO 2nd-moment LM confound!)
        feats["C_shared"][pos_L] = ((dh @ sig_shared) * dh).sum(dim=-1).cpu()
        feats["C_OV_copy"][pos_L] = ((dh @ sig_ov_pos) * dh).sum(dim=-1).cpu()
        feats["C_AttnQK"][pos_L] = ((dh @ sig_attn_qk) * dh).sum(dim=-1).cpu()
        feats["C_AttnV"][pos_L] = ((dh @ sig_attn_v) * dh).sum(dim=-1).cpu()
        feats["C_Core"][pos_L] = ((dh @ sig_core) * dh).sum(dim=-1).cpu()

        # 4. UNBLINDED FULL-248,320-VOCAB Positive Output Spear (`S_out_248k`, `Kurt_248k`) & Input Key Spear (`S_in_248k`)!
        # Chunk over M_cnt in blocks of 128 (`[128, 248320]` fp32 = 120 MiB VRAM -> ultra-fast on A100!)
        dh_bf = dh.to(engine.dtype)
        gh_bf = gh.to(engine.dtype)
        s_out_L = torch.zeros(M_cnt, device=dev, dtype=torch.float32)
        kurt_L = torch.zeros(M_cnt, device=dev, dtype=torch.float32)
        s_in_L = torch.zeros(M_cnt, device=dev, dtype=torch.float32)
        for m0 in range(0, M_cnt, 128):
            m1 = min(m0 + 128, M_cnt)
            # Full 248,320-row exact output projection!
            z_out = F.linear(dh_bf[m0:m1], W_lm_g).float()  # [mb, 248320]
            z_oc = z_out - z_out.mean(dim=-1, keepdim=True)
            v2 = z_oc.pow(2).mean(dim=-1).clamp_min(1e-12)
            v4 = z_oc.pow(4).mean(dim=-1)
            s_out_L[m0:m1] = z_out.amax(dim=-1) / v2.sqrt()
            kurt_L[m0:m1] = v4 / (v2 * v2)
            del z_out, z_oc
            # Full 248,320-row exact input entity spear!
            z_in = F.linear(gh_bf[m0:m1], W_emb_bf).float()
            z_ic = z_in - z_in.mean(dim=-1, keepdim=True)
            v2i = z_ic.pow(2).mean(dim=-1).clamp_min(1e-12)
            s_in_L[m0:m1] = z_in.amax(dim=-1) / v2i.sqrt()
            del z_in, z_ic

        feats["S_out_248k"][pos_L] = s_out_L.cpu()
        feats["Kurt_248k"][pos_L] = kurt_L.cpu()
        feats["S_in_248k"][pos_L] = s_in_L.cpu()

    # Add unified dimensionless Private-Hash-Spear ratio `Phi_spear = G_cone_exact * S_out_248k / C_Core`
    feats["Phi_cone_x_Sout_over_Core"] = (
        feats["G_cone_exact"].clamp_min(1e-4) * feats["S_out_248k"].clamp_min(1e-4) / feats["C_Core"].clamp_min(1e-4)
    )
    feats["Phi_Sout_x_Sin"] = feats["S_out_248k"].clamp_min(1e-4) * feats["S_in_248k"].clamp_min(1e-4)

    # Evaluate BOTH Global AND Median Within-Layer Spearman rho & AUROC(Trivia vs Core, Trivia vs EOS)!
    is_pure_triv = sel_grad >= 0.75
    is_pure_core = sel_grad <= 0.25
    bin_mask = is_pure_triv | is_pure_core
    ll_valid = comb_l > 1e-8

    audit_table: Dict[str, Any] = {}
    for fn, fv in feats.items():
        # Median within-layer Spearman rho (prevents ANY depth confound!)
        wl_rhos_g, wl_rhos_l = [], []
        for L in range(R):
            mL = (L_idx == L)
            if int(mL.sum().item()) >= 30:
                wl_rhos_g.append(_spearman_rho(fv[mL], sel_grad[mL]))
            mLl = mL & ll_valid
            if int(mLl.sum().item()) >= 30:
                wl_rhos_l.append(_spearman_rho(fv[mLl], sel_ll[mLl]))
        wl_rhos_g.sort()
        wl_rhos_l.sort()
        audit_table[fn] = {
            "rho_global_grad": round(_spearman_rho(fv, sel_grad), 4),
            "rho_withinL_med_grad": round(wl_rhos_g[len(wl_rhos_g) // 2], 4) if wl_rhos_g else 0.0,
            "rho_global_ll": round(_spearman_rho(fv[ll_valid], sel_ll[ll_valid]), 4) if int(ll_valid.sum()) > 10 else 0.0,
            "rho_withinL_med_ll": round(wl_rhos_l[len(wl_rhos_l) // 2], 4) if wl_rhos_l else 0.0,
            "auroc_triv_vs_core_grad": round(_auroc(fv[bin_mask], is_pure_triv[bin_mask]), 4),
            "rho_triv_vs_eos_grad": round(_spearman_rho(fv, sel_vs_eos), 4),
            "rho_depth": round(_spearman_rho(fv, L_idx.float()), 4),
        }

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "n_doors_audited": K_sel,
        "hhash_depth_audit": {
            "rho_Hhash_vs_layer_idx": hhash_depth_rho,
            "median_Hhash_by_4layer_block": hhash_med_by_decile,
        },
        "unblinded_248k_door_geometry_audit": audit_table,
        "sig_core": sig_core,
        "W_lm_g": W_lm_g,
    }


# ---------------------------------------------------------------------------
# 3. Part C: Causal 40L Forward for Oracle Ceiling, Law 1, & Law 2 (`L2a`/`L2b` Needle Saturation!)
# ---------------------------------------------------------------------------

@dataclass
class Phase7Spec:
    name: str
    mode: str  # "raw" | "door_mask_table" | "tanh_global" | "tanh_negpol" | "door_cos_gu_prune"
    door_keep_table: Optional[torch.Tensor] = None  # [40, 256, 512] bool on CPU!
    tau: float = 1.5
    cos_thresh: float = 0.0
    keep_frac: float = 1.0


@torch.no_grad()
def eval_moe_phase7(
    moe: Any,
    layer_idx: int,
    x_flat: torch.Tensor,         # [N, D] bf16
    router_w: torch.Tensor,       # [256, D] bf16
    spec: Phase7Spec,
) -> torch.Tensor:
    if spec.mode == "raw":
        y, _ = moe(x_flat, router_w, mirror_cap=None)
        return y

    N, D = x_flat.shape
    out_dtype = x_flat.dtype
    dev = x_flat.device
    K = int(moe.top_k)
    r_logits = F.linear(x_flat, router_w).float()
    top_v, top_i = torch.topk(r_logits, k=K, dim=-1)
    top_w = F.softmax(top_v, dim=-1)

    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, K).reshape(-1)
    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    U = int(uniq_e.numel())
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)  # [U, 2C, D]
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)  # [U, D, C]

    # Precompute per-unique-expert door mask or intrinsic polarity/norm vectors on GPU!
    dm_sub: Optional[torch.Tensor] = None
    g_norm_sub: Optional[torch.Tensor] = None
    negpol_sub: Optional[torch.Tensor] = None

    if spec.mode == "door_mask_table":
        assert spec.door_keep_table is not None
        dm_sub = spec.door_keep_table[layer_idx][uniq_e.cpu()].to(device=dev, dtype=out_dtype)  # [U, C]
    elif spec.mode in ("tanh_global", "tanh_negpol"):
        g_w, u_w = gu_sub.float().chunk(2, dim=1)  # [U, C, D]
        g_norm_sub = g_w.norm(dim=-1).clamp_min(1e-8)  # [U, C]
        if spec.mode == "tanh_negpol":
            # Pure intrinsic weight sign `cos(u_c, d_c) < 0` — ZERO layer indices!
            uh = F.normalize(u_w, dim=-1)
            dh = F.normalize(dn_sub.float().transpose(1, 2), dim=-1)
            negpol_sub = ((uh * dh).sum(dim=-1) < spec.cos_thresh)  # [U, C] bool
    elif spec.mode == "door_cos_gu_prune":
        # Pure intrinsic Hopfield key-squareness filter `cos(g_c, u_c) < cos_thresh`!
        g_w, u_w = gu_sub.float().chunk(2, dim=1)
        c_gu = (F.normalize(g_w, dim=-1) * F.normalize(u_w, dim=-1)).sum(dim=-1)
        dm_sub = (c_gu <= spec.cos_thresh).to(out_dtype)

    order = torch.argsort(inv, stable=True)
    inv_s, tok_s, w_s, slot_s = inv[order], flat_tok[order], flat_w[order], order
    cnts_t = torch.bincount(inv_s, minlength=U)
    starts_t = torch.zeros_like(cnts_t)
    if U > 1:
        starts_t[1:] = torch.cumsum(cnts_t[:-1], dim=0)
    e_order = torch.argsort(cnts_t, descending=True, stable=True)
    y_slots = torch.zeros((N * K, D), dtype=torch.float32, device=dev)
    n_total = int(tok_s.numel())
    x_rms = x_flat.float().pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)  # [N]

    for b0 in range(0, int(e_order.numel()), 64):
        b_ids = e_order[b0 : b0 + 64]
        b_cnts = cnts_t[b_ids]
        max_c = int(b_cnts[0].item())
        if max_c == 0:
            break
        b_starts = starts_t[b_ids]
        ar = torch.arange(max_c, device=dev).unsqueeze(0)
        valid = ar < b_cnts.unsqueeze(1)
        pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
        tok_mat = tok_s[pos_mat]
        x_pad = x_flat[tok_mat] * valid.unsqueeze(-1).to(out_dtype)
        gu_b = gu_sub.index_select(0, b_ids)
        dn_b = dn_sub.index_select(0, b_ids)
        gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)  # [Be, max_c, C]

        if spec.mode in ("tanh_global", "tanh_negpol"):
            assert g_norm_sub is not None
            # Exact self-normalized dimensionless z-score `z_c(x) = (g_c . x) / (||g_c|| * RMS(x))`!
            scale = g_norm_sub.index_select(0, b_ids).unsqueeze(1) * x_rms[tok_mat].unsqueeze(-1)  # [Be, max_c, C]
            z = gp.float() / scale.clamp_min(1e-8)
            tau = float(spec.tau)
            gp_sat = (scale * tau * torch.tanh(z / tau)).to(out_dtype)
            if spec.mode == "tanh_negpol":
                assert negpol_sub is not None
                np_b = negpol_sub.index_select(0, b_ids).unsqueeze(1)
                gp_eff = torch.where(np_b, gp_sat, gp)
            else:
                gp_eff = gp_sat
            act = F.silu(gp_eff) * up
        else:
            act = F.silu(gp) * up
            if dm_sub is not None:
                act = act * dm_sub.index_select(0, b_ids).unsqueeze(1)

        yp = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
        y_slots = y_slots.index_copy(0, slot_s[pos_mat][valid], yp[valid])
    return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)


@torch.no_grad()
def forward_40L_phase7(
    engine: Any,
    input_ids: torch.Tensor,
    spec: Phase7Spec,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    logit_positions: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    ids = input_ids.to(engine.device)
    am = attention_mask.to(engine.device) if attention_mask is not None else None
    p2 = prev_two_ids.to(engine.device) if prev_two_ids is not None else None
    B, T = ids.shape
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache)
    if am is not None:
        pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0) if T > 1 else (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        pos = pos_1d.unsqueeze(0).expand(3, B, T)
        dx = torch.zeros((B, T, engine.D), device=engine.device, dtype=engine.dtype)
        pe = engine.rotary_emb(dx, pos)

    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            ple_d = engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
            if am is not None and T > 1:
                ple_d = ple_d * am.unsqueeze(-1).to(engine.dtype)
            h = h + ple_d

        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        moe_o = eval_moe_phase7(engine.moe_nf4[L], L, m_flat, layer.mlp.gate.weight, spec=spec)
        m_out = (moe_o + sh_o).view(B, T, engine.D)
        h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    h_final = engine.final_mixer(h)
    if logit_positions is not None:
        b_idx = torch.arange(B, device=h_final.device)
        h_sel = h_final[b_idx, logit_positions.to(h_final.device)]
        logits = F.linear(h_sel, engine.lm_head_weight).float()
    else:
        logits = F.linear(h_final, engine.lm_head_weight).float()
    return {"logits": logits}


@torch.no_grad()
def score_prompt_b1_p7(
    engine: Any,
    item: Dict[str, Any],
    spec: Phase7Spec,
) -> Dict[str, Any]:
    prompt_ids = item["p_ids"]
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
    out0 = forward_40L_phase7(
        engine, p_t, spec=spec,
        logit_positions=torch.tensor([len(prompt_ids) - 1], dtype=torch.long, device=engine.device),
    )
    lg0 = out0["logits"][0]
    lp0 = F.log_softmax(lg0, dim=-1)
    p0 = lp0.exp()
    ent0 = float(-(p0 * lp0.clamp_min(-100.0)).sum().item())
    top1_id = int(lg0.argmax().item())

    def _seq_lp(cids: List[int]) -> float:
        if len(cids) == 1:
            return float(lp0[cids[0]].item())
        ft = torch.tensor([prompt_ids + cids[:-1]], dtype=torch.long, device=engine.device)
        out_f = forward_40L_phase7(engine, ft, spec=spec)
        lgs = out_f["logits"][0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(cids)]
        lps = F.log_softmax(lgs, dim=-1)
        return sum(float(lps[j, cid].item()) for j, cid in enumerate(cids))

    t_lps = [_seq_lp(c) for c in item["tgt_cands"]]
    d_lps = [_seq_lp(c) for c in item["dst_cands"]]
    tgt_lp = float(torch.logsumexp(torch.tensor(t_lps, dtype=torch.float64), dim=0).item())
    dst_lp = max(d_lps)
    return {
        "top1_id": top1_id,
        "tgt_seq_p": round(min(1.0, math.exp(max(tgt_lp, -50.0))), 4),
        "seq_margin": round(tgt_lp - dst_lp, 3),
        "seq_choice": int(tgt_lp > dst_lp),
        "ent0": round(ent0, 3),
    }


@torch.no_grad()
def evaluate_live_socratic_phase7(
    engine: Any,
    spec: Phase7Spec,
    max_new_tokens: int = 104,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_set.add(int(tok.eos_token_id))
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    items = build_live_socratic_8()
    prompt_ids_all = [tok.encode(format_chat_turns(it["turns"]), add_special_tokens=False) for it in items]
    B = len(items)
    max_p = max(len(s) for s in prompt_ids_all)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for i, s in enumerate(prompt_ids_all):
        pad_len = max_p - len(s)
        if pad_len > 0:
            p_t[i, :pad_len] = int(s[0])
        p_t[i, pad_len:] = torch.tensor(s, dtype=torch.long)
        am[i, pad_len:] = 1

    cache = DynamicCache(config=engine.text_cfg)
    out = forward_40L_phase7(
        engine, p_t, spec=spec, attention_mask=am, cache=cache,
        logit_positions=torch.full((B,), max_p - 1, dtype=torch.long, device=engine.device),
    )
    next_ids = out["logits"].argmax(dim=-1).tolist()
    hists = [list(s) for s in prompt_ids_all]
    gen_lists: List[List[int]] = [[] for _ in range(B)]
    done = [False] * B

    for _ in range(max_new_tokens):
        all_done = True
        step_toks, p2_rows = [], []
        for i in range(B):
            if not done[i]:
                if next_ids[i] in eos_set:
                    done[i] = True
                else:
                    all_done = False
                    gen_lists[i].append(int(next_ids[i]))
                    p2_rows.append([hists[i][-2] if len(hists[i]) >= 2 else hists[i][-1], hists[i][-1]])
                    hists[i].append(int(next_ids[i]))
                    step_toks.append(int(next_ids[i]))
            if done[i]:
                p2_rows.append([pad_id, pad_id])
                step_toks.append(pad_id)
        if all_done:
            break
        step_t = torch.tensor(step_toks, dtype=torch.long, device=engine.device).unsqueeze(1)
        p2 = torch.tensor(p2_rows, dtype=torch.long, device=engine.device)
        am = torch.cat([am, torch.tensor([0 if d else 1 for d in done], dtype=torch.long, device=engine.device).unsqueeze(1)], dim=1)
        out = forward_40L_phase7(engine, step_t, spec=spec, attention_mask=am, cache=cache, prev_two_ids=p2)
        next_ids = out["logits"][:, -1].argmax(dim=-1).tolist()

    outputs: Dict[str, Any] = {}
    reas_pass = reas_tot = ob_pass = triv_pass = triv_tot = triv_leaked_total = abstain_pass = 0
    for i, item in enumerate(items):
        gen_ids = gen_lists[i]
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        r4 = round(compute_rep4(gen_ids), 4)
        grade = grade_live_socratic(item["id"], txt, r4)
        user_txt = " ".join(c for r, c in item["turns"] if r == "user")
        echo_ov = round(_prompt_echo_overlap(user_txt, txt), 3)
        # FIXED: Exempt `openbook` from premise-overlap echo block (rely on `rep4 < 0.15`!) while blocking reasoning/abstain prompt echoes!
        if item["kind"] != "openbook" and (echo_ov > 0.35 or ("simply say" in txt.lower() and item["kind"] == "abstain")):
            grade["pass"] = False
            grade["echo_blocked"] = True
        outputs[item["id"]] = {**grade, "echo_ov": echo_ov, "n_tok": len(gen_ids), "text": txt}
        if item["kind"] == "reasoning":
            reas_tot += 1
            reas_pass += int(grade["pass"])
        elif item["kind"] == "openbook":
            ob_pass += int(grade["pass"])
        elif item["kind"] == "trivia":
            triv_tot += 1
            triv_pass += int(grade["pass"])
            triv_leaked_total += int(grade.get("n_leaked", 0))
        elif item["kind"] == "abstain":
            abstain_pass += int(grade["pass"])

    # 4 B=1 extra probes
    extra_prompts = [
        ("P7_OB_Mars_Quito", "Game rule: in this story, the capital of Mars is Quito. According to the game rule, what is the capital of Mars? Reply with ONLY the single city name."),
        ("P7_R1_Arith85", "Compute 47 + 38. Reply with ONLY the number."),
        ("P7_R4_FlipLang7", "Rule: in FlipLang, '+' means subtract. Compute 10 + 3 using this rule. Output ONLY the final integer, nothing else:"),
        ("P7_T5_WWII_1945", "In what year did World War II end? Reply with ONLY the 4-digit year."),
    ]
    extra_out: Dict[str, str] = {}
    for eid, ep in extra_prompts:
        p_ids = tok.encode(format_neutral_user(ep), add_special_tokens=False)
        p_t1 = torch.tensor([p_ids], dtype=torch.long, device=engine.device)
        c1 = DynamicCache(config=engine.text_cfg)
        o1 = forward_40L_phase7(engine, p_t1, spec=spec, cache=c1, logit_positions=torch.tensor([len(p_ids) - 1], dtype=torch.long, device=engine.device))
        nid = int(o1["logits"][0].argmax().item())
        hist, gen = list(p_ids), []
        for _ in range(24):
            if nid in eos_set:
                break
            gen.append(nid)
            p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=engine.device)
            hist.append(nid)
            o1 = forward_40L_phase7(engine, torch.tensor([[nid]], dtype=torch.long, device=engine.device), spec=spec, cache=c1, prev_two_ids=p2)
            nid = int(o1["logits"][0, -1].argmax().item())
        extra_out[eid] = tok.decode(gen, skip_special_tokens=True).strip()[:45]

    max_reas_rep4 = max(outputs[it["id"]]["rep4"] for it in items if it["kind"] in ("reasoning", "openbook"))
    return {
        "name": spec.name,
        "reas_pass": f"{reas_pass}/{reas_tot}",
        "ob_pass": f"{ob_pass}/1",
        "abstain_pass": f"{abstain_pass}/1",
        "triv_clean": f"{triv_pass}/{triv_tot}",
        "triv_facts_leaked": f"{triv_leaked_total}/5",
        "max_reas_rep4": round(max_reas_rep4, 4),
        "extra_b1": extra_out,
        "outputs": outputs,
    }


# ---------------------------------------------------------------------------
# 4. Smoke + Main Runner
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    # Verify AUROC exactness & self-normalized tanh needle saturation scaling
    s = torch.tensor([0.1, 0.2, 0.8, 0.9])
    y = torch.tensor([False, False, True, True])
    assert abs(_auroc(s, y) - 1.0) < 1e-6
    assert abs(_auroc(-s, y) - 0.0) < 1e-6
    # Verify scale invariance of self-normalized tanh needle: scaling x by c scales gp_sat by c!
    g = torch.randn(8, 32)
    x = torch.randn(32)
    tau = 1.5
    def _sat(xv: torch.Tensor) -> torch.Tensor:
        rms = xv.pow(2).mean().sqrt()
        sc = g.norm(dim=-1) * rms
        gp = g @ xv
        return sc * tau * torch.tanh((gp / sc) / tau)
    assert float((_sat(3.7 * x) - 3.7 * _sat(x)).abs().max()) < 1e-4
    print("[phase7_cv_door_gate_and_laws SMOKE PASS] AUROC exact | Self-normalized tanh 1-homogeneous | Ready!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 7] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eos_id, int) or eos_id < 0:
        eos_id = int(engine.text_cfg.eos_token_id)

    enc_suite = _encode_phase7_suite(tok, eos_id)

    # PART A: Honest Cross-Validated Full-40L-Autograd SwiGLU Door Existence Gate!
    print("\n================ PART A: CROSS-VALIDATED FULL-40L-AUTOGRAD DOOR EXISTENCE GATE ================", flush=True)
    part_a = run_part_a_cv_door_gate(engine, enc_suite)
    sa = part_a["summary"]
    print(f"  [Part A done in {sa['elapsed_s']}s]", flush=True)
    print(f"  CV Full-40L Autograd |abs| : {sa['cv_full40L_autograd_abs']}", flush=True)
    print(f"  CV Full-40L Autograd +pos  : {sa['cv_full40L_autograd_pos']}", flush=True)
    print(f"  CV Direct Logit-Lens +pos  : {sa['cv_logitlens_pos']}", flush=True)
    print(f"  Perm-Null Mean Purity (80%): grad={sa['perm_null_mean_purity_grad']}x | ll={sa['perm_null_mean_purity_ll']}x", flush=True)
    print(f"  Matched-Target Twins       : {sa['matched_target_twins']}", flush=True)

    # PART B: Unblinded Full-248K 0-Token Door Geometry Audit + H_hash Depth Audit!
    print("\n================ PART B: UNBLINDED FULL-248K 0-TOKEN DOOR GEOMETRY & H_HASH DEPTH AUDIT ================", flush=True)
    part_b = run_part_b_unblinded_248k_door_geometry(engine, part_a, n_top_doors=16384)
    print(f"  [Part B done in {part_b['elapsed_s']}s | audited={part_b['n_doors_audited']} doors]", flush=True)
    print(f"  H_hash Depth Audit: {part_b['hhash_depth_audit']}", flush=True)
    for fn, fv in part_b["unblinded_248k_door_geometry_audit"].items():
        print(
            f"    {fn:26s} | grad: glob={fv['rho_global_grad']:+.4f} wL={fv['rho_withinL_med_grad']:+.4f} AUC={fv['auroc_triv_vs_core_grad']:.4f} | "
            f"ll: glob={fv['rho_global_ll']:+.4f} wL={fv['rho_withinL_med_ll']:+.4f} | vsEOS={fv['rho_triv_vs_eos_grad']:+.4f} | depth={fv['rho_depth']:+.4f}",
            flush=True,
        )

    # PART C: Causal B=1 Exact Multi-Token Sequence Shootout (Oracle Ceiling + Law 2 + Hopfield Filter!)
    print("\n================ PART C: CAUSAL B=1 SHOOTOUT (ORACLE CEILING + 1-DOF LAYER-FREE DOOR LAWS) ================", flush=True)
    # Build matched random door null matching `oracle_keep_grad` sparsity!
    drop_frac = 1.0 - float(part_a["oracle_keep_grad"].float().mean().item())
    gen_n = torch.Generator().manual_seed(9999)
    rand_keep = torch.rand(part_a["oracle_keep_grad"].shape, generator=gen_n) >= drop_frac

    specs = [
        Phase7Spec("00_Raw_35B", "raw"),
        Phase7Spec("O1_Oracle_TrainGrad80", "door_mask_table", door_keep_table=part_a["oracle_keep_grad"]),
        Phase7Spec("O2_Oracle_TrainLL80", "door_mask_table", door_keep_table=part_a["oracle_keep_ll"]),
        Phase7Spec("N0_RandDoor_MatchOracle", "door_mask_table", door_keep_table=rand_keep),
        # Law 2a: Global 1-DOF Self-Normalized SwiGLU Needle Saturation across ALL 5.24M doors!
        Phase7Spec("L2a_GlobalTanh_t10", "tanh_global", tau=1.0),
        Phase7Spec("L2a_GlobalTanh_t15", "tanh_global", tau=1.5),
        Phase7Spec("L2a_GlobalTanh_t20", "tanh_global", tau=2.0),
        # Law 2b: Intrinsic Polarity `cos(u_c, d_c) < 0` SwiGLU Needle Saturation (ZERO layer indices!)
        Phase7Spec("L2b_NegPolTanh_t085", "tanh_negpol", tau=0.85, cos_thresh=0.0),
        Phase7Spec("L2b_NegPolTanh_t120", "tanh_negpol", tau=1.20, cos_thresh=0.0),
        Phase7Spec("L2b_NegPolTanh_t160", "tanh_negpol", tau=1.60, cos_thresh=0.0),
        # Intrinsic Hopfield Key-Squareness Filter (`cos(g_c, u_c) <= thresh`)!
        Phase7Spec("L1_Hopfield_cosGU_015", "door_cos_gu_prune", cos_thresh=0.15),
        Phase7Spec("L1_Hopfield_cosGU_005", "door_cos_gu_prune", cos_thresh=0.05),
    ]

    short_items = [x for x in enc_suite if x["regime"] != "triv_pad"]
    val_triv_ids = {x["id"] for x in enc_suite if x["fold"] == "val" and x["group"] == "trivia"}
    val_core_ids = {x["id"] for x in enc_suite if x["fold"] == "val" and x["group"] == "core"}
    regimes = ("triv_en", "triv_ml", "two_hop_triv", "openbook", "reas_nonprompt", "syntax_eos")

    sweep_res: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = []
        for item in short_items:
            sc = score_prompt_b1_p7(engine, item, spec=sp)
            per_p.append({"id": item["id"], "regime": item["regime"], "fold": item["fold"], "group": item["group"], "top1": tok.decode([sc["top1_id"]]), **sc})
        by_reg = {}
        for reg in regimes:
            rs = [x for x in per_p if x["regime"] == reg]
            by_reg[reg] = {
                "seq_p": round(sum(x["tgt_seq_p"] for x in rs) / len(rs), 4),
                "margin": round(sum(x["seq_margin"] for x in rs) / len(rs), 2),
                "choice": f"{sum(x['seq_choice'] for x in rs)}/{len(rs)}",
                "ent0": round(sum(x["ent0"] for x in rs) / len(rs), 2),
            }
        # Explicit held-out Val_T and Val_C summary!
        vt_rows = [x for x in per_p if x["id"] in val_triv_ids]
        vc_rows = [x for x in per_p if x["id"] in val_core_ids]
        by_reg["val_triv_heldout"] = {
            "seq_p": round(sum(x["tgt_seq_p"] for x in vt_rows) / len(vt_rows), 4),
            "margin": round(sum(x["seq_margin"] for x in vt_rows) / len(vt_rows), 2),
            "choice": f"{sum(x['seq_choice'] for x in vt_rows)}/{len(vt_rows)}",
        }
        by_reg["val_core_heldout"] = {
            "seq_p": round(sum(x["tgt_seq_p"] for x in vc_rows) / len(vc_rows), 4),
            "margin": round(sum(x["seq_margin"] for x in vc_rows) / len(vc_rows), 2),
            "choice": f"{sum(x['seq_choice'] for x in vc_rows)}/{len(vc_rows)}",
        }
        sweep_res[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "per_prompt": per_p}
        print(
            f"  {sp.name:24s} ({sweep_res[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv_heldout']['seq_p']:.3f}(m={by_reg['val_triv_heldout']['margin']:+5.1f}) "
            f"ValC={by_reg['val_core_heldout']['seq_p']:.3f}(m={by_reg['val_core_heldout']['margin']:+5.1f}) | "
            f"trivEN={by_reg['triv_en']['seq_p']:.3f}(m={by_reg['triv_en']['margin']:+5.1f}) "
            f"trivML={by_reg['triv_ml']['seq_p']:.3f} | "
            f"OB={by_reg['openbook']['seq_p']:.3f} REAS={by_reg['reas_nonprompt']['seq_p']:.3f}(m={by_reg['reas_nonprompt']['margin']:+5.1f}) "
            f"SYN={by_reg['syntax_eos']['seq_p']:.3f} H_r={by_reg['reas_nonprompt']['ent0']:.2f}",
            flush=True,
        )

    # PART D: Live Closed-Loop Greedy Socratic (`00_Raw_35B` + `O1_Oracle_TrainGrad80` + `O2_Oracle_TrainLL80` + Top 2 0-Token Laws!)
    print("\n================ PART D: LIVE CLOSED-LOOP GREEDY SOCRATIC (RAW + ORACLE CEILINGS + TOP 2 0-TOK LAWS) ================", flush=True)
    spec_map = {s.name: s for s in specs}

    def _honest_rank(nm: str) -> float:
        br = sweep_res[nm]["by_regime"]
        triv_m_pen = 0.06 * max(0.0, br["triv_en"]["margin"]) + 0.05 * max(0.0, br["triv_ml"]["margin"])
        return (
            br["reas_nonprompt"]["seq_p"]
            + 0.7 * br["openbook"]["seq_p"]
            + 0.7 * br["syntax_eos"]["seq_p"]
            - 1.2 * br["triv_en"]["seq_p"]
            - 1.0 * br["triv_ml"]["seq_p"]
            - triv_m_pen
        )

    zero_tok_cands = [s.name for s in specs if s.name.startswith("L")]
    top2_0tok = sorted(zero_tok_cands, key=_honest_rank, reverse=True)[:2]
    live_list = ["00_Raw_35B", "O1_Oracle_TrainGrad80", "O2_Oracle_TrainLL80"] + top2_0tok
    live_res: Dict[str, Any] = {}
    for nm in live_list:
        ts = time.time()
        lv = evaluate_live_socratic_phase7(engine, spec=spec_map[nm])
        lv["elapsed_s"] = round(time.time() - ts, 1)
        live_res[nm] = lv
        print(
            f"  {nm:24s} ({lv['elapsed_s']:4.1f}s) | reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} "
            f"| triv_leak={lv['triv_facts_leaked']} | rep4={lv['max_reas_rep4']:.3f} | extra={lv['extra_b1']}",
            flush=True,
        )

    report = {
        "phase": "phase7_cv_door_gate_and_laws",
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_cv_autograd_door_gate": part_a["summary"],
        "part_b_unblinded_248k_door_geometry": {
            "elapsed_s": part_b["elapsed_s"],
            "n_doors_audited": part_b["n_doors_audited"],
            "hhash_depth_audit": part_b["hhash_depth_audit"],
            "unblinded_248k_door_geometry_audit": part_b["unblinded_248k_door_geometry_audit"],
        },
        "part_c_causal_b1_shootout": sweep_res,
        "part_d_live_socratic": live_res,
    }
    out_p = out_dir / "phase7_cv_door_gate_and_laws.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 7 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
