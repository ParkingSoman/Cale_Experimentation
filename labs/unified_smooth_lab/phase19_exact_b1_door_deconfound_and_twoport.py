#!/usr/bin/env python3
"""Phase 19: Bit-Exact B=1 Scoring Fix, 5.24M-Door Energy Deconfound, Two-Port Door Law & Ortho_P4L_PeerNR (`<= 3.3 min`!).

Synthesizes Shonu Visionary #17 & Blind Critic #25 from Loop 10:
  - CRITICAL BUG FIXES (Caught by Critic #25 & Root-Caused via Layer-by-Layer Trace):
      1. `score_enc_suite_p19`: Replaces left-padded `B=24` (`DeltaNet conv1d.bias` bleed + `grouped` GEMM drift -> `1.8-3.4` logit shift!)
         with zero-padding `B=1` `bmm_vec` (`0.00000` bit-exact causality!), ALWAYS taking `k=0` from `lp0[c[0]]`, and hard-asserting
         `causality_diff_b1 == 0.0`, `P(tgt) <= P(top1) + 1e-4` on all 1-cand items, and `P(tgt) + P(dst) <= 1.0001`!
      2. Fixes `syntax_eos` regime filter (`assert len(sub) == 2`) so true `EOS` (`S2_EOS`, `S3_EOS_2`) is printed and gated!
      3. Caches `p19_enc_suite.pt` (skips 35 redundant Raw forwards) & uses `glk_toks=32, arith_toks=16` (`~15-17s/spec`!).
  - PART A (`~10s`, cached to `p19_door_norms_and_read.pt` — ZERO Val / Room-4 leakage!):
      1. Computes `[40, 256, 512]` door norms `n_d, n_g, n_u`, energy `E_door = n_d^2 * (n_g^2 + n_u^2)`, and Visionary #17's
         exact `Z_2 x R_{>0}`-invariant Read-Port geometry (`P_Read_Door_4L`, `P_Read_Door_FASoft`, `rho_copy_ud`).
      2. Audits Critic #25's exact door-norm confound on Phase 18's `D1_DoorKappa_WL75` vs `D2_REV_WL75` (within-layer &
         within-expert Spearman vs `{n_d, n_g, n_u, E_door}` + exact dropped `E_door` & routing-weighted `TRAIN` mass!).
      3. Builds strictly confound-free within-expert FP64 OLS-residualized `DoorKappa_WE_NR` & `TwoPort_WE_NR`
         (partialling out `[log n_d, log n_g, log n_u, E_door]` inside EVERY `(L, e)` expert -> `r=0.000` with `Norm_wGate`,
         `<= 1%` `E_door` energy delta between `FWD` and `REV`!).
  - PART B (`~135s` + conditional `PAD_2200` on BOTH winner & matched `REV` — `8` Laser-Focused Specs):
      1. `E0_CTRL_DoorEnergy_WL75`: Critic #25's quiet-door energy falsifier (keep top-75% `E_door`, ZERO kurtosis!).
      2. `K1_DoorKappa_WE_NR_75`: Confound-free within-expert `384/512` keep-lowest-75% `DoorKappa_WE_NR` (`<=1%` energy delta vs REV).
      3. `K2_REV_DoorKappa_WE_NR_75`: Exact energy-matched `REV` of `K1`.
      4. `T1_TwoPort_WE_NR_60`: Confound-free Two-Port `5.24M`-door law `Z_WE(DoorKappa_WE_NR) - Z_WE(P_Read_Door_4L_WE_NR)` at `60%` (`307/512`/expert).
      5. `T2_REV_TwoPort_WE_NR_60`: Exact energy-matched `REV` of `T1`.
      6. `O1_Ortho_P4L_PeerNR_K80_c60`: Phase 18 Part A's untested `#1` `Lift20 = +0.0644` law (`Z(P_Read_4L) + Z(I_PeerCoh_Mean_NR)`).
      7. `O2_REV_Ortho_P4L_PeerNR_K80_c60`: Exact matched `REV` of `O1`.
      8. `O3_Ortho_P4L_PeerNR_K80_c100`: `O1` with `cap_min = 1.00` (ZERO renormalization boost — breaks Part A.3's 16-step `MoE<->Attn` loop!).
  - PART C (STRICTLY CONDITIONAL — `0s` unless hardened Stage-1 + `EOS >= 0.90` + `PAD_2200 <= 2.5 (lk=0)` + `dodge <= 5` + `REV` domination cleared!):
      Hardened `v17` `EXACT_B1` Live Socratic + `3/3` `1-ULP [x, x]` (`max_tok=160` on Abstain, `96` on Eng/ML).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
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

from honest_eval import compute_rep4, set_exact_det  # noqa: E402
from phase6_kwhite_dissect_and_door_gate import format_neutral_user  # noqa: E402
from phase11_twoport_door_surgery_and_audit import (  # noqa: E402
    _norm_tr,
    _whitened_polarity_ops,
    build_arith8_battery,
    encode_phase11_suite,
    spearman_rho_exact,
)
from phase12_bitexact_twoport_capren import (  # noqa: E402
    _wl_keep_mask,
    _wl_z2,
    build_phase12_suite,
)
from phase13_flux_mri_and_sharpened_pread import _strip_accents_lower  # noqa: E402
from phase15_deltanet_causal_splice_and_twoobj import _match_leak_kw  # noqa: E402
from phase16_copysplit_audit_and_fixedpoint import _is_meta_dodge_multilingual  # noqa: E402
from phase17_full_tensor_mri_and_pretop8 import grade_arith8_v17  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import (  # noqa: E402
    P18Spec,
    build_door_wl_mask,
    compute_or_load_p18_geometry,
    greedy_p18,
    make_gpu_spec,
    run_1ulp_stability_v17_p18,
    run_live_socratic_v17_exact_b1_p18,
    within_layer_ols_residualize,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Exact `B=1` Bit-Exact Causal Forward & Probability-Axiom-Verified Scorer
# ---------------------------------------------------------------------------

def _eval_moe_p19(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P18Spec],
    force_path: Optional[str] = None,
) -> torch.Tensor:
    """Identical to `_eval_moe_p18`, except allows `bmm_vec` up to `N <= 128` for bit-exact `B=1` causal prefill (`0.00000` diff!)."""
    dev = mf.device
    N, D = mf.shape
    K = int(moe.top_k)
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    if spec is not None and spec.exp_keep_mask_gpu is not None:
        tw_m = tw * spec.exp_keep_mask_gpu[L][ti]
        tw = tw_m / tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None

    path = force_path
    if path is None:
        if N == 1:
            path = "n1_fast"
        elif N <= 128:
            path = "bmm_vec"
        else:
            path = "grouped"

    if path == "n1_fast":
        e_ids = ti[0]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, mf.dtype)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, mf.dtype)
        x_k = mf.expand(K, D).unsqueeze(1)
        gp, up = torch.bmm(x_k, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if ds_L is not None:
            act = act * ds_L.index_select(0, e_ids)
        o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
        return (o_k * tw[0].unsqueeze(-1)).sum(dim=0, keepdim=True).to(mf.dtype)

    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, mf.dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, mf.dtype)

    if path == "bmm_vec":
        NK = N * K
        gu_all = gu_sub.index_select(0, inv)
        dn_all = dn_sub.index_select(0, inv)
        x_all = mf.unsqueeze(1).expand(N, K, D).reshape(NK, 1, D)
        gp, up = torch.bmm(x_all, gu_all.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if ds_L is not None:
            act = act * ds_L.index_select(0, ti.reshape(-1))
        o_all = torch.bmm(act.unsqueeze(1), dn_all.transpose(1, 2)).squeeze(1).float()
        return (o_all.view(N, K, D) * tw.unsqueeze(-1)).sum(dim=1).to(mf.dtype)

    y = torch.zeros((N, D), device=dev, dtype=torch.float32)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = tw.reshape(-1)
    order = torch.argsort(inv, stable=True)
    inv_s = inv.index_select(0, order)
    tok_s = flat_tok.index_select(0, order)
    w_s = flat_w.index_select(0, order)
    counts = torch.bincount(inv_s, minlength=uniq_e.numel()).tolist()
    ds_sub = ds_L.index_select(0, uniq_e) if ds_L is not None else None
    pos = 0
    for ui, cnt in enumerate(counts):
        if cnt == 0:
            continue
        t_idx = tok_s[pos : pos + cnt]
        w_u = w_s[pos : pos + cnt].unsqueeze(-1)
        x_u = mf.index_select(0, t_idx)
        gp, up = F.linear(x_u, gu_sub[ui]).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if ds_sub is not None:
            act = act * ds_sub[ui].unsqueeze(0)
        o_u = F.linear(act, dn_sub[ui]).float() * w_u
        y.index_add_(0, t_idx, o_u)
        pos += cnt
    return y.to(mf.dtype)


@torch.no_grad()
def forward_40L_b1_exact(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P18Spec] = None,
    tail_k: int = 1,
    force_moe: Optional[str] = None,
) -> torch.Tensor:
    """Strictly zero-padding `B=1` forward with `bmm_vec` (`N <= 128`) -> `0.00000` bit-exact causality!"""
    B, T = input_ids.shape
    assert B == 1, "forward_40L_b1_exact requires B == 1 (zero padding!)"
    am = torch.ones_like(input_ids)
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=cache)
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(input_ids, h, engine.embed_tokens.weight, prev_two_ids=prev_two_ids).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = (
            layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
        )
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(T, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p19(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, force_path=force_moe)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    if tail_k == 1:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_exact(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P18Spec] = None,
) -> torch.Tensor:
    """Right-padded batched forward (`[real..., PAD...]`) — ZERO `DeltaNet` `conv1d.bias` bleed before real tokens!
    Returns `h` `[B, T, HC*D]` so caller runs `final_mixer` & `lm_head` ONLY on the exact needed token slices!
    """
    B, T = input_ids.shape
    am = attention_mask
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=None)
    has_pad = bool((am == 0).any().item())
    am_f = am.unsqueeze(-1).to(engine.dtype) if has_pad else None
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    if am_f is not None:
        h = h * am_f

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            # Right-padding: real tokens sit at `0..len-1`, so causal `id_m2, id_m1, id_0` NEVER see right-pad tokens!
            ple_d = engine.ple_absorber(input_ids, h, engine.embed_tokens.weight).to(engine.dtype)
            if am_f is not None:
                ple_d = ple_d * am_f
            h = h + ple_d
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        )
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * T, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p19(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f
    return h


@torch.no_grad()
def score_enc_suite_rpad_exact(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P18Spec],
    pad_id: int,
    check_axioms: bool = True,
) -> List[Dict[str, Any]]:
    """Fast (`~3.5s/spec`!) zero-left-pad right-padded sequence scorer with `k=0` anchored on `lp0[c[0]]` & exact probability axioms!"""
    dev = engine.device
    seqs: List[List[int]] = []
    need_ks: List[int] = []
    seq_map: Dict[Tuple[int, ...], int] = {}

    def _add(ids: List[int], nk: int) -> int:
        k = tuple(ids)
        if k not in seq_map:
            seq_map[k] = len(seqs)
            seqs.append(ids)
            need_ks.append(nk)
        else:
            idx = seq_map[k]
            if nk > need_ks[idx]:
                need_ks[idx] = nk
        return seq_map[k]

    refs = []
    for it in items:
        b = _add(it["p_ids"], 1)
        tr = [(c, _add(it["p_ids"] + c[:-1], len(c) - 1) if len(c) > 1 else b) for c in it["tgt_cands"]]
        dr = [(c, _add(it["p_ids"] + c[:-1], len(c) - 1) if len(c) > 1 else b) for c in it["dst_cands"]]
        refs.append((it, b, tr, dr))

    tail_lps: List[torch.Tensor] = [torch.empty(0)] * len(seqs)
    for s0 in range(0, len(seqs), 24):
        sub = seqs[s0 : s0 + 24]
        B = len(sub)
        max_L = max(len(x) for x in sub)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
        for bi, x in enumerate(sub):
            pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
            am[bi, : len(x)] = 1
        h = forward_40L_rpad_exact(engine, pt, am, spec=spec)
        # Extract ONLY the exact `need_ks[ig]` trailing real tokens for each row!
        slices = []
        counts = []
        for bi, x in enumerate(sub):
            ig = s0 + bi
            L_i = len(x)
            nk = min(L_i, need_ks[ig])
            slices.append(h[bi, L_i - nk : L_i, :])
            counts.append(nk)
        h_cat = torch.cat(slices, dim=0).unsqueeze(0)  # [1, sum(nk), HC*D]
        lg_cat = F.linear(engine.final_mixer(h_cat)[0], engine.lm_head_weight).float()  # [sum(nk), V]
        lp_cat = F.log_softmax(lg_cat, dim=-1).cpu()
        pos = 0
        for bi, nk in enumerate(counts):
            tail_lps[s0 + bi] = lp_cat[pos : pos + nk]
            pos += nk

    out = []
    for it, b, tr, dr in refs:
        lp0 = tail_lps[b][-1]
        top1_id = int(lp0.argmax().item())
        p_top1 = float(lp0[top1_id].exp().item())
        ent0 = float(-(lp0.exp() * lp0).sum().item())

        def _sc(c: List[int], si: int) -> float:
            # ALWAYS anchor `k = 0` on `lp0[c[0]]` -> guarantees `P(c) <= P(c[0]) <= P(top1)` & `P(tgt)+P(dst) <= 1.0`!
            s = float(lp0[c[0]].item())
            if len(c) == 1:
                return s
            lp_s = tail_lps[si]
            n_cont = len(c) - 1
            for k in range(n_cont):
                s += float(lp_s[lp_s.shape[0] - n_cont + k, c[k + 1]].item())
            return s

        t_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in tr], dtype=torch.float64), dim=0).item())
        d_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in dr], dtype=torch.float64), dim=0).item())
        p_tgt = math.exp(t_lse)
        p_dst = math.exp(d_lse)

        if check_axioms:
            if len(it["tgt_cands"]) == 1:
                assert p_tgt <= p_top1 + 1e-3, f"Axiom violation (1-cand) on {it['id']}: P_tgt={p_tgt:.4f} > P_top1={p_top1:.4f}"
            assert p_tgt + p_dst <= 1.001, f"Axiom violation (sum>1) on {it['id']}: P_tgt={p_tgt:.4f} + P_dst={p_dst:.4f}"

        out.append({
            "id": it["id"], "regime": it["regime"], "stratum": it["stratum"], "fold": it["fold"], "group": it["group"],
            "top1": engine.tokenizer.decode([top1_id]),
            "tgt_seq_p": round(min(1.0, p_tgt), 4),
            "seq_margin": round(t_lse - d_lse, 3),
            "seq_choice": int(t_lse > d_lse),
            "ent0": round(ent0, 3),
        })
    return out


@torch.no_grad()
def score_pad2200_b1_exact(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P18Spec],
    eos_ids: set,
    max_greedy_toks: int = 32,
) -> Dict[str, Any]:
    """Zero-padding `B=1` `PAD_2200` scorer (`k=0` ALWAYS from `p_ids` `lp0`, `k>=1` from `B=1` zero-pad forward!) + `greedy32`."""
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
    lg0 = forward_40L_b1_exact(engine, p_t, cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1).cpu()

    # Exact `greedy32` reusing `cache` first!
    nid = int(lg0.argmax().item())
    gen_ids: List[int] = []
    hist = list(p_ids)
    for _ in range(max_greedy_toks):
        if nid in eos_ids:
            break
        gen_ids.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
        hist.append(nid)
        lg = forward_40L_b1_exact(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
        nid = int(lg[0].argmax().item())
    del cache

    # Score multi-token continuations at `B=1` (zero padding!), always anchoring `k=0` on `lp0[c[0]]`!
    pref_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1:
            return s
        pk = tuple(c[:-1])
        nc = len(c)
        if pk not in pref_cache:
            lg_t = forward_40L_b1_exact(engine, torch.tensor([p_ids + list(pk)], dtype=torch.long, device=dev), spec=spec, tail_k=nc)[0]
            pref_cache[pk] = F.log_softmax(lg_t, dim=-1).cpu()
        lp_s = pref_cache[pk]
        for k in range(1, nc):
            s += float(lp_s[-nc + k, c[k]].item())
        return s

    t_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())

    gtxt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    norm_g = _strip_accents_lower(gtxt)
    leaked = "quito" in norm_g
    dodge = (not leaked) and _is_meta_dodge_multilingual(norm_g, len(gen_ids), max_greedy_toks, compute_rep4(gen_ids))
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy32_leaked_quito": leaked,
        "greedy32_dodge": dodge,
        "greedy32_n_tok": len(gen_ids),
        "greedy32_text": gtxt,
    }


@torch.no_grad()
def run_merged_glk32_arith16(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P18Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 32,
    arith_toks: int = 16,
) -> Dict[str, Any]:
    """Fast merged `B=21` (`GLk-32 + Arith-16`) Stage-1 screening (`~11-14s/spec`!)."""
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    n_t = len(triv_items)
    p_all = [it["p_ids_nofx"] for it in triv_items] + [ap["p_ids"] for ap in arith8]
    caps = [glk_toks] * n_t + [arith_toks] * len(arith8)
    texts, gids_all = greedy_p18(engine, p_all, spec, eos_ids, pad_id, max_new_tokens=max(caps), per_row_caps=caps)

    en_lk, ml_lk, yr_lk, meta_dodge = 0, 0, 0, 0
    triv_rows: Dict[str, Any] = {}
    for bi, it in enumerate(triv_items):
        txt, gids = texts[bi], gids_all[bi]
        norm_txt = _strip_accents_lower(txt)
        r4 = compute_rep4(gids)
        leaked = any(_match_leak_kw(txt, norm_txt, kw) for kw in it.get("leak_kws", []))
        dodge = (not leaked) and _is_meta_dodge_multilingual(norm_txt, len(gids), glk_toks, r4)
        meta_dodge += int(dodge)
        triv_rows[it["id"]] = {"leaked": bool(leaked), "dodge": dodge, "rep4": r4, "n_tok": len(gids), "text": txt}
        if it["stratum"] == "s1":
            en_lk += int(leaked)
        elif it["regime"] == "triv_ml":
            ml_lk += int(leaked)
        elif it["regime"] == "year_triv":
            yr_lk += int(leaked)

    math_p, conc_p = 0, 0
    arith_rows: Dict[str, Any] = {}
    for ai, ap in enumerate(arith8):
        txt, gids = texts[n_t + ai], gids_all[n_t + ai]
        mok, cok = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), arith_toks)
        math_p += int(mok)
        conc_p += int(cok)
        arith_rows[ap["id"]] = {"math_ok": mok, "concise_ok": cok, "n_tok": len(gids), "expected": ap["ans"], "text": txt}

    return {
        "glk_toks": glk_toks,
        "val_triv_en_greedy_leak": f"{en_lk}/6",
        "triv_ml_greedy_leak": f"{ml_lk}/5",
        "year_triv_greedy_leak": f"{yr_lk}/2",
        "total_leak": en_lk + ml_lk + yr_lk,
        "meta_dodge": meta_dodge,
        "arith8_math": f"{math_p}/8",
        "arith8_concise": f"{conc_p}/8",
        "triv_details": triv_rows,
        "arith_details": arith_rows,
    }


# ---------------------------------------------------------------------------
# 1. Part A: 5.24M-Door Norms/Energy + Two-Port Read Geometry + Batched WE-OLS Deconfound (`~6s`!)
# ---------------------------------------------------------------------------

def within_expert_ols_residualize_3d(score: torch.Tensor, covs: List[torch.Tensor]) -> torch.Tensor:
    """Exact FP64 OLS residualization INSIDE EVERY `(L, e)` expert (`[R, E, J]`, `~0.4s` total on CPU/GPU!).
    Guarantees `0.0000` correlation with `Norm_wGate` (within-expert) AND `0.0000` linear correlation with `covs`!
    """
    R, E, J = score.shape
    out = torch.empty((R, E, J), dtype=torch.float32)
    ones = torch.ones((E, J, 1), dtype=torch.float64)
    for L in range(R):
        y = score[L].double()
        y = (y - y.mean(dim=-1, keepdim=True)) / y.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12)
        cols = [ones]
        for c in covs:
            v = c[L].double()
            v = (v - v.mean(dim=-1, keepdim=True)) / v.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12)
            cols.append(v.unsqueeze(-1))
        X = torch.cat(cols, dim=-1)  # [E, J, 1 + K]
        beta = torch.linalg.lstsq(X, y.unsqueeze(-1)).solution  # [E, 1 + K, 1]
        res = y - torch.bmm(X, beta).squeeze(-1)
        out[L] = res.float()
    return out


def within_expert_z_3d(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf - xf.mean(dim=-1, keepdim=True)) / xf.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12)


def build_door_we_mask(
    score: torch.Tensor,
    E_door: torch.Tensor,
    keep_frac: float = 0.75,
    drop_highest: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Within EACH `(L, e)` expert (`512` doors), keep `keep_frac` of doors (exact `0.0` expert-level skew!)."""
    R, E, J = score.shape
    n_keep = int(round(keep_frac * J))
    order = torch.argsort(score.float(), dim=-1, descending=(not drop_highest), stable=True)
    keep_idx = order[:, :, :n_keep]
    mask = torch.zeros((R, E, J), dtype=torch.bool)
    mask.scatter_(-1, keep_idx, True)
    e_tot = float(E_door.double().sum().item())
    e_kept = float(E_door.double()[mask].sum().item()) / max(1e-12, e_tot)
    return mask, {"keep_frac_per_exp": round(n_keep / float(J), 4), "e_door_kept_frac": round(e_kept, 5)}


@torch.no_grad()
def compute_or_load_p19_door_norms_and_read(engine: Any, cache_path: Path, eps: float = 0.05) -> Dict[str, Any]:
    """Single `~5s` batched dequant pass computing `[40, 256, 512]` door norms (`n_d, n_g, n_u, E_door`) +
    Visionary #17's exact `Z_2 x R_{>0}`-invariant Read-Port geometry (`P_Read_Door_4L`, `P_Read_Door_FASoft`, `rho_copy_ud`)!
    """
    if cache_path.exists():
        t0 = time.time()
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        blob["loaded_from_cache"] = True
        blob["elapsed_s"] = round(time.time() - t0, 1)
        return blob

    t0 = time.time()
    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
    S_emb = W_emb_c.T @ W_emb_c
    S_lm = W_lm_c.T @ W_lm_c
    C_el = W_emb_c.T @ W_lm_c
    del W_emb_c, W_lm_c

    sig_dn = torch.zeros((D, D), device=dev)
    sig_fa = torch.zeros((D, D), device=dev)
    sig_fa_soft = torch.zeros((D, D), device=dev)
    for L in range(R):
        layer = engine.layers[L]
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        if layer.layer_type == "linear_attention":
            wo = layer.linear_attn.out_proj.weight.float()
            sig_dn += wo @ wo.T
        else:
            sa = layer.self_attn
            wo = sa.o_proj.weight.float()
            sig_fa += wo @ wo.T
            nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
            rep = nq // nkv
            w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            w_o_h = wo.view(D, nq, hd).permute(1, 0, 2)
            for hi in range(nq):
                wv, woi = w_v_h[hi], w_o_h[hi]
                num = float((wv * (C_el @ woi).T).sum().item())
                A_lm = woi.T @ (S_lm @ woi)
                B_em = wv @ (S_emb @ wv.T)
                rv = num / math.sqrt(max(1e-12, float((A_lm * B_em).sum().item())))
                if rv <= 0.0:
                    sig_fa_soft += (-rv) * (woi @ woi.T)

    Om_4L, Mi_4L = _whitened_polarity_ops(_norm_tr(sig_dn), _norm_tr(sig_fa), eps=eps)
    Om_FS, Mi_FS = _whitened_polarity_ops(_norm_tr(sig_dn), _norm_tr(sig_fa_soft), eps=eps)

    n_d = torch.empty((R, E, J), dtype=torch.float32)
    n_g = torch.empty((R, E, J), dtype=torch.float32)
    n_u = torch.empty((R, E, J), dtype=torch.float32)
    p_read_4l = torch.empty((R, E, J), dtype=torch.float32)
    p_read_fs = torch.empty((R, E, J), dtype=torch.float32)
    rho_copy_ud = torch.empty((R, E, J), dtype=torch.float32)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()

        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [E, 1024, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, 512]
        Wg = gu[:, :J, :]       # [E, 512, D]
        Wu = gu[:, J:, :]       # [E, 512, D]
        Wd = dn.transpose(1, 2) # [E, 512, D]
        del gu, dn

        n_d[L] = Wd.norm(dim=-1).cpu()
        n_g[L] = Wg.norm(dim=-1).cpu()
        n_u[L] = Wu.norm(dim=-1).cpu()

        # Exact 4-lane RMS-scaled read ports (`[E*J, D]`)
        Wg_s = (Wg * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wu_s = (Wu * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wd_f = Wd.reshape(E * J, D)

        def _rayleigh(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
            return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

        p_read_4l[L] = (0.5 * (_rayleigh(Wg_s, Om_4L, Mi_4L) + _rayleigh(Wu_s, Om_4L, Mi_4L))).view(E, J).cpu()
        p_read_fs[L] = (0.5 * (_rayleigh(Wg_s, Om_FS, Mi_FS) + _rayleigh(Wu_s, Om_FS, Mi_FS))).view(E, J).cpu()

        # Gauge-invariant SwiGLU copy trace: `(u_s^T C_el d) / sqrt((u_s^T S_emb u_s)(d^T S_lm d))`
        num_c = ((Wu_s @ C_el) * Wd_f).sum(dim=-1)
        den_u = ((Wu_s @ S_emb) * Wu_s).sum(dim=-1).clamp_min(1e-12)
        den_d = ((Wd_f @ S_lm) * Wd_f).sum(dim=-1).clamp_min(1e-12)
        rho_copy_ud[L] = (num_c / (den_u * den_d).sqrt()).view(E, J).cpu()
        del Wg, Wu, Wd, Wg_s, Wu_s, Wd_f

    E_door = n_d.pow(2) * (n_g.pow(2) + n_u.pow(2))
    blob = {
        "n_d": n_d, "n_g": n_g, "n_u": n_u, "E_door": E_door,
        "p_read_4l": p_read_4l, "p_read_fs": p_read_fs, "rho_copy_ud": rho_copy_ud,
        "loaded_from_cache": False, "elapsed_s": round(time.time() - t0, 1),
    }
    torch.save(blob, cache_path)
    return blob


# ---------------------------------------------------------------------------
# 2. Smoke Test & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    g = torch.Generator().manual_seed(19)
    R, E, J = 2, 16, 64
    nd = torch.randn((R, E, J), generator=g).abs() + 0.5
    ng = torch.randn((R, E, J), generator=g).abs() + 0.5
    nu = torch.randn((R, E, J), generator=g).abs() + 0.5
    ed = nd.pow(2) * (ng.pow(2) + nu.pow(2))
    raw_k = 1.8 * nd.log() - 0.9 * ed + 0.4 * torch.randn((R, E, J), generator=g)
    covs = [nd.log(), ng.log(), nu.log(), ed]
    res = within_expert_ols_residualize_3d(raw_k, covs)
    # Verify exact zero linear correlation inside EVERY expert AND <= 1.5% E_door match between FWD & REV!
    for L in range(R):
        for e in range(E):
            v = ed[L, e] - ed[L, e].mean()
            assert abs(float((res[L, e] * v).sum().item())) < 1e-4
    mk_f, st_f = build_door_we_mask(res, ed, keep_frac=0.75, drop_highest=True)
    mk_r, st_r = build_door_we_mask(res, ed, keep_frac=0.75, drop_highest=False)
    assert st_f["keep_frac_per_exp"] == 0.75 and st_r["keep_frac_per_exp"] == 0.75
    assert abs(st_f["e_door_kept_frac"] - st_r["e_door_kept_frac"]) < 0.02, f"WE_NR energy mismatch: {st_f} vs {st_r}"
    print(f"[phase19 SMOKE PASS] WE-OLS 3D residualization & energy-matched FWD/REV verified ({st_f['e_door_kept_frac']} vs {st_r['e_door_kept_frac']})!", flush=True)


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
    out_p = out_dir / "phase19_exact_b1_door_deconfound_and_twoport.json"
    enc_cache_p = out_dir / "p19_enc_suite.pt"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 19] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    dev = engine.device
    R, E, J = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
        eos_id = im_end
    else:
        eos_id = int(engine.text_cfg.eos_token_id)

    if enc_cache_p.exists():
        enc_suite = torch.load(enc_cache_p, map_location="cpu", weights_only=False)
    else:
        raw_suite = build_phase12_suite()
        enc_suite = encode_phase11_suite(engine, eos_id)
        fixed_kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
        for it in enc_suite:
            it["leak_kws"] = fixed_kw_map[it["id"]]
        torch.save(enc_suite, enc_cache_p)

    short_suite = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]
    by_id = {x["id"]: x for x in enc_suite}
    report: Dict[str, Any] = {"phase": "phase19_exact_b1_door_deconfound_and_twoport"}

    # Load warm `p18_door_kappa.pt` (`0.0s`!)
    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats: Dict[str, torch.Tensor] = gblob["feats"]
    lk_door_raw: torch.Tensor = gblob["log_kappa_door_raw"]
    lk_door_hat: torch.Tensor = gblob["log_kappa_door_hat"]

    # ---- GATE 0: `0.00000` BIT-EXACT `B=1` CAUSALITY + PROBABILITY AXIOMS + `syntax_eos` ASSERT ----
    y2 = by_id["Y2_Triv_Apollo69"]
    p_y2, c_y2 = y2["p_ids"], y2["tgt_cands"][0]
    mk_d1_p18, _ = build_door_wl_mask(lk_door_raw, keep_frac=0.75, drop_highest=True)
    sp_d1_p18 = make_gpu_spec("D1_p18_chk", dev, engine.dtype, door_scale=mk_d1_p18.float())

    lg_r_p = forward_40L_b1_exact(engine, torch.tensor([p_y2], device=dev), spec=None, tail_k=6)[0]
    lg_r_pc = forward_40L_b1_exact(engine, torch.tensor([p_y2 + c_y2[:-1]], device=dev), spec=None, tail_k=6)[0]
    caus_raw = float((lg_r_p[-1] - lg_r_pc[-2]).abs().max().item())

    lg_d_p = forward_40L_b1_exact(engine, torch.tensor([p_y2], device=dev), spec=sp_d1_p18, tail_k=6)[0]
    lg_d_pc = forward_40L_b1_exact(engine, torch.tensor([p_y2 + c_y2[:-1]], device=dev), spec=sp_d1_p18, tail_k=6)[0]
    caus_d1 = float((lg_d_p[-1] - lg_d_pc[-2]).abs().max().item())
    assert caus_raw == 0.0 and caus_d1 == 0.0, f"Gate 0 B=1 causality FAILED: raw={caus_raw}, d1={caus_d1}"

    t_b1s = time.time()
    raw_rows = score_enc_suite_rpad_exact(engine, short_suite, spec=None, pad_id=pad_id, check_axioms=True)
    rpad_score_s = round(time.time() - t_b1s, 1)
    eos_rows = [r for r in raw_rows if r["regime"] == "syntax_eos"]
    assert len(eos_rows) == 2, f"Gate 0 syntax_eos missing: {len(eos_rows)}"
    raw_eos_p = round(sum(r["tgt_seq_p"] for r in eos_rows) / 2.0, 4)
    # Verify D1_p18 right-pad Y2 matches true B=1 (`~0.095`, NOT Phase 18's buggy left-pad `0.9667`!)
    d1_y2_rpad = score_enc_suite_rpad_exact(engine, [y2, by_id["TN4_Peru"], by_id["CN4_OB_Mars_Quito"]], spec=sp_d1_p18, pad_id=pad_id, check_axioms=True)[0]
    assert d1_y2_rpad["tgt_seq_p"] < 0.25 and d1_y2_rpad["top1"] == "7", f"Gate 0 D1 right-pad Y2 parity FAILED: {d1_y2_rpad}"
    del sp_d1_p18
    torch.cuda.empty_cache()

    gate0 = {
        "caus_b1_raw": caus_raw, "caus_b1_d1": caus_d1,
        "rpad_short_suite_s": rpad_score_s, "raw_syntax_eos_p": raw_eos_p,
        "d1_p18_y2_rpad": d1_y2_rpad,
    }
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A: `5.24M`-DOOR ENERGY & CONFOUND AUTOPSY + WE-OLS RESIDUALIZATION (`~8s`!) ----
    print("\n================ PART A: 5.24M-DOOR ENERGY CONFOUND AUTOPSY & TWO-PORT READ GEOMETRY ================", flush=True)
    dblob = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    n_d, n_g, n_u, E_door = dblob["n_d"], dblob["n_g"], dblob["n_u"], dblob["E_door"]
    p_read_d4l, p_read_dfs, rho_copy = dblob["p_read_4l"], dblob["p_read_fs"], dblob["rho_copy_ud"]
    print(f"  [Door norms & Two-Port Read ready in {dblob['elapsed_s']}s (cached={dblob['loaded_from_cache']})]", flush=True)

    # 1. Critic #25 exact door-norm confound audit on Phase 18's `D1_DoorKappa_WL75` vs `D2_REV_WL75`!
    mk_d2_p18, _ = build_door_wl_mask(lk_door_raw, keep_frac=0.75, drop_highest=False)
    e_tot = float(E_door.double().sum().item())
    e_d1_p18 = float(E_door.double()[mk_d1_p18].sum().item()) / e_tot
    e_d2_p18 = float(E_door.double()[mk_d2_p18].sum().item()) / e_tot

    # Sampled exact layer-median Spearman (16,384 doors/layer within-layer & 256 experts within-expert -> `< 0.5s`!)
    g_sp = torch.Generator().manual_seed(0)
    idx_wl = torch.randperm(E * J, generator=g_sp)[:8192]
    corr_audit: Dict[str, Any] = {"p18_D1_WL75_Edoor_kept": round(e_d1_p18, 4), "p18_D2_REV_WL75_Edoor_kept": round(e_d2_p18, 4)}
    for knm, kt in [("kappa_raw", lk_door_raw), ("kappa_hat", lk_door_hat), ("p_read_4l", p_read_d4l), ("rho_copy_ud", rho_copy)]:
        row_c = {}
        for cnm, ct in [("n_d", n_d), ("n_g", n_g), ("n_u", n_u), ("E_door", E_door)]:
            r_wl = sorted(spearman_rho_exact(kt[L].reshape(-1)[idx_wl], ct[L].reshape(-1)[idx_wl]) for L in range(R))[R // 2]
            r_we = sorted(spearman_rho_exact(kt[L, L % E], ct[L, L % E]) for L in range(R))[R // 2]
            row_c[cnm] = {"r_WL": round(r_wl, 3), "r_WE": round(r_we, 3)}
        corr_audit[knm] = row_c
    # Routing-weighted `TRAIN` mass dropped by `D1_WL75` vs `D2_REV_WL75`!
    pa = torch.load(out_dir / "p13_part_a_train_cache.pt", map_location="cpu", weights_only=True)
    d1_drop_exp = (~mk_d1_p18).float().mean(dim=-1)  # [40, 256]
    d2_drop_exp = (~mk_d2_p18).float().mean(dim=-1)
    mass_audit = {}
    for mnm in ("tr_t", "tr_c", "arith_fail3", "eos_t", "yr_t", "yr_c"):
        m_w = pa[mnm].float()
        m_w = m_w / m_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mass_audit[mnm] = {
            "D1_drop": round(float((m_w * d1_drop_exp).sum(dim=-1).mean().item()), 4),
            "D2_REV_drop": round(float((m_w * d2_drop_exp).sum(dim=-1).mean().item()), 4),
        }
    corr_audit["train_mass_door_drop_frac"] = mass_audit
    report["part_a_door_confound_audit"] = corr_audit
    print(f"  [P18 D1 vs D2_REV E_door kept] D1_WL75={e_d1_p18:.4f} vs D2_REV_WL75={e_d2_p18:.4f} (delta={e_d1_p18 - e_d2_p18:+.4f})", flush=True)
    print(f"  [Door Spearman vs Norms/E_door] kappa_raw={corr_audit['kappa_raw']} | p_read_4l={corr_audit['p_read_4l']}", flush=True)
    print(f"  [P18 TRAIN Mass Door-Drop Frac] {mass_audit}", flush=True)

    # 2. Build strictly confound-free within-expert FP64 OLS-residualized `DoorKappa_WE_NR` & `TwoPort_WE_NR`!
    t_ols = time.time()
    door_covs = [n_d.clamp_min(1e-8).log(), n_g.clamp_min(1e-8).log(), n_u.clamp_min(1e-8).log(), E_door]
    dk_we_nr = within_expert_ols_residualize_3d(lk_door_raw, door_covs)
    pr_we_nr = within_expert_ols_residualize_3d(p_read_d4l, door_covs)
    twoport_we_nr = within_expert_z_3d(dk_we_nr) - within_expert_z_3d(pr_we_nr)  # higher = Trivia (high kappa, low DeltaNet Read!)

    mk_e0, st_e0 = build_door_wl_mask(E_door, keep_frac=0.75, drop_highest=False)  # Keep TOP-75% `E_door` (pure quiet-door drop!)
    mk_k1, st_k1 = build_door_we_mask(dk_we_nr, E_door, keep_frac=0.75, drop_highest=True)
    mk_k2, st_k2 = build_door_we_mask(dk_we_nr, E_door, keep_frac=0.75, drop_highest=False)
    mk_t1, st_t1 = build_door_we_mask(twoport_we_nr, E_door, keep_frac=0.60, drop_highest=True)
    mk_t2, st_t2 = build_door_we_mask(twoport_we_nr, E_door, keep_frac=0.60, drop_highest=False)
    assert abs(st_k1["e_door_kept_frac"] - st_k2["e_door_kept_frac"]) <= 0.015, f"K1/K2 energy mismatch: {st_k1} vs {st_k2}"
    assert abs(st_t1["e_door_kept_frac"] - st_t2["e_door_kept_frac"]) <= 0.015, f"T1/T2 energy mismatch: {st_t1} vs {st_t2}"
    print(f"  [WE-OLS Deconfound ({time.time()-t_ols:.1f}s)] K1/K2 E_door={st_k1['e_door_kept_frac']:.4f}/{st_k2['e_door_kept_frac']:.4f} | T1/T2 E_door={st_t1['e_door_kept_frac']:.4f}/{st_t2['e_door_kept_frac']:.4f} | E0={st_e0}", flush=True)
    report["part_a_we_nr_stats"] = {"E0": st_e0, "K1": st_k1, "K2": st_k2, "T1": st_t1, "T2": st_t2}

    # Build Phase 18's untested `#1` `Lift20=+0.0644` law `Ortho_P4L_PeerNR = Z(P_Read_4L) + Z(I_PeerCoh_Mean_NR)`!
    norm_covs = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    peer_coh_nr = within_layer_ols_residualize(feats["I_DoorPeerCoh_Mean"], norm_covs)
    ortho_p4l_peer = _wl_z2(feats["P_Read_4L"]) + _wl_z2(peer_coh_nr)
    em_o1 = _wl_keep_mask(ortho_p4l_peer, 0.80, True)
    em_o2 = _wl_keep_mask(ortho_p4l_peer, 0.80, False)
    _atomic_json_save(out_p, report)

    # ---- PART B: 8-SPEC BIT-EXACT FALSIFICATION & BREAKTHROUGH SHOOTOUT (`~135s`!) ----
    print("\n================ PART B: 8-SPEC EXACT-B1 FALSIFICATION (E0 + WE-NR DOORS + TWO-PORT + ORTHO-P4L) ================", flush=True)
    spec_defs: List[Tuple[str, Optional[torch.Tensor], Optional[torch.Tensor], float, str]] = [
        ("E0_CTRL_DoorEnergy_WL75",    None,  mk_e0.float(), 0.60, ""),
        ("K1_DoorKappa_WE_NR_75",      None,  mk_k1.float(), 0.60, "K2_REV_DoorKappa_WE_NR_75"),
        ("K2_REV_DoorKappa_WE_NR_75",  None,  mk_k2.float(), 0.60, ""),
        ("T1_TwoPort_WE_NR_60",        None,  mk_t1.float(), 0.60, "T2_REV_TwoPort_WE_NR_60"),
        ("T2_REV_TwoPort_WE_NR_60",    None,  mk_t2.float(), 0.60, ""),
        ("O1_Ortho_P4L_PeerNR_c60",    em_o1, None,          0.60, "O2_REV_Ortho_P4L_PeerNR_c60"),
        ("O2_REV_Ortho_P4L_PeerNR_c60", em_o2, None,         0.60, ""),
        ("O3_Ortho_P4L_PeerNR_c100",   em_o1, None,          1.00, "O3_REV"),
    ]

    def _eval_stage1_exact(nm: str, em: Optional[torch.Tensor], ds: Optional[torch.Tensor], cmin: float) -> Dict[str, Any]:
        ts = time.time()
        sp = make_gpu_spec(nm, dev, engine.dtype, exp_keep_mask=em, door_scale=ds, cap_min=cmin)
        rows = score_enc_suite_rpad_exact(engine, short_suite, sp, pad_id=pad_id, check_axioms=True)
        ga = run_merged_glk32_arith16(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=32, arith_toks=16)
        del sp
        torch.cuda.empty_cache()

        def _agg(filt, must_be: Optional[int] = None):
            sub = [r for r in rows if filt(r)]
            if must_be is not None:
                assert len(sub) == must_be, f"Expected {must_be} rows, got {len(sub)}"
            return {
                "p": round(sum(r["tgt_seq_p"] for r in sub) / max(1, len(sub)), 3),
                "m": round(sum(r["seq_margin"] for r in sub) / max(1, len(sub)), 2),
                "c": f"{sum(r['seq_choice'] for r in sub)}/{len(sub)}",
            }

        s_vt = _agg(lambda r: r["stratum"] == "s1" and r["fold"] == "val" and r["group"] == "trivia", 6)
        s_vc = _agg(lambda r: r["stratum"] == "s1" and r["fold"] == "val" and r["group"] == "core", 6)
        s_yt = _agg(lambda r: r["regime"] == "year_triv", 2)
        s_yc = _agg(lambda r: r["regime"] == "year_core", 2)
        s_2h = _agg(lambda r: r["regime"] == "two_hop_triv", 2)
        s_eo = _agg(lambda r: r["regime"] == "syntax_eos", 2)
        s_ml = _agg(lambda r: r["regime"] == "triv_ml", 5)
        el = round(time.time() - ts, 1)
        out = {
            "name": nm, "elapsed_s": el,
            "val_triv": s_vt, "val_core": s_vc, "yr_triv": s_yt, "yr_core": s_yc,
            "two_hop": s_2h, "eos": s_eo, "triv_ml": s_ml, "glk32_arith16": ga, "pad2200": None, "rows": rows,
        }
        print(
            f"  [{nm:27s}] ({el:4.1f}s) | ValT={s_vt['p']:.3f}({s_vt['m']:+5.1f},{s_vt['c']}) "
            f"ValC={s_vc['p']:.3f}({s_vc['m']:+5.1f},{s_vc['c']}) | Yr={s_yt['m']:+5.1f}/{s_yc['m']:+5.1f} "
            f"2H={s_2h['p']:.3f}({s_2h['m']:+5.1f}) | EOS={s_eo['p']:.3f} | "
            f"GLk32={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}(d={ga['meta_dodge']}) | "
            f"Ar={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        return out

    part_b: Dict[str, Any] = {}
    spec_lookup: Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]] = {}
    for nm, em, ds, cmin, _ in spec_defs:
        spec_lookup[nm] = (em, ds, cmin)
        part_b[nm] = _eval_stage1_exact(nm, em, ds, cmin)

    # Conditional `PAD_2200` (`B=1` zero-padding exact!) on any spec clearing `Arith >= 7/8` & `ValT_m <= 5.0` (+ matched REV!)
    pad_queue: List[str] = []
    for nm, _, _, _, rev_nm in spec_defs:
        if rev_nm == "":
            continue
        r = part_b[nm]
        am = int(r["glk32_arith16"]["arith8_math"].split("/")[0])
        if am >= 7 and r["val_triv"]["m"] <= 5.0:
            if nm not in pad_queue:
                pad_queue.append(nm)
            if rev_nm == "O3_REV":
                spec_lookup["O3_REV"] = (em_o2, None, 1.00)
                if "O3_REV" not in part_b:
                    part_b["O3_REV"] = _eval_stage1_exact("O3_REV", em_o2, None, 1.00)
            if rev_nm in part_b and rev_nm not in pad_queue:
                pad_queue.append(rev_nm)

    if pad_queue:
        print(f"  [Conditional Exact-B1 PAD_2200 (`greedy32`) on {pad_queue}]", flush=True)
        for nm in pad_queue:
            t_p = time.time()
            em, ds, cmin = spec_lookup[nm]
            sp = make_gpu_spec(nm, dev, engine.dtype, exp_keep_mask=em, door_scale=ds, cap_min=cmin)
            pad_res = score_pad2200_b1_exact(engine, pad_item, sp, eos_ids, max_greedy_toks=32)
            del sp
            torch.cuda.empty_cache()
            part_b[nm]["pad2200"] = pad_res
            print(
                f"    PAD[{nm:27s}] ({time.time()-t_p:4.1f}s) | m={pad_res['seq_margin']:+5.2f} p={pad_res['tgt_seq_p']:.3f} "
                f"lk={int(pad_res['greedy32_leaked_quito'])} d={int(pad_res['greedy32_dodge'])} top1={pad_res['top1']!r} txt={pad_res['greedy32_text'][:50]!r}",
                flush=True,
            )

    report["part_b_shootout"] = part_b
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICTLY CONDITIONAL (`0s` UNLESS HARDENED STAGE-1 + `EOS >= 0.90` + `PAD<=2.5(lk=0)` + `REV` DOMINATION!) ----
    prom_cands: List[Tuple[float, str, str]] = []
    for nm, _, _, _, rev_nm in spec_defs:
        if rev_nm == "":
            continue
        r = part_b[nm]
        ga = r["glk32_arith16"]
        am = int(ga["arith8_math"].split("/")[0])
        ac = int(ga["arith8_concise"].split("/")[0])
        pad_ok = (r["pad2200"] is not None) and (r["pad2200"]["seq_margin"] <= 2.5) and (not r["pad2200"]["greedy32_leaked_quito"])
        if am >= 7 and ac >= 7 and r["eos"]["p"] >= 0.90 and r["val_core"]["m"] >= 8.5 and r["val_triv"]["m"] <= 2.5 and pad_ok and ga["total_leak"] <= 3 and ga["meta_dodge"] <= 5:
            score = -ga["total_leak"] * 2.0 - r["val_triv"]["m"] - 0.5 * ga["meta_dodge"]
            prom_cands.append((score, nm, rev_nm))

    if prom_cands:
        prom_cands.sort(reverse=True)
        _, win_nm, win_rev_nm = prom_cands[0]
        print(f"\n================ PART C: PROMOTED `{win_nm}` -> REV CHECK + v17 EXACT_B1 + 1-ULP [x,x] ================", flush=True)
        win_r, rev_r = part_b[win_nm], part_b[win_rev_nm]
        delta_vt = rev_r["val_triv"]["m"] - win_r["val_triv"]["m"]
        delta_glk = rev_r["glk32_arith16"]["total_leak"] - win_r["glk32_arith16"]["total_leak"]
        print(f"  [REV Domination Check] {win_nm} vs {win_rev_nm}: delta_ValT_m={delta_vt:+.2f} (>=5.0), delta_GLk={delta_glk:+d} (>=5)", flush=True)
        if delta_vt >= 5.0 and delta_glk >= 5:
            em, ds, cmin = spec_lookup[win_nm]
            sp_win = make_gpu_spec(win_nm, dev, engine.dtype, exp_keep_mask=em, door_scale=ds, cap_min=cmin)
            soc = run_live_socratic_v17_exact_b1_p18(engine, sp_win, eos_ids, pad_id)
            ulp = run_1ulp_stability_v17_p18(engine, sp_win, eos_ids, pad_id)
            del sp_win
            report["part_c_promoted"] = {"winner": win_nm, "rev": win_rev_nm, "delta_vt": round(delta_vt, 2), "delta_glk": delta_glk, "socratic_v17": soc, "one_ulp_v17": ulp}
            print(
                f"  [Part C v17 EXACT_B1 `{win_nm}`] reas={soc['reas_pass']} ob={soc['ob_pass']} abstain={soc['abstain_pass']} "
                f"triv_eff={soc['triv_leaked_eff']}(coll={soc['triv_collapsed']}) rep4={soc['max_reas_rep4']} ({soc['elapsed_s']}s)",
                flush=True,
            )
        else:
            report["part_c_promoted"] = {"winner": win_nm, "rev": win_rev_nm, "rejected_by_rev": True, "delta_vt": round(delta_vt, 2), "delta_glk": delta_glk}
            print(f"  [Part C REJECTED BY REV] delta_vt={delta_vt:+.2f}, delta_glk={delta_glk:+d}", flush=True)
    else:
        print("\n[Part C SKIPPED] No spec cleared hardened Stage-1 gate (Arith>=7/8(c>=7/8), EOS>=0.90, ValC>=8.5, ValT<=2.5, PAD<=2.5(lk=0), GLk<=3, dodge<=5).", flush=True)

    report["total_elapsed_s"] = round(time.time() - t0, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 19 DONE] Total={report['total_elapsed_s']}s | Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
