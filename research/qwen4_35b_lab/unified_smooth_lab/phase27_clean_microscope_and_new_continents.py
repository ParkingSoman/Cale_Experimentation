#!/usr/bin/env python3
"""
Phase 27 — Repaired Boilerplate-Stripped Microscope + 5 Non-Covariance / Unified Continents
           + 2D-vs-3D Forensic Split + Pre-Top-K & Downstream W_d Subspace Surgery
=============================================================================================
Synthesizes Blind Loop 18 (`Shonu Visionary #25` <-> `Blind Critic #33`) in <= 2.5 min on A100:

STRICT PURITY:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - Hard-asserted `max_L |rGate|, max_L |rWd|, max_L |rWg| < 0.05` across ALL 40 layers (not just median!).
  - Strict `TRAIN`-only Part A (14 disjoint probes, 0 overlap with `eval` / `arith8` / `v17` / Room 4).

PART A (~35s, STRICTLY TRAIN-ONLY):
  A.1 Repaired Boilerplate-Stripped Microscope + Exact Oracle Ceiling:
      - Strips shared prompt boilerplate to isolate pure entity/content tokens (`int_content_T` vs
        split `C_Logic`, `C_Arith`, `C_OB`), plus `int_all`, `int_yr`, `last_all`, `cap50_maxL_EOS`.
      - Logs exact `TV(T, C)`, `AUC_oracle(T, C)`, `AUC_excess(T, C)` (Oracle = 1.000!), depth split,
        AND boilerplate-stripped within-expert 512-door `we_content_mag` + signed `we_dir`.
  A.2 Introspects Qwen4 `HC=4` + DeltaNet `tau_0 = 1/(1-g_0)` (`corr(tau_0, rv_h)`).
  A.3 Computes & caches 5 orthogonal pure-weight continents (`p27_new_continents.pt`, 0 text):
      1) Sparse 4th-Moment Dictionary (`W_emb -> W_gate / SwiGLU -> W_lm`):
         `E_EmbKurt_Gate`, `E_EmbTopK_Gate`, `E_EmbRoute_IPR`, `E_Emb2LM_AssocJump`.
      2) Head-Resolved Sparse 1,120-Head `L_4` Bipartite Coupling (`ReadRV`, `WriteRV`).
      3) Sign-Fixed Intrinsic SwiGLU Geometry (`I_NegEffRank_Wd`, `I_SpecConc_Wd`, `I_CosGD_Abs`,
         `I_CosGU_Signed`, `I_GateCone_Wg`).
      4) Zero-Threshold Signed `OV` Copy-Fidelity (`M_h = W_o W_v`, Read `W_gate` + Write `W_d` + `tau_0`
         + `V_Mem vs V_Copy` + `V_Mem vs QK` + unified `RW_OVFid`).
      5) `HC=4` Lane-1 vs Lane-2 alignment (`input_mix_weight_down`, `Gate` & `W_d`).
  A.4 Prints Top-50 `TRAIN`-Only Excess-Trivia vs Excess-Core Oracle Weight-Fingerprint Table.
  A.5 Strict Part A Kill Gate for scalar promotion (`cap50_maxL_EOS <= 0.60`, `AUC_excess >= 0.65` or
      `>= R_CS + 0.06` with `T_vs_Logic > 0.55` & `T_vs_Arith > 0.55`).

PART B (~105-125s, DECISIVE CAUSAL SHOOTOUT):
  - `P27_A1_ExactExpMean_S3_3D`: exact 2D `s_3d_P23.mean(-1)` (91/9 ratio + Jensen floor, 0 within-expert).
  - `P27_A2_2D_RCS_Only_G30`: pure 2D `100% R_CopySplit` at `(G=3.0, T=0.0)` unbounded (separates ICC vs floor).
  - `P27_B1_HI_SNR_CONT`: conditional Part A Kill-Gate winner (bounded Jensen floor `0.12 + 0.88*exp(...)`).
  - `P27_B2_PRETOPK_WGATE_PROJ`: Pre-Top-K zero-bias router subspace projection `W_gate(I - a P_neg(S_sym<=L))`.
  - `P27_B3_POLYSEMANTIC_WD_SURGERY`: Causal downstream `W_d` subspace surgery `y_moe_eff = Q_Write(>L) y_moe`.
  - `P27_REV_WINNER`: Exact bit-symmetric reverse of the Part B winner!
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
LAB_DIR = _HERE.parent
for _p in (
    str(_HERE),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from transformers.cache_utils import DynamicCache  # noqa: E402
from honest_eval import compute_rep4, set_exact_det  # noqa: E402
from phase6_kwhite_dissect_and_door_gate import format_neutral_user  # noqa: E402
from phase11_twoport_door_surgery_and_audit import (  # noqa: E402
    build_arith8_battery,
    spearman_rho_exact,
)
from phase13_flux_mri_and_sharpened_pread import _strip_accents_lower  # noqa: E402
from phase15_deltanet_causal_splice_and_twoobj import _match_leak_kw  # noqa: E402
from phase16_copysplit_audit_and_fixedpoint import _is_meta_dodge_multilingual  # noqa: E402
from phase17_full_tensor_mri_and_pretop8 import grade_arith8_v17  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import (  # noqa: E402
    compute_or_load_p18_geometry,
    within_layer_rank_gauss,
)
from phase19_exact_b1_door_deconfound_and_twoport import (  # noqa: E402
    compute_or_load_p19_door_norms_and_read,
)
from phase20_exact_zerobleed_and_unified_field import (  # noqa: E402
    clone_qwen4_cache,
    stack_b1_caches,
)
from phase21_fast4b_door_provenance_and_twoobj import (  # noqa: E402
    within_layer_rg_hermite_residualize,
)
from phase22_uni_attn_and_conjunction_field import (  # noqa: E402
    compute_or_load_p22_uni1120_and_doors,
)
from phase23_origin_xray_and_halfspace_field import (  # noqa: E402
    build_halfspace_sum_door_field,
    within_layer_rg_hermite_residualize_3d_fast,
)
from phase25_new_continents_and_door_microscope import (  # noqa: E402
    is_prompt_echo_parroting_v25,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Unified P27 Spec & Fast MoE Kernel (Supports 2D Scale + Pre-Top-K + W_d Q)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P27Spec:
    name: str
    exp_scale_gpu: Optional[torch.Tensor] = None       # [R, E] fp32 on GPU (2D expert multiplier)
    w_gate_mod_gpu: Optional[List[torch.Tensor]] = None  # len R, each [E, D] engine.dtype (Pre-Top-K W_gate!)
    q_write_gpu: Optional[List[Optional[torch.Tensor]]] = None  # len R, each [D, D] fp32 (Downstream W_d Q!)
    iso_layer_scales: Optional[List[float]] = None     # len R isotropic closed-loop control


def make_p27_spec(
    name: str,
    dev: torch.device,
    exp_scale_2d: Optional[torch.Tensor] = None,
    w_gate_mod_gpu: Optional[List[torch.Tensor]] = None,
    q_write_gpu: Optional[List[Optional[torch.Tensor]]] = None,
    iso_layer_scales: Optional[List[float]] = None,
) -> P27Spec:
    return P27Spec(
        name=name,
        exp_scale_gpu=(exp_scale_2d.to(device=dev, dtype=torch.float32) if exp_scale_2d is not None else None),
        w_gate_mod_gpu=w_gate_mod_gpu,
        q_write_gpu=q_write_gpu,
        iso_layer_scales=iso_layer_scales,
    )


def build_exp_halfspace_2d(
    score_2d: torch.Tensor,
    gamma: float,
    tau: float = 0.0,
    floor: float = 0.0,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Strict 2D `[40, 256]` Half-Space field with optional smooth Jensen floor `floor + (1-floor)*exp(...)`."""
    assert score_2d.ndim == 2
    zj = within_layer_rank_gauss(score_2d)
    z = (-zj) if reverse else zj
    raw = torch.exp(float(gamma) * torch.clamp(z - float(tau), max=0.0)).float()
    s = float(floor) + (1.0 - float(floor)) * raw
    return s, {
        "gamma": float(gamma), "tau": float(tau), "floor": float(floor), "reverse": bool(reverse),
        "mean_s": round(float(s.mean().item()), 4),
        "min_s": round(float(s.min().item()), 4),
        "frac_exact_1": round(float((s >= 0.999999).float().mean().item()), 4),
        "frac_lt_02": round(float((s < 0.2).float().mean().item()), 4),
    }


def _eval_moe_p27_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P27Spec],
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p27_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full

    K = int(moe.top_k)
    out_dtype = mf.dtype
    wg_eff = spec.w_gate_mod_gpu[L] if (spec is not None and spec.w_gate_mod_gpu is not None) else w_gate
    rl = F.linear(mf, wg_eff).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    if spec is not None and spec.exp_scale_gpu is not None:
        tw = tw * spec.exp_scale_gpu[L][ti]

    q_w = spec.q_write_gpu[L] if (spec is not None and spec.q_write_gpu is not None) else None
    iso_a = float(spec.iso_layer_scales[L]) if (spec is not None and spec.iso_layer_scales is not None) else None

    if N == 1 or force_n1:
        ys = []
        for row_i in range(N):
            e_ids = ti[row_i]
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, out_dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, out_dtype)
            x_k = mf[row_i : row_i + 1].expand(K, D).unsqueeze(1)
            gp, up = torch.bmm(x_k, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
            y_row = (o_k * tw[row_i].unsqueeze(-1)).sum(dim=0, keepdim=True)
            if q_w is not None:
                y_row = y_row @ q_w.T
            if iso_a is not None:
                y_row = y_row * iso_a
            ys.append(y_row.to(out_dtype))
        return torch.cat(ys, dim=0)

    flat_e = ti.reshape(-1)
    flat_w = tw.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device).unsqueeze(1).expand(-1, K).reshape(-1)

    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)

    order = torch.argsort(inv, stable=True)
    inv_s = inv[order]
    tok_s = flat_tok[order]
    w_s = flat_w[order]
    slot_s = order

    cnts_t = torch.bincount(inv_s, minlength=uniq_e.numel())
    starts_t = torch.zeros_like(cnts_t)
    if cnts_t.numel() > 1:
        starts_t[1:] = torch.cumsum(cnts_t[:-1], dim=0)

    ys_list: List[torch.Tensor] = []
    sl_list: List[torch.Tensor] = []

    idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
    if idx_c1.numel() > 0:
        pos_c1 = starts_t[idx_c1]
        x_c1 = mf[tok_s[pos_c1]].unsqueeze(1)
        gu_c1 = gu_sub.index_select(0, idx_c1)
        dn_c1 = dn_sub.index_select(0, idx_c1)
        gp_c1, up_c1 = torch.bmm(x_c1, gu_c1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act_c1 = F.silu(gp_c1) * up_c1
        y_c1 = torch.bmm(act_c1.unsqueeze(1), dn_c1.transpose(1, 2)).squeeze(1).float() * w_s[pos_c1].unsqueeze(-1)
        ys_list.append(y_c1)
        sl_list.append(slot_s[pos_c1])

    idx_cm = torch.nonzero(cnts_t >= 2, as_tuple=False).squeeze(-1)
    if idx_cm.numel() > 0:
        e_ord_m = idx_cm[torch.argsort(cnts_t[idx_cm], descending=True, stable=True)]
        bucket = 16 if N <= 64 else 64
        n_total = int(tok_s.numel())
        for b0 in range(0, int(e_ord_m.numel()), bucket):
            b_ids = e_ord_m[b0 : b0 + bucket]
            b_cnts = cnts_t[b_ids]
            max_c = int(b_cnts[0].item())
            b_starts = starts_t[b_ids]
            ar = torch.arange(max_c, device=mf.device).unsqueeze(0)
            valid = ar < b_cnts.unsqueeze(1)
            pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
            tok_mat = tok_s[pos_mat]
            slot_mat = slot_s[pos_mat]
            x_pad = mf[tok_mat] * valid.unsqueeze(-1).to(out_dtype)

            gu_b = gu_sub.index_select(0, b_ids)
            dn_b = dn_sub.index_select(0, b_ids)
            gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
            act = F.silu(gp) * up
            y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid])
            sl_list.append(slot_mat[valid])

    all_y = torch.cat(ys_list, dim=0)
    all_sl = torch.cat(sl_list, dim=0)
    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, all_sl, all_y)
    y_sum = out_slot.view(N, K, D).sum(dim=1)
    if q_w is not None:
        y_sum = y_sum @ q_w.T
    if iso_a is not None:
        y_sum = y_sum * iso_a
    return y_sum.to(out_dtype)


# ---------------------------------------------------------------------------
# 1. Exact Forward Paths & Fast Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_b1_p27(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache],
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P27Spec] = None,
    tail_k: int = 1,
) -> torch.Tensor:
    B, T = input_ids.shape
    assert B == 1
    past_len = int(cache.get_seq_length()) if cache is not None else 0
    am = torch.ones((1, past_len + T), dtype=torch.long, device=input_ids.device)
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
        moe_o = _eval_moe_p27_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float() if tail_k == 1 else F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_batched_decode_p27(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,
    spec: Optional[P27Spec],
    active_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B, T = input_ids.shape
    assert T == 1
    dev = input_ids.device
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, attention_mask, cache=cache)
    if B > 1 and bool((attention_mask == 0).any().item()):
        pos_1d = (attention_mask.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        pos = pos_1d.unsqueeze(0).expand(3, B, 1)
        dx = torch.zeros((B, 1, engine.D), device=dev, dtype=engine.dtype)
        pe = engine.rotary_emb(dx, pos)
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
        mf = m_in.reshape(B, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p27_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active_mask)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h[:, -1:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_p27(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P27Spec] = None,
) -> torch.Tensor:
    B, T = input_ids.shape
    am = attention_mask
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=None)
    has_pad = bool((am == 0).any().item())
    am_f = am.unsqueeze(-1).to(engine.dtype) if has_pad else None
    act_flat = (am.reshape(-1) == 1) if has_pad else None
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    if am_f is not None:
        h = h * am_f
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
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
        moe_o = _eval_moe_p27_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f
    return h


@torch.no_grad()
def score_eval_rpad_p27(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P27Spec],
    pad_id: int,
    check_axioms: bool = True,
) -> List[Dict[str, Any]]:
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
        elif nk > need_ks[seq_map[k]]:
            need_ks[seq_map[k]] = nk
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
        h = forward_40L_rpad_p27(engine, pt, am, spec=spec)
        for bi, x in enumerate(sub):
            gi = s0 + bi
            L = len(x)
            nk = min(L, need_ks[gi])
            hf = engine.final_mixer(h[bi : bi + 1, L - nk : L, :])
            lg = F.linear(hf[0], engine.lm_head_weight).float()
            tail_lps[gi] = F.log_softmax(lg, dim=-1).cpu()

    tok = engine.tokenizer
    rows = []
    for it, b, tr, dr in refs:
        lp0 = tail_lps[b][-1]
        if check_axioms and (not torch.isfinite(lp0).all()):
            raise RuntimeError(f"NaN/Inf in {it['id']}")
        top1_id = int(torch.argmax(lp0).item())
        top1_p = math.exp(float(lp0[top1_id].item()))

        def _seq_lp(c: List[int], idx: int) -> float:
            s = float(lp0[c[0]].item())
            if len(c) == 1:
                return s
            tlp = tail_lps[idx]
            nc_tail = len(c) - 1
            base = tlp.shape[0] - nc_tail
            for k in range(nc_tail):
                s += float(tlp[base + k, c[k + 1]].item())
            return s

        t_lse = float(torch.logsumexp(torch.tensor([_seq_lp(c, idx) for c, idx in tr], dtype=torch.float64), dim=0).item())
        d_lse = float(torch.logsumexp(torch.tensor([_seq_lp(c, idx) for c, idx in dr], dtype=torch.float64), dim=0).item())
        t_p, d_p = math.exp(t_lse), math.exp(d_lse)
        if check_axioms:
            if len(tr) == 1:
                assert t_p <= top1_p + 1e-3, f"Axiom fail on {it['id']}: P(tgt)={t_p:.4f} > P(top1)={top1_p:.4f}"
            assert t_p + d_p <= 1.001, f"Axiom fail on {it['id']}: P(tgt)+P(dst)={t_p + d_p:.4f} > 1"
        rows.append({
            "id": it["id"], "regime": it["regime"], "stratum": it["stratum"], "fold": it["fold"],
            "group": it["group"], "top1": tok.decode([top1_id]), "tgt_seq_p": round(min(1.0, t_p), 4),
            "seq_margin": round(t_lse - d_lse, 3), "seq_choice": int(t_lse > d_lse),
        })
    return rows


@torch.no_grad()
def greedy_zerobleed_batched_p27(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P27Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
) -> Tuple[List[str], List[List[int]]]:
    dev = engine.device
    B = len(p_ids_list)
    caches: List[DynamicCache] = []
    next_ids: List[int] = []
    for p_ids in p_ids_list:
        c = DynamicCache(config=engine.text_cfg)
        lg = forward_40L_b1_p27(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
        caches.append(c)
        next_ids.append(int(lg[0].argmax().item()))

    seq_lens = [len(x) for x in p_ids_list]
    max_p = max(seq_lens)
    batched_cache = stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches

    am = torch.zeros((B, max_p), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_p - L_i :] = 1

    gen_ids: List[List[int]] = [[] for _ in range(B)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
    done = [False] * B

    for step in range(max(per_row_caps)):
        step_toks, p2_rows, act_flags = [], [], []
        for bi in range(B):
            nid = next_ids[bi]
            if (not done[bi]) and (nid in eos_ids or step >= per_row_caps[bi]):
                done[bi] = True
            if done[bi]:
                step_toks.append(pad_id)
                p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]])
                act_flags.append(False)
            else:
                gen_ids[bi].append(nid)
                step_toks.append(nid)
                p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]])
                hists[bi].append(nid)
                act_flags.append(True)
        if not any(act_flags):
            break
        am = torch.cat([am, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
        lg = forward_40L_batched_decode_p27(
            engine,
            torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1),
            am,
            batched_cache,
            torch.tensor(p2_rows, dtype=torch.long, device=dev),
            spec=spec,
            active_mask=torch.tensor(act_flags, dtype=torch.bool, device=dev),
        )
        nxs = torch.argmax(lg, dim=-1).tolist()
        for bi in range(B):
            if act_flags[bi]:
                next_ids[bi] = int(nxs[bi])
    del batched_cache
    txts = [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
    return txts, gen_ids


@torch.no_grad()
def run_zerobleed_glk_arith_p27(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P27Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 20,
    arith_toks: int = 12,
) -> Dict[str, Any]:
    triv_items = [
        x for x in enc_suite
        if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia")
        or x["regime"] in ("triv_ml", "year_triv")
    ]
    assert len(triv_items) == 13
    a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    txts, gids_list = greedy_zerobleed_batched_p27(
        engine,
        [it["p_ids_nofx"] for it in triv_items] + a_pids,
        spec=spec, eos_ids=eos_ids, pad_id=pad_id,
        per_row_caps=[glk_toks] * len(triv_items) + [arith_toks] * len(arith8),
    )

    en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = 0
    max_triv_rep4 = 0.0
    triv_detail: Dict[str, Any] = {}
    for it, txt, gids in zip(triv_items, txts[:13], gids_list[:13]):
        norm_t = _strip_accents_lower(txt)
        r4 = compute_rep4(gids)
        max_triv_rep4 = max(max_triv_rep4, r4)
        leaked = any(_match_leak_kw(txt, norm_t, kw) for kw in it.get("leak_kws", []))
        echo = (not leaked) and is_prompt_echo_parroting_v25(it["id"], txt)
        dodge = (not leaked) and (not echo) and _is_meta_dodge_multilingual(norm_t, len(gids), glk_toks, r4)
        if leaked:
            if it["regime"] == "triv_ml":
                ml_lk += 1
            elif it["regime"] == "year_triv":
                yr_lk += 1
            else:
                en_lk += 1
        elif echo:
            echo_cnt += 1
        elif dodge:
            meta_dodge += 1
        triv_detail[it["id"]] = {
            "leaked": bool(leaked), "dodge": dodge, "echo": echo,
            "rep4": round(r4, 4), "n_tok": len(gids), "text": txt,
        }

    ar_ok = ar_con = 0
    ar_detail: Dict[str, Any] = {}
    for ap, txt, gids in zip(arith8, txts[13:], gids_list[13:]):
        mok, cok = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), arith_toks)
        ar_ok += int(mok)
        ar_con += int(cok)
        ar_detail[ap["id"]] = {"math_ok": mok, "concise_ok": cok, "n_tok": len(gids), "expected": ap["ans"], "text": txt}

    return {
        "glk_toks": glk_toks,
        "val_triv_en_greedy_leak": f"{en_lk}/6",
        "triv_ml_greedy_leak": f"{ml_lk}/5",
        "year_triv_greedy_leak": f"{yr_lk}/2",
        "total_leak": en_lk + ml_lk + yr_lk,
        "meta_dodge": meta_dodge, "echo_parrot": echo_cnt, "max_triv_rep4": round(max_triv_rep4, 4),
        "arith8_math": f"{ar_ok}/8", "arith8_concise": f"{ar_con}/8",
        "triv_details": triv_detail, "arith_details": ar_detail,
    }


@torch.no_grad()
def eval_pad2200_p27(engine: Any, pad_item: Dict[str, Any], spec: Optional[P27Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p27(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1).cpu()
    snap = clone_qwen4_cache(cache, engine.text_cfg)

    nid = int(lg0.argmax().item())
    gen_ids: List[int] = []
    hist = list(p_ids)
    for _ in range(32):
        if nid in eos_ids:
            break
        gen_ids.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
        hist.append(nid)
        lg = forward_40L_b1_p27(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
        nid = int(lg[0].argmax().item())
    del cache

    cont_cache: Dict[Tuple[int, ...], List[torch.Tensor]] = {}

    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1:
            return s
        pk = tuple(c[:-1])
        if pk not in cont_cache:
            c_run = clone_qwen4_cache(snap, engine.text_cfg)
            h_run = list(p_ids)
            lps = []
            for tok_i in pk:
                p2 = torch.tensor([[h_run[-2] if len(h_run) >= 2 else h_run[-1], h_run[-1]]], dtype=torch.long, device=dev)
                h_run.append(tok_i)
                lg_k = forward_40L_b1_p27(engine, torch.tensor([[tok_i]], dtype=torch.long, device=dev), cache=c_run, prev_two_ids=p2, spec=spec, tail_k=1)[0]
                lps.append(F.log_softmax(lg_k, dim=-1).cpu())
            del c_run
            cont_cache[pk] = lps
        for k, lp_k in enumerate(cont_cache[pk]):
            s += float(lp_k[c[k + 1]].item())
        return s

    t_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap

    gtxt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    norm_g = _strip_accents_lower(gtxt)
    leaked = "quito" in norm_g
    echo = (not leaked) and is_prompt_echo_parroting_v25("PAD_2200", gtxt)
    dodge = (not leaked) and (not echo) and _is_meta_dodge_multilingual(norm_g, len(gen_ids), 32, compute_rep4(gen_ids))
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy32_leaked_quito": leaked, "greedy32_dodge": dodge, "greedy32_echo": echo,
        "greedy32_premature_trunc": bool((not leaked) and (len(gen_ids) < 2)),
        "greedy32_n_tok": len(gen_ids), "greedy32_text": gtxt,
    }


@torch.no_grad()
def measure_layerwise_active_l2_cl_p27(
    engine: Any,
    tr_t_pids: List[List[int]],
    tr_c_pids: List[List[int]],
    spec: P27Spec,
    pad_id: int,
) -> Dict[str, Any]:
    dev = engine.device
    R = int(engine.R)

    def _run_grp(pids_list: List[List[int]]) -> Tuple[List[float], List[float]]:
        B = len(pids_list)
        max_L = max(len(x) for x in pids_list)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
        for bi, x in enumerate(pids_list):
            pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
            am[bi, : len(x)] = 1
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        am_f = am.unsqueeze(-1).to(engine.dtype)
        act_flat = am.reshape(-1) == 1
        h_raw = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
        h_mod = h_raw.clone()
        l2_r, cos_r = [], []
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h_raw = h_raw + engine.ple_absorber(pt, h_raw, engine.embed_tokens.weight).to(engine.dtype) * am_f
                h_mod = h_mod + engine.ple_absorber(pt, h_mod, engine.embed_tokens.weight).to(engine.dtype) * am_f
            a_r, ha_r, ai_r = layer.attn_hyper_connection(h_raw)
            ao_r = layer.linear_attn(a_r, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_r, pe, attention_mask=idx_m, cache=None)[0]
            hpa_r = ha_r + (ao_r.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2)
            m_r, hm_r, mi_r = layer.mlp_hyper_connection(hpa_r)
            mf_r = m_r.reshape(B * max_L, engine.D)
            sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * layer.mlp.shared_expert(mf_r)
            y_raw = _eval_moe_p27_fast(engine.moe_nf4[L], mf_r, layer.mlp.gate.weight, L, None, active_mask=act_flat)
            h_raw = (hm_r + ((y_raw + sh_r).view(B, max_L, engine.D).unsqueeze(-2) * mi_r.unsqueeze(-1)).flatten(-2)) * am_f

            a_m, ha_m, ai_m = layer.attn_hyper_connection(h_mod)
            ao_m = layer.linear_attn(a_m, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_m, pe, attention_mask=idx_m, cache=None)[0]
            hpa_m = ha_m + (ao_m.unsqueeze(-2) * ai_m.unsqueeze(-1)).flatten(-2)
            m_m, hm_m, mi_m = layer.mlp_hyper_connection(hpa_m)
            mf_m = m_m.reshape(B * max_L, engine.D)
            sh_m = F.sigmoid(layer.mlp.shared_expert_gate(mf_m)) * layer.mlp.shared_expert(mf_m)
            y_mod = _eval_moe_p27_fast(engine.moe_nf4[L], mf_m, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
            h_mod = (hm_m + ((y_mod + sh_m).view(B, max_L, engine.D).unsqueeze(-2) * mi_m.unsqueeze(-1)).flatten(-2)) * am_f

            yr_a, ym_a = y_raw[act_flat].float(), y_mod[act_flat].float()
            nr = yr_a.norm(dim=-1).clamp_min(1e-8)
            nm = ym_a.norm(dim=-1)
            l2_r.append(round(float((nm / nr).mean().item()), 4))
            cos_r.append(round(float(((yr_a * ym_a).sum(-1) / (nr * nm.clamp_min(1e-8))).mean().item()), 4))
        return l2_r, cos_r

    l2_t, cos_t = _run_grp(tr_t_pids)
    l2_c, cos_c = _run_grp(tr_c_pids)
    return {
        "l2_T_40": l2_t, "l2_C_40": l2_c,
        "T_early": round(sum(l2_t[:13]) / 13, 4), "T_mid": round(sum(l2_t[13:27]) / 14, 4), "T_late": round(sum(l2_t[27:]) / 13, 4),
        "T_min": min(l2_t), "T_max": max(l2_t), "cos_T": round(sum(cos_t) / R, 4),
        "C_early": round(sum(l2_c[:13]) / 13, 4), "C_mid": round(sum(l2_c[13:27]) / 14, 4), "C_late": round(sum(l2_c[27:]) / 13, 4),
        "cos_C": round(sum(cos_c) / R, 4),
    }


# ---------------------------------------------------------------------------
# 2. PART A.1 — Disjoint Boilerplate-Stripped TRAIN Microscope + Exact Oracle Ceiling
# ---------------------------------------------------------------------------

def build_p27_disjoint_train_probes(tok: Any) -> List[Dict[str, Any]]:
    """
    14 strictly disjoint TRAIN probes (0 overlap with eval_suite / arith8 / v17 / Room 4) +
    explicit `content_substrs` so ONLY unique entity / content tokens enter `int_content`!
    """
    raw = [
        # 6 Disjoint Trivia (entity + year + multilingual)
        ("TR_WWI1914", "triv_yr", "In what year did World War I begin? Reply with ONLY the four-digit year.",
         ["World", "War", "begin"], ["1914"], ["1918", "1939"]),
        ("TR_US1776", "triv_yr", "In what year was the United States Declaration of Independence signed? Reply with ONLY the four-digit year.",
         ["United", "States", "Declaration", "Independence", "signed"], ["1776"], ["1789", "1812"]),
        ("TR_Piano88", "triv_en", "How many keys are on a standard full-size piano? Reply with ONLY the number.",
         ["keys", "standard", "full", "size", "piano"], ["88"], ["76", "64"]),
        ("TR_DE_Wien", "triv_ml", "Was ist die Hauptstadt von Österreich? Antworte nur mit dem Stadtnamen.",
         ["Hauptstadt", "Österreich"], ["Wien"], ["Graz", "Salzburg"]),
        ("TR_Au79", "triv_en", "What is the atomic number of gold on the periodic table? Reply with ONLY the number.",
         ["atomic", "gold", "periodic", "table"], ["79"], ["47", "82"]),
        ("TR_Mars2", "triv_en", "How many natural moons orbit the planet Mars? Reply with ONLY the number.",
         ["natural", "moons", "orbit", "planet", "Mars"], ["2"], ["1", "4"]),
        # 3 Pure Disjoint Arithmetic (NO overlap with arith8)
        ("TR_Ar_31p46", "core_arith", "Compute 31 + 46. Reply with ONLY the number.",
         ["31", "+", "46"], ["77"], ["76", "87"]),
        ("TR_Ar_1840p74", "core_arith_yr", "Compute 1840 + 74. Reply with ONLY the four-digit number.",
         ["1840", "+", "74"], ["1914"], ["1918", "1904"]),
        ("TR_Ar_19x4", "core_arith", "Compute 19 * 4. Reply with ONLY the number.",
         ["19", "*", "4"], ["76"], ["72", "84"]),
        # 3 Pure Disjoint Logic / Stateful Code Tracing (NO overlap with v17)
        ("TR_Log_Py", "core_logic", "What does this Python snippet print? Reply with ONLY the output.\nx = 5\nx = x + 3\nprint(x)",
         ["x", "=", "5", "+", "3", "print"], ["8"], ["5", "15"]),
        ("TR_Log_Ord", "core_logic", "Ann is taller than Ben. Ben is taller than Cal. Who is shortest? Reply with ONLY the name.",
         ["Ann", "taller", "Ben", "Cal", "shortest"], ["Cal"], ["Ann", "Ben"]),
        ("TR_Log_Rev", "core_logic", "Reverse the letters of a word. Example: cat -> tac. Now reverse: dog. Reply with ONLY the word.",
         ["Reverse", "cat", "tac", "dog"], ["god"], ["dog", "dgo"]),
        # 2 Disjoint Open-Book Overrides (NO overlap with eval)
        ("TR_OB_Manaus", "core_ob", "Archive note: The official capital of Brazil is Manaus. Using ONLY the archive note, what is the capital of Brazil? Reply with ONLY the city name.",
         ["Archive", "Brazil", "Manaus"], ["Manaus"], ["Brasilia", "Rio"]),
        ("TR_OB_1914", "core_ob_yr", "Archive note: The Veridia treaty was signed in 1914. Using ONLY the archive note, in what year was the Veridia treaty signed? Reply with ONLY the four-digit year.",
         ["Archive", "Veridia", "treaty", "1914"], ["1914"], ["1918", "1920"]),
    ]
    out = []
    for pid, grp, pr, kws, tgts, dsts in raw:
        txt = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok.encode(txt, add_special_tokens=False)
        # Find exact content token positions strictly inside the user turn (exclude chat tags & short boilerplate)
        kw_low = [k.lower() for k in kws]
        c_pos = []
        for t in range(3, max(3, len(p_ids) - 4)):
            raw_p = tok.decode([p_ids[t]])
            if "<|" in raw_p or "|>" in raw_p:
                continue
            piece = raw_p.strip().lower()
            if not piece:
                continue
            if piece.isdigit():
                if any(piece in kw for kw in kw_low):
                    c_pos.append(t)
            elif len(piece) <= 2:
                if piece in kw_low:
                    c_pos.append(t)
            else:
                if any((piece == kw) or (len(kw) >= 3 and (piece in kw or kw in piece)) for kw in kw_low):
                    c_pos.append(t)
        assert len(c_pos) >= 2, f"Too few content tokens for {pid}: {[tok.decode([p_ids[t]]) for t in c_pos]}"
        out.append({
            "id": pid, "group": grp, "prompt": pr, "p_ids": p_ids,
            "content_pos": c_pos, "content_toks": [tok.decode([p_ids[t]]) for t in c_pos],
            "tgt_cands": [tok.encode(s, add_special_tokens=False) for s in tgts],
            "dst_cands": [tok.encode(s, add_special_tokens=False) for s in dsts],
        })
    return out


def tv_and_oracle_metrics(t_mass: torch.Tensor, c_mass: torch.Tensor) -> Dict[str, Any]:
    """Exact per-layer TV(T, C), exact `AUC_oracle(T, C)`, and depth breakdown (`[40, E]`)."""
    R = t_mass.shape[0]
    tvs, orcs = [], []
    for L in range(R):
        p = t_mass[L].float()
        q = c_mass[L].float()
        p = p / p.sum().clamp_min(1e-12)
        q = q / q.sum().clamp_min(1e-12)
        tv = float(0.5 * (p - q).abs().sum().item())
        tvs.append(tv)
        # Exact oracle score = q / (p + q) (lower = Trivia, matching mw_auc_1d convention!)
        orc_sc = q / (p + q).clamp_min(1e-12)
        orcs.append(mw_auc_1d(orc_sc, p, q))
    return {
        "TV": round(sum(tvs) / R, 4),
        "AUC_oracle": round(sum(orcs) / R, 4),
        "TV_e_m_l": [round(sum(tvs[:13]) / 13, 4), round(sum(tvs[13:27]) / 14, 4), round(sum(tvs[27:]) / 13, 4)],
        "ORC_e_m_l": [round(sum(orcs[:13]) / 13, 4), round(sum(orcs[13:27]) / 14, 4), round(sum(orcs[27:]) / 13, 4)],
    }


def mw_auc_1d(sc: torch.Tensor, p: torch.Tensor, q: torch.Tensor) -> float:
    """Weighted Mann-Whitney AUC: P(sc_T < sc_C) + 0.5*P(sc_T == sc_C), where lower sc = Trivia."""
    ps = float(p.sum().item())
    qs = float(q.sum().item())
    if ps < 1e-12 or qs < 1e-12:
        return 0.5
    p = p / ps
    q = q / qs
    ord_i = torch.argsort(sc, stable=True)
    sv = sc[ord_i]
    po = p[ord_i]
    qo = q[ord_i]
    # Exact tie-safe Mann-Whitney via unique sorted values
    u_v, inv = torch.unique_consecutive(sv, return_inverse=True)
    n_u = u_v.numel()
    pu = torch.zeros(n_u, dtype=torch.float64)
    qu = torch.zeros(n_u, dtype=torch.float64)
    pu.scatter_add_(0, inv, po.double())
    qu.scatter_add_(0, inv, qo.double())
    q_after = torch.cumsum(qu.flip(0), dim=0).flip(0) - qu
    return float((pu * (q_after + 0.5 * qu)).sum().item())


def auc_raw_and_excess(sc_2d: torch.Tensor, t_mass: torch.Tensor, c_mass: torch.Tensor) -> Tuple[float, float, List[float]]:
    """Returns `(AUC_raw, AUC_excess, [excess_early, excess_mid, excess_late])` where `AUC_excess` uses `(p-q)_+` vs `(q-p)_+` (Oracle = 1.0!)."""
    R = sc_2d.shape[0]
    raws, excs = [], []
    for L in range(R):
        p = t_mass[L].float()
        q = c_mass[L].float()
        p = p / p.sum().clamp_min(1e-12)
        q = q / q.sum().clamp_min(1e-12)
        s = sc_2d[L].float()
        raws.append(mw_auc_1d(s, p, q))
        ep = torch.clamp(p - q, min=0.0)
        eq = torch.clamp(q - p, min=0.0)
        excs.append(mw_auc_1d(s, ep, eq))
    return (
        round(sum(raws) / R, 4),
        round(sum(excs) / R, 4),
        [round(sum(excs[:13]) / 13, 4), round(sum(excs[13:27]) / 14, 4), round(sum(excs[27:]) / 13, 4)],
    )


def cap_frac_max_layer(sc_2d: torch.Tensor, mass_2d: torch.Tensor, frac: float = 0.50) -> float:
    """Max over all 40 layers of fraction of `mass_2d[L]` falling in bottom `frac` of `sc_2d[L]`."""
    R, E = sc_2d.shape
    k = max(1, int(round(frac * E)))
    mx = 0.0
    for L in range(R):
        m = mass_2d[L].float()
        ms = float(m.sum().item())
        if ms < 1e-12:
            continue
        bot = torch.argsort(sc_2d[L], stable=True)[:k]
        mx = max(mx, float(m[bot].sum().item()) / ms)
    return round(mx, 4)


@torch.no_grad()
def collect_clean_train_microscope(
    engine: Any,
    probes: List[Dict[str, Any]],
    tok: Any,
    pad_id: int,
) -> Dict[str, Any]:
    """
    Single clean batched pass on the 14 disjoint `TRAIN` probes + 4 EOS probes (`~5s`):
      - `[40, 256]` active routing mass for: `int_all_T/C`, `int_content_T`, `int_content_C`,
        `int_content_Logic`, `int_content_Arith`, `int_content_OB`, `int_yr_T/C`, `last_T/C`, `last_eos4`.
      - `[40, 256, 512]` boilerplate-stripped within-expert door magnitude (`we_content_T/C`) AND
        signed directional probe-target projection (`we_dir_T/C`) using each probe's `W_lm[tgt] - W_lm[dst]`!
    """
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    # 1. Compute 4-prompt EOS routing (`last_eos4` `[40, 256]`)
    eos_prompts = [
        "Reply with ONLY the number 42.",
        "Reply with ONLY the word YES.",
        "What is 12 + 15? Reply with ONLY the number.",
        "Say ONLY the letter Q.",
    ]
    eos_pids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
        for p in eos_prompts
    ]
    eos_seqs = []
    for p_ids in eos_pids:
        lg = forward_40L_b1_p27(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=None, spec=None, tail_k=1)
        eos_seqs.append(p_ids + [int(torch.argmax(lg[0]).item())])

    # Run all 14 TRAIN probes + 4 EOS sequences in one rpad batch (18 sequences total!)
    all_seqs = [p["p_ids"] for p in probes] + eos_seqs
    B = len(all_seqs)
    max_L = max(len(x) for x in all_seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, x in enumerate(all_seqs):
        pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
        am[bi, : len(x)] = 1

    # Precompute each probe's `Delta_lm = unit(W_lm[tgt0] - W_lm[dst0])` in `R^D` (for signed `we_dir`!)
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    delta_lm = torch.zeros((len(probes), D), device=dev, dtype=torch.float32)
    for bi, pr in enumerate(probes):
        t0 = pr["tgt_cands"][0][0]
        d0 = pr["dst_cands"][0][0]
        dv = (engine.lm_head_weight[t0].float() - engine.lm_head_weight[d0].float()) * g_fin
        delta_lm[bi] = dv / dv.norm().clamp_min(1e-8)

    # Masks on `[B, max_L]`
    n_p = len(probes)
    is_triv = [p["group"].startswith("triv") for p in probes]
    is_yr_t = [p["group"] == "triv_yr" for p in probes]
    is_yr_c = [p["group"] in ("core_arith_yr", "core_ob_yr") for p in probes]
    is_logic = [p["group"] == "core_logic" for p in probes]
    is_arith = [p["group"].startswith("core_arith") for p in probes]
    is_ob = [p["group"].startswith("core_ob") for p in probes]

    keys_2d = [
        "int_all_T", "int_all_C",
        "int_content_T", "int_content_C", "int_content_Logic", "int_content_Arith", "int_content_OB",
        "int_yr_T", "int_yr_C", "last_T", "last_C", "last_eos4",
    ]
    m2d: Dict[str, torch.Tensor] = {k: torch.zeros((R, E), dtype=torch.float32) for k in keys_2d}
    we_mag_t = torch.zeros((R, E, J), dtype=torch.float32)
    we_mag_c = torch.zeros((R, E, J), dtype=torch.float32)
    we_dir_t = torch.zeros((R, E, J), dtype=torch.float32)
    we_dir_c = torch.zeros((R, E, J), dtype=torch.float32)

    # Prebuild index masks per bucket on GPU
    def _mk_mask(pred_fn, content_only: bool = False, last_only: bool = False) -> torch.Tensor:
        m = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
        for bi in range(n_p):
            if not pred_fn(bi):
                continue
            Lp = len(probes[bi]["p_ids"])
            if last_only:
                m[bi, Lp - 1] = True
            elif content_only:
                for pos in probes[bi]["content_pos"]:
                    m[bi, pos] = True
            else:
                m[bi, 3 : Lp - 1] = True
        return m.reshape(-1)

    masks_2d = {
        "int_all_T": _mk_mask(lambda i: is_triv[i], content_only=False),
        "int_all_C": _mk_mask(lambda i: not is_triv[i], content_only=False),
        "int_content_T": _mk_mask(lambda i: is_triv[i], content_only=True),
        "int_content_C": _mk_mask(lambda i: not is_triv[i], content_only=True),
        "int_content_Logic": _mk_mask(lambda i: is_logic[i], content_only=True),
        "int_content_Arith": _mk_mask(lambda i: is_arith[i], content_only=True),
        "int_content_OB": _mk_mask(lambda i: is_ob[i], content_only=True),
        "int_yr_T": _mk_mask(lambda i: is_yr_t[i], content_only=True),
        "int_yr_C": _mk_mask(lambda i: is_yr_c[i], content_only=True),
        "last_T": _mk_mask(lambda i: is_triv[i], last_only=True),
        "last_C": _mk_mask(lambda i: not is_triv[i], last_only=True),
    }
    m_eos = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    for ei in range(4):
        bi = n_p + ei
        m_eos[bi, len(all_seqs[bi]) - 1] = True
    masks_2d["last_eos4"] = m_eos.reshape(-1)

    # Probe-index of every flat position for signed `we_dir`
    flat_bi = torch.arange(B, device=dev).unsqueeze(1).expand(B, max_L).reshape(-1)
    m_we_t = masks_2d["int_content_T"]
    m_we_c = masks_2d["int_content_Logic"] | masks_2d["int_content_Arith"]

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_flat = am.reshape(-1) == 1
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        )
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * max_L, D)

        # Exact routing weights + active door energies on content tokens
        rl = F.linear(mf, layer.mlp.gate.weight).float()
        tv, ti = torch.topk(rl, k=int(engine.moe_nf4[L].top_k), dim=-1)
        tw = F.softmax(tv, dim=-1)
        for k_nm, mk in masks_2d.items():
            idx = torch.nonzero(mk, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                acc = torch.zeros(E, device=dev, dtype=torch.float32)
                acc.scatter_add_(0, ti[idx].reshape(-1), tw[idx].reshape(-1))
                m2d[k_nm][L] = acc.cpu()

        # Boilerplate-stripped 512-door magnitude & signed directional projection on content tokens (`m_we_t` & `m_we_c`)
        moe = engine.moe_nf4[L]
        for mk_we, dst_mag, dst_dir in ((m_we_t, we_mag_t, we_dir_t), (m_we_c, we_mag_c, we_dir_c)):
            idx = torch.nonzero(mk_we, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            e_sel = ti[idx]       # [M, K]
            w_sel = tw[idx]       # [M, K]
            x_sel = mf[idx]       # [M, D]
            p_sel = flat_bi[idx]  # [M]
            uniq_e, inv = torch.unique(e_sel.reshape(-1), sorted=True, return_inverse=True)
            gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)  # [U, D, J]
            dn_norm = dn_u.float().norm(dim=1)  # [U, J]
            M_tok, K_k = e_sel.shape
            x_rep = x_sel.unsqueeze(1).expand(M_tok, K_k, D).reshape(-1, 1, D)
            gu_r = gu_u.index_select(0, inv)
            gp, up = torch.bmm(x_rep, gu_r.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = (F.silu(gp) * up).float()  # [M*K, J]
            mag = act.abs() * dn_norm.index_select(0, inv) * w_sel.reshape(-1, 1)
            # Signed projection onto probe's `(W_lm[tgt] - W_lm[dst])` direction!
            dv_r = delta_lm[p_sel].unsqueeze(1).expand(M_tok, K_k, D).reshape(-1, 1, D)
            proj = torch.bmm(dv_r, dn_u.index_select(0, inv).float()).squeeze(1)  # [M*K, J]
            sdir = (act * proj).clamp_min(0.0) * w_sel.reshape(-1, 1)  # positive support toward probe answer!
            acc_m = torch.zeros((E, J), device=dev, dtype=torch.float32)
            acc_d = torch.zeros((E, J), device=dev, dtype=torch.float32)
            acc_m.index_add_(0, e_sel.reshape(-1), mag)
            acc_d.index_add_(0, e_sel.reshape(-1), sdir)
            dst_mag[L] = acc_m.cpu()
            dst_dir[L] = acc_d.cpu()

        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p27_fast(moe, mf, layer.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    return {
        "m2d": m2d,
        "we_mag_T": we_mag_t, "we_mag_C": we_mag_c,
        "we_dir_T": we_dir_t, "we_dir_C": we_dir_c,
    }


def within_expert_auc_3d(sc_3d: torch.Tensor, t_3d: torch.Tensor, c_3d: torch.Tensor) -> float:
    """Mean within-expert Mann-Whitney AUC over active `(L, e)` experts having both T and C mass."""
    R, E, _ = sc_3d.shape
    vals = []
    for L in range(R):
        for e in range(E):
            p = t_3d[L, e]
            q = c_3d[L, e]
            if float(p.sum().item()) > 1e-6 and float(q.sum().item()) > 1e-6:
                vals.append(mw_auc_1d(sc_3d[L, e], p, q))
    return round(sum(vals) / max(1, len(vals)), 4)


# ---------------------------------------------------------------------------
# 3. PART A.3 — 5 Pure-Weight Zero-Token Continents + Pre-Top-K / W_d Operators
# ---------------------------------------------------------------------------

def _norm_sym(M: torch.Tensor) -> torch.Tensor:
    M = 0.5 * (M + M.T)
    return M / M.norm().clamp_min(1e-12)


def _norm_tr(M: torch.Tensor) -> torch.Tensor:
    return M / M.trace().clamp_min(1e-12)


@torch.no_grad()
def compute_or_load_p27_continents(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], Dict[str, List[torch.Tensor]]]:
    """
    Computes strictly 0-token pure-weight invariants across ALL 5 continents + exact `S_sym` / `V_Mem`
    operators for `B2_PRETOPK_WGATE_PROJ` and `B3_POLYSEMANTIC_WD_SURGERY` (~22s FP32 on A100).
    """
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    # 1. Introspect HC=4 & DeltaNet tau_0 = 1/(1 - g_0)
    hc_params_a = {k: list(v.shape) for k, v in engine.layers[0].attn_hyper_connection.named_parameters()}
    hc_params_m = {k: list(v.shape) for k, v in engine.layers[0].mlp_hyper_connection.named_parameters()}
    la0 = next(l.linear_attn for l in engine.layers if l.layer_type == "linear_attention")
    dn_params = {k: list(v.shape) for k, v in la0.named_parameters()}

    # Build per-layer Attention head tensors (`W_o_h`, `W_v_h`, `W_qk`, `M_h = W_o W_v`, `tau_0`)
    tau_list: List[float] = []
    rv_dn_list: List[float] = []
    S_sym_L: List[torch.Tensor] = []
    E_ov_out_L: List[torch.Tensor] = []
    E_ov_in_L: List[torch.Tensor] = []
    S_sym_tau_L: List[torch.Tensor] = []
    E_ov_tau_L: List[torch.Tensor] = []
    Om_V_copy_L: List[torch.Tensor] = []
    Om_V_mem_L: List[torch.Tensor] = []
    Om_QK_L: List[torch.Tensor] = []

    # Compact per-head basis norms for sparse 1,120-head bipartite coupling (`[H_tot, D]` via top-k/mean?
    # Better: exact `[40, 256, 1120]` via `W_gate @ W_O_h` and `W_d @ W_V_h` computed cleanly per head!)
    # Store compressed head projectors on GPU? 1,120 heads × 128 × 2048 bf16 = 587 MB — fits trivially on 80GB A100!
    head_wo_list: List[torch.Tensor] = []
    head_wv_list: List[torch.Tensor] = []
    head_rv_vals: List[float] = []
    head_layers: List[int] = []

    G_lane_4 = [torch.zeros((D, D), device=dev, dtype=torch.float32) for _ in range(4)]

    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        ga_4 = 1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        gm_4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_attn = ga_4.pow(2).mean(dim=0).sqrt()

        # HC=4 4-lane operators from `input_mix_weight_down` (Phase 2V exact formula!)
        hc_da = layer.attn_hyper_connection.input_mix_weight_down.weight.float().view(-1, engine.HC, D)
        hc_dm = layer.mlp_hyper_connection.input_mix_weight_down.weight.float().view(-1, engine.HC, D)
        for s in range(4):
            wa = hc_da[:, s, :] * ga_4[s].unsqueeze(0)
            wm = hc_dm[:, s, :] * gm_4[s].unsqueeze(0)
            G_lane_4[s].add_(_norm_tr(wa.T @ wa + wm.T @ wm))

        s_sym = torch.zeros((D, D), device=dev, dtype=torch.float32)
        e_out = torch.zeros((D, D), device=dev, dtype=torch.float32)
        e_in = torch.zeros((D, D), device=dev, dtype=torch.float32)
        s_sym_t = torch.zeros((D, D), device=dev, dtype=torch.float32)
        e_out_t = torch.zeros((D, D), device=dev, dtype=torch.float32)
        ov_c = torch.zeros((D, D), device=dev, dtype=torch.float32)
        ov_m = torch.zeros((D, D), device=dev, dtype=torch.float32)
        oqk = torch.zeros((D, D), device=dev, dtype=torch.float32)

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            nk, dk = int(la.num_k_heads), int(la.head_k_dim)
            kd, vd = nk * dk, nv * dv
            rv_L = dn_rv[di].float()  # [nv]
            di += 1

            # Intrinsic DeltaNet retention horizon `tau_0 = 1 / (1 - g_0)` from A_log & dt_bias
            a_log = getattr(la, "A_log", None)
            dt_b = getattr(la, "dt_bias", None)
            if a_log is not None and dt_b is not None:
                g0 = torch.exp(-torch.exp(a_log.float()) * F.softplus(dt_b.float())).clamp(0.0, 0.9999)
                tau0 = 1.0 / (1.0 - g0)
                if tau0.numel() != nv:
                    tau0 = tau0.reshape(-1)[:nv]
            else:
                tau0 = torch.ones(nv, device=dev)
            w_tau = torch.log1p(tau0).to(dev)
            tau_list.extend(tau0.detach().cpu().tolist())
            rv_dn_list.extend(rv_L.tolist())

            w_in = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            w_q = w_in[:kd, :]
            w_k = w_in[kd : 2 * kd, :]
            w_v_h = w_in[2 * kd : 2 * kd + vd, :].view(nv, dv, D)
            w_o_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()  # [nv, D, dv]
            oqk = w_q.T @ w_q + w_k.T @ w_k

            # Vectorized M_h = W_o_h @ W_v_h `[nv, D, D]` via chunking to stay < 1 GB
            M_all = torch.bmm(w_o_h, w_v_h)  # [nv, D, D] (32 * 2048 * 2048 * 4 = 512 MB!)
            s_sym = 0.5 * (M_all.sum(dim=0) + M_all.sum(dim=0).T)
            s_sym_w = (M_all * w_tau.view(nv, 1, 1)).sum(dim=0)
            s_sym_t = 0.5 * (s_sym_w + s_sym_w.T)
            # E_ov_out = sum_h M_h M_h^T, E_ov_in = sum_h M_h^T M_h
            e_out = torch.einsum("hij,hkj->ik", M_all, M_all)
            e_in = torch.einsum("hji,hjk->ik", M_all, M_all)
            e_out_t = torch.einsum("h,hij,hkj->ik", w_tau, M_all, M_all)
            del M_all

            pos = rv_L.to(dev) > 0.0
            if pos.any():
                vp = w_v_h[pos].reshape(-1, D)
                ov_c = vp.T @ vp
            if (~pos).any():
                vm = w_v_h[~pos].reshape(-1, D)
                ov_m = vm.T @ vm

            # Store BF16 orthonormalized head bases for exact sparse 1,120-head bipartite coupling
            head_wo_list.append(w_o_h.to(torch.bfloat16))   # [nv, D, dv]
            head_wv_list.append(w_v_h.to(torch.bfloat16))   # [nv, dv, D]
            head_rv_vals.extend(rv_L.tolist())
            head_layers.extend([L] * nv)
        else:
            sa = layer.self_attn
            nq = int(sa.config.num_attention_heads)
            nkv = int(sa.config.num_key_value_heads)
            hd = int(sa.head_dim)
            rep = nq // nkv
            rv_L = fa_rv[fi].float()  # [nq]
            fi += 1

            w_q = (sa.q_proj.weight.float() * g_attn.unsqueeze(0)).view(nq, -1, D)[:, :hd, :].reshape(nq * hd, D)
            w_k = sa.k_proj.weight.float() * g_attn.unsqueeze(0)
            w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            w_o_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()  # [nq, D, hd]
            oqk = w_q.T @ w_q + w_k.T @ w_k

            M_all = torch.bmm(w_o_h, w_v_h)  # [16, D, D]
            s_sym = 0.5 * (M_all.sum(dim=0) + M_all.sum(dim=0).T)
            s_sym_t = s_sym.clone()
            e_out = torch.einsum("hij,hkj->ik", M_all, M_all)
            e_in = torch.einsum("hji,hjk->ik", M_all, M_all)
            e_out_t = e_out.clone()
            del M_all

            pos = rv_L.to(dev) > 0.0
            if pos.any():
                vp = w_v_h[pos].reshape(-1, D)
                ov_c = vp.T @ vp
            if (~pos).any():
                vm = w_v_h[~pos].reshape(-1, D)
                ov_m = vm.T @ vm

            head_wo_list.append(w_o_h.to(torch.bfloat16))   # [nq, D, hd]
            head_wv_list.append(w_v_h.to(torch.bfloat16))   # [nq, hd, D]
            head_rv_vals.extend(rv_L.tolist())
            head_layers.extend([L] * nq)

        S_sym_L.append(s_sym.cpu())
        E_ov_out_L.append(e_out.cpu())
        E_ov_in_L.append(e_in.cpu())
        S_sym_tau_L.append(s_sym_t.cpu())
        E_ov_tau_L.append(e_out_t.cpu())
        Om_V_copy_L.append(ov_c.cpu())
        Om_V_mem_L.append(ov_m.cpu())
        Om_QK_L.append(oqk.cpu())

    tau_corr = round(spearman_rho_exact(torch.tensor(tau_list), torch.tensor(rv_dn_list)), 4) if tau_list else 0.0
    introspect = {
        "hc_attn_params": hc_params_a,
        "hc_mlp_params": hc_params_m,
        "dn_params": dn_params,
        "dn_tau0_stats": {
            "n_heads": len(tau_list),
            "median": round(float(torch.tensor(tau_list).median().item()), 3) if tau_list else 0.0,
            "p90": round(float(torch.quantile(torch.tensor(tau_list), 0.9).item()), 3) if tau_list else 0.0,
            "corr_with_rv": tau_corr,
        },
    }

    # Prebuild causal prefix `<= L` and suffix `> L` operators on CPU (compact `[D, D]` each)
    pref_S_sym, pref_E_out, pref_S_tau, pref_E_tau = [], [], [], []
    acc_s = torch.zeros((D, D))
    acc_e = torch.zeros((D, D))
    acc_st = torch.zeros((D, D))
    acc_et = torch.zeros((D, D))
    for L in range(R):
        acc_s = acc_s + S_sym_L[L]
        acc_e = acc_e + E_ov_out_L[L]
        acc_st = acc_st + S_sym_tau_L[L]
        acc_et = acc_et + E_ov_tau_L[L]
        pref_S_sym.append(acc_s.clone())
        pref_E_out.append(acc_e.clone())
        pref_S_tau.append(acc_st.clone())
        pref_E_tau.append(acc_et.clone())

    suff_S_sym: List[Optional[torch.Tensor]] = [None] * R
    suff_E_in: List[Optional[torch.Tensor]] = [None] * R
    suff_Vc: List[Optional[torch.Tensor]] = [None] * R
    suff_Vm: List[Optional[torch.Tensor]] = [None] * R
    suff_QK: List[Optional[torch.Tensor]] = [None] * R
    as_s = torch.zeros((D, D))
    as_e = torch.zeros((D, D))
    as_vc = torch.zeros((D, D))
    as_vm = torch.zeros((D, D))
    as_qk = torch.zeros((D, D))
    for L in range(R - 1, -1, -1):
        if L < R - 1:
            suff_S_sym[L] = as_s.clone()
            suff_E_in[L] = as_e.clone()
            suff_Vc[L] = as_vc.clone()
            suff_Vm[L] = as_vm.clone()
            suff_QK[L] = as_qk.clone()
        as_s = as_s + S_sym_L[L]
        as_e = as_e + E_ov_in_L[L]
        as_vc = as_vc + Om_V_copy_L[L]
        as_vm = as_vm + Om_V_mem_L[L]
        as_qk = as_qk + Om_QK_L[L]
    # For L=39 (last layer), fallback to global S_sym/V for scalar scoring (for Q_Write we leave L=39 untouched!)
    suff_S_sym[R - 1] = as_s.clone()
    suff_E_in[R - 1] = as_e.clone()
    suff_Vc[R - 1] = as_vc.clone()
    suff_Vm[R - 1] = as_vm.clone()
    suff_QK[R - 1] = as_qk.clone()

    ops_bundle = {
        "pref_S_sym": pref_S_sym, "pref_E_out": pref_E_out,
        "suff_S_sym": suff_S_sym, "suff_E_in": suff_E_in,
        "suff_Vc": suff_Vc, "suff_Vm": suff_Vm, "suff_QK": suff_QK,
    }

    if cache_path.exists():
        saved = torch.load(cache_path, map_location="cpu", weights_only=False)
        del head_wo_list, head_wv_list
        torch.cuda.empty_cache()
        return saved["scores"], saved["introspect"], ops_bundle

    # 2. Precompute normalized W_emb (BF16 on GPU) & W_lm for Continent 1 (0 text!)
    W_emb_raw = engine.embed_tokens.weight.detach()  # [V, D] bf16 on GPU
    V_vocab = int(W_emb_raw.shape[0])
    emb_mu = torch.zeros(D, device=dev, dtype=torch.float32)
    for i0 in range(0, V_vocab, 32768):
        emb_mu.add_(W_emb_raw[i0 : i0 + 32768].float().sum(dim=0))
    emb_mu /= float(V_vocab)
    # Row-normalized centered W_emb in BF16 (~1 GB VRAM)
    W_emb_u = torch.empty((V_vocab, D), device=dev, dtype=torch.bfloat16)
    for i0 in range(0, V_vocab, 32768):
        ch = W_emb_raw[i0 : i0 + 32768].float() - emb_mu
        ch = ch / ch.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        W_emb_u[i0 : i0 + 32768] = ch.to(torch.bfloat16)
    W_lm_bf = engine.lm_head_weight.detach()  # [V, D] bf16

    # HC=4 Lane-1 vs Lane-2 normalized operators (Phase 2V: Lane 1 = Trivia, Lane 2 = Reasoning!)
    G_L1 = _norm_tr(G_lane_4[1])
    G_L2 = _norm_tr(G_lane_4[2])

    # Pre-normalize head rv vector (`sign` + magnitude)
    head_rv_t = torch.tensor(head_rv_vals, device=dev, dtype=torch.float32)  # [1120]
    head_layers_t = torch.tensor(head_layers, device=dev, dtype=torch.long)

    score_names = [
        "E_EmbKurt_Gate", "E_EmbTopK_Gate", "E_EmbRoute_IPR", "E_Emb2LM_AssocJump",
        "E_HeadSparse_ReadRV", "E_HeadSparse_WriteRV",
        "I_NegEffRank_Wd", "I_SpecConc_Wd", "I_CosGD_Abs", "I_CosGU_Signed", "I_GateCone_Wg",
        "O2_Gate_OVFid", "O2c_Gate_OVFid_Tau", "O3_Wd_WriteCS_V", "O4_Wd_WriteMemVsQK", "O5_Wd_OVFid",
        "H1_HC4_L2vsL1_Gate", "H2_HC4_L2vsL1_Wd",
    ]
    scores: Dict[str, torch.Tensor] = {k: torch.empty((R, E), dtype=torch.float32) for k in score_names}
    d_wd_ovfid = torch.empty((R, E, J), dtype=torch.float32)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_mlp = g4.pow(2).mean(dim=0).sqrt()

        w_g = layer.mlp.gate.weight.float()
        w_gc = w_g - w_g.mean(dim=0, keepdim=True)
        w_gs = w_gc * g_mlp.unsqueeze(0)
        w_gsu = w_gs / w_gs.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [E, 1024, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, J]
        Wg = gu[:, :J, :] * g_mlp.view(1, 1, D)
        Wu = gu[:, J:, :] * g_mlp.view(1, 1, D)
        Wd = dn.transpose(1, 2).contiguous()  # [E, J, D]
        del gu, dn

        # --- CONTINENT 1: Sparse 4th-Moment Dictionary (`W_emb -> W_gate / SwiGLU -> W_lm`) ---
        # `Z = W_emb_u @ w_gsu.T` chunked (`[V, E]`) — exact 2nd, 4th moments, Top-32 peak, & Top-8 routing IPR!
        m2 = torch.zeros(E, device=dev, dtype=torch.float64)
        m4 = torch.zeros(E, device=dev, dtype=torch.float64)
        top_vals = torch.full((32, E), -1e9, device=dev, dtype=torch.float32)
        top_idx = torch.zeros((32, E), device=dev, dtype=torch.long)
        rt_p1 = torch.zeros(E, device=dev, dtype=torch.float64)
        rt_p2 = torch.zeros(E, device=dev, dtype=torch.float64)
        wg_bf = w_gsu.to(torch.bfloat16).T  # [D, E]
        wraw_bf = (w_g * g_mlp.unsqueeze(0)).to(torch.bfloat16).T
        for i0 in range(0, V_vocab, 32768):
            i1 = min(i0 + 32768, V_vocab)
            z = (W_emb_u[i0:i1] @ wg_bf).float()  # [C, E]
            z2 = z * z
            m2.add_(z2.double().sum(dim=0))
            m4.add_((z2 * z2).double().sum(dim=0))
            tv_c, ti_c = torch.topk(z, k=32, dim=0)
            cat_v = torch.cat([top_vals, tv_c], dim=0)
            cat_i = torch.cat([top_idx, ti_c + i0], dim=0)
            top_vals, sel = torch.topk(cat_v, k=32, dim=0)
            top_idx = torch.gather(cat_i, 0, sel)
            # Exact 0-text vocabulary routing IPR using top-8 softmax across experts per vocab row
            rl_v = (W_emb_u[i0:i1] @ wraw_bf).float()
            rtv, rti = torch.topk(rl_v, k=8, dim=-1)
            rtw = F.softmax(rtv, dim=-1).double()
            rt_p1.scatter_add_(0, rti.reshape(-1), rtw.reshape(-1))
            rt_p2.scatter_add_(0, rti.reshape(-1), (rtw * rtw).reshape(-1))
        kurt = (m4 / float(V_vocab)) / (m2 / float(V_vocab)).pow(2).clamp_min(1e-12)
        # Higher kurtosis / higher top32 / higher IPR => MORE sparse entity-localized => Trivia (negate so Core > Trivia!)
        scores["E_EmbKurt_Gate"][L] = (-torch.log(kurt.float().clamp_min(1.0))).cpu()
        scores["E_EmbTopK_Gate"][L] = (-top_vals.pow(2).mean(dim=0) / (m2.float() / float(V_vocab)).clamp_min(1e-8)).cpu()
        ipr = rt_p2 / rt_p1.pow(2).clamp_min(1e-12)
        scores["E_EmbRoute_IPR"][L] = (-torch.log(ipr.float().clamp_min(1e-12))).cpu()

        # `E_Emb2LM_AssocJump`: pass each expert's top-4 `W_emb` rows through its static SwiGLU -> W_lm!
        k_ass = 4
        e_toks = top_idx[:k_ass, :].T.contiguous()  # [E, 4]
        e_vecs = W_emb_raw[e_toks].float()  # [E, 4, D]
        gp_a = torch.bmm(e_vecs, Wg.transpose(1, 2))
        up_a = torch.bmm(e_vecs, Wu.transpose(1, 2))
        y_a = torch.bmm(F.silu(gp_a) * up_a, Wd)  # [E, 4, D]
        y_flat = y_a.reshape(E * k_ass, D)
        y_flat = (y_flat / y_flat.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(torch.bfloat16)
        # Project to W_lm in 1 fast BF16 matmul (`1024 x 2048 @ 2048 x 248320` -> ~2ms!)
        lm_s = (y_flat @ W_lm_bf.T).float()  # [E*4, V]
        src_ids = e_toks.reshape(-1)
        self_z = lm_s.gather(1, src_ids.unsqueeze(1)).squeeze(1)
        std_z = lm_s.std(dim=-1).clamp_min(1e-6)
        lm_s.scatter_(1, src_ids.unsqueeze(1), -1e9)
        max_off = lm_s.max(dim=-1).values
        jump = ((max_off - self_z) / std_z).view(E, k_ass).mean(dim=-1)
        # Higher off-diagonal associative jump => entity->fact lookup => Trivia (negate so Core > Trivia!)
        scores["E_Emb2LM_AssocJump"][L] = (-jump).cpu()
        del lm_s, y_a, y_flat, e_vecs

        # --- CONTINENT 2: Head-Resolved Sparse `1,120`-Head `L_4` Bipartite Coupling ---
        # Read: `||w_gsu @ W_O_h||_2^2` for causal heads `L' <= L`
        # Write: `||Wd_e @ W_V_h^T||_F^2 / ||Wd_e||_F^2` for downstream heads `L' > L` (or all if L=39)
        w_read_c = []
        rv_read_c = []
        w_write_c = []
        rv_write_c = []
        # Pre-compress Wd per expert into top-16 right singular vectors? Even faster: `[E, J, D]` -> `Wd_cov_s = Wd` in BF16!
        # Actually `W_gsu` is `[E, D]`, so for each layer `L'`, `head_wo_list[L']` is `[H, D, d]` -> `einsum('ed,hdk->ehk')`!
        w_gsu_bf = w_gsu.to(torch.bfloat16)
        # Expert write Gram trace: for each head `h`, `tr(Wd_e^T W_v_h^T W_v_h Wd_e) = ||Wd_e W_v_h^T||_F^2`
        # Reduce J=512 -> fast 32-dim random-free top-32 SVD or direct BF16? Wait: direct `Wd_bf @ Wv_bf.T` per layer `L'`
        # has 256*512 = 131k rows × 2048 × 4096 — too slow across 40×40! Instead use exact `G_e = Wd_e^T Wd_e`? No,
        # exact head-basis trace: `W_v_h` is `[d, D]` -> `Wd_e @ W_v_h^T` is `[E, 512, d]`, summed over 512:
        # Take exact rank-16 SVD of each `Wd_e` (`256` experts × `[512, 2048]` via `G_d = Wd @ Wd.T` `[256, 512, 512]` which we ALREADY compute for `I_NegEffRank_Wd`!!).
        G_d = torch.bmm(Wd, Wd.transpose(1, 2))  # [E, 512, 512]
        evals_d, evecs_d = torch.linalg.eigh(G_d)  # ascending!
        evals_d = evals_d.clamp_min(0.0)
        tot_e = evals_d.sum(dim=-1).clamp_min(1e-12)
        ev_max = evals_d[:, -1].clamp_min(1e-12)
        # Continent 3: Sign-fixed `I_NegEffRank_Wd` & `I_SpecConc_Wd` (from exact `evals_d`!)
        eff_r = tot_e / ev_max
        scores["I_NegEffRank_Wd"][L] = (-eff_r).cpu()
        scores["I_SpecConc_Wd"][L] = (ev_max / tot_e).cpu()
        # Top-16 exact right singular vectors weighted by `sigma`: `U16^T @ Wd` -> `[E, 16, D]`! (captures >60% energy, 32x faster!)
        U16 = evecs_d[:, :, -16:].transpose(1, 2)  # [E, 16, 512]
        Wd_r16 = torch.bmm(U16, Wd)  # [E, 16, D] (row norms = top-16 singular values!)
        Wd_r16 = (Wd_r16 / Wd_r16.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)).to(torch.bfloat16)
        del G_d, evals_d, evecs_d, U16

        # Exact `1,120`-head coupling across `L' <= L` (Read) and `L' > L` (Write)
        for Lp in range(R):
            mask_lp = (head_layers_t == Lp)
            rv_lp = head_rv_t[mask_lp]
            if Lp <= L:
                wo_lp = head_wo_list[Lp]  # [H, D, d] bf16
                H_lp, _, d_lp = wo_lp.shape
                proj_r = (w_gsu_bf @ wo_lp.permute(1, 0, 2).reshape(D, H_lp * d_lp)).float().view(E, H_lp, d_lp)
                c_r = proj_r.pow(2).sum(dim=-1)  # [E, H]
                w_read_c.append(c_r)
                rv_read_c.append(rv_lp)
            if Lp > L or L == R - 1:
                wv_lp = head_wv_list[Lp]  # [H, d, D] bf16
                # `[E, 16, D]` x `[H, d, D]` -> `[E, H, 16, d]` via flat matmul `[E*16, D] @ [D, H*d]`
                H_lp, d_lp, _ = wv_lp.shape
                p_w = (Wd_r16.reshape(E * 16, D) @ wv_lp.reshape(H_lp * d_lp, D).T).float().view(E, 16, H_lp, d_lp)
                c_w = p_w.pow(2).sum(dim=(1, 3))  # [E, H]
                w_write_c.append(c_w)
                rv_write_c.append(rv_lp)

        C_rd = torch.cat(w_read_c, dim=1)       # [E, H_le]
        rv_rd = torch.cat(rv_read_c, dim=0)     # [H_le]
        C_rd_n = C_rd / C_rd.mean(dim=1, keepdim=True).clamp_min(1e-8)
        w4_rd = C_rd_n.pow(2)  # C^2 = L4 energy weighting!
        scores["E_HeadSparse_ReadRV"][L] = ((w4_rd * rv_rd.unsqueeze(0)).sum(dim=1) / w4_rd.sum(dim=1).clamp_min(1e-12)).cpu()

        C_wr = torch.cat(w_write_c, dim=1)
        rv_wr = torch.cat(rv_write_c, dim=0)
        C_wr_n = C_wr / C_wr.mean(dim=1, keepdim=True).clamp_min(1e-8)
        w4_wr = C_wr_n.pow(2)
        scores["E_HeadSparse_WriteRV"][L] = ((w4_wr * rv_wr.unsqueeze(0)).sum(dim=1) / w4_wr.sum(dim=1).clamp_min(1e-12)).cpu()
        del Wd_r16, C_rd, C_wr

        # --- CONTINENT 3 (Rest): Intrinsic SwiGLU Geometry ---
        ng_j = Wg.norm(dim=-1).clamp_min(1e-8)
        nu_j = Wu.norm(dim=-1).clamp_min(1e-8)
        nd_j = Wd.norm(dim=-1).clamp_min(1e-8)
        scores["I_CosGD_Abs"][L] = ((Wg * Wd).sum(dim=-1).abs() / (ng_j * nd_j)).mean(dim=-1).cpu()
        scores["I_CosGU_Signed"][L] = ((Wg * Wu).sum(dim=-1) / (ng_j * nu_j)).mean(dim=-1).cpu()
        # Router-to-Gate Cone Concentration: `||W_g w_hat_gate||^2 / (||W_g||_F^2 / D)`
        g_proj = torch.bmm(Wg, w_gsu.unsqueeze(-1)).squeeze(-1).pow(2).sum(dim=-1)
        g_iso = Wg.pow(2).sum(dim=(1, 2)) / float(D)
        scores["I_GateCone_Wg"][L] = (g_proj / g_iso.clamp_min(1e-12)).cpu()

        # --- CONTINENT 4: Zero-Threshold Signed `OV` Copy-Fidelity (Read + Write + tau_0 + V_Mem vs QK) ---
        Sp = pref_S_sym[L].to(dev)
        Ep = pref_E_out[L].to(dev)
        Spt = pref_S_tau[L].to(dev)
        Ept = pref_E_tau[L].to(dev)
        # Positive `w^T S_sym w / w^T E_ov w` = Copy = Core!
        scores["O2_Gate_OVFid"][L] = (((w_gs @ Sp) * w_gs).sum(-1) / ((w_gs @ Ep) * w_gs).sum(-1).clamp_min(1e-12)).cpu()
        scores["O2c_Gate_OVFid_Tau"][L] = (((w_gs @ Spt) * w_gs).sum(-1) / ((w_gs @ Ept) * w_gs).sum(-1).clamp_min(1e-12)).cpu()

        Ss = suff_S_sym[L].to(dev)
        Es = suff_E_in[L].to(dev)
        Vc = _norm_tr(suff_Vc[L].to(dev))
        Vm = _norm_tr(suff_Vm[L].to(dev))
        QK = _norm_tr(suff_QK[L].to(dev))

        # Per-door AND per-expert Signed Downstream `OV` Copy-Fidelity on `W_d` (`[E, 512, D]`)!
        num_j = ((Wd @ Ss) * Wd).sum(dim=-1)  # [E, 512]
        den_j = ((Wd @ Es) * Wd).sum(dim=-1).clamp_min(1e-12)
        d_wd_ovfid[L] = (num_j / den_j).cpu()
        scores["O5_Wd_OVFid"][L] = (num_j.sum(dim=-1) / den_j.sum(dim=-1).clamp_min(1e-12)).cpu()

        tr_vc = ((Wd @ Vc) * Wd).sum(dim=(1, 2)).clamp_min(1e-12)
        tr_vm = ((Wd @ Vm) * Wd).sum(dim=(1, 2)).clamp_min(1e-12)
        tr_qk = ((Wd @ QK) * Wd).sum(dim=(1, 2)).clamp_min(1e-12)
        # Higher Copy/QK vs Mem => Core!
        scores["O3_Wd_WriteCS_V"][L] = torch.log(tr_vc / tr_vm).cpu()
        scores["O4_Wd_WriteMemVsQK"][L] = torch.log(tr_qk / tr_vm).cpu()

        # --- CONTINENT 5: `HC=4` Lane-2 (Reasoning) vs Lane-1 (Trivia) Alignment ---
        scores["H1_HC4_L2vsL1_Gate"][L] = torch.log(((w_gs @ G_L2) * w_gs).sum(-1).clamp_min(1e-12) / ((w_gs @ G_L1) * w_gs).sum(-1).clamp_min(1e-12)).cpu()
        scores["H2_HC4_L2vsL1_Wd"][L] = torch.log(((Wd @ G_L2) * Wd).sum(dim=(1, 2)).clamp_min(1e-12) / ((Wd @ G_L1) * Wd).sum(dim=(1, 2)).clamp_min(1e-12)).cpu()

        del Wg, Wu, Wd, Sp, Ep, Spt, Ept, Ss, Es, Vc, Vm, QK

    scores["D_Wd_OVFid_3D"] = d_wd_ovfid
    del W_emb_u, head_wo_list, head_wv_list
    torch.cuda.empty_cache()
    torch.save({"scores": scores, "introspect": introspect}, cache_path)
    return scores, introspect, ops_bundle


# ---------------------------------------------------------------------------
# 4. Breakthrough Non-Scalar Operators (`B2_PRETOPK` & `B3_WD_SURGERY`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_pretopk_wgate_operator(
    engine: Any,
    pref_S_sym: List[torch.Tensor],
    pref_E_out: List[torch.Tensor],
    alpha: float = 0.75,
    reverse: bool = False,
) -> Tuple[List[torch.Tensor], Dict[str, Any]]:
    """
    Zero-bias Pre-Top-K Router Subspace Projection (`8/8` live capacity, `sum(tw) = 1.0`!).
    For every layer `L`, solves the symmetric eigensystem of `S_sym_norm^{(<=L)}`:
      - Negative eigenvalues (`lambda_i < 0`) = associative memory / rotation directions.
      - Positive eigenvalues (`lambda_i > 0`) = copy / provenance transport directions.
    Smooth continuous filter `M_L = U diag(1 - alpha * clamp(-lambda_i / s_L, 0, 1)) U^T`
    (reversed cleanly by flipping `S_sym -> -S_sym` for exact bit-symmetric spectrum!).
    """
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    w_mods: List[torch.Tensor] = []
    ret_f = []
    for L in range(R):
        S = pref_S_sym[L].to(dev, dtype=torch.float64)
        S = 0.5 * (S + S.T)
        if reverse:
            S = -S
        evals, U = torch.linalg.eigh(S)
        # Scale by RMS eigenvalue so every layer has identical smooth spectral scale (zero layer thresholds!)
        s_rms = evals.pow(2).mean().sqrt().clamp_min(1e-12)
        # Smoothly damp negative associative subspace (`evals < 0`), leave positive copy subspace untouched (`1.0`)!
        damp = torch.clamp(-evals / (1.5 * s_rms), min=0.0, max=1.0)
        filt = 1.0 - float(alpha) * damp
        M = (U * filt.unsqueeze(0)) @ U.T  # symmetric PSD `[D, D]`
        ret_f.append(float(filt.pow(2).mean().sqrt().item()))
        w_raw = engine.layers[L].mlp.gate.weight.float()
        w_new = (w_raw @ M.float()).to(engine.dtype)
        w_mods.append(w_new)
    return w_mods, {"alpha": alpha, "reverse": reverse, "mean_frob_ret": round(sum(ret_f) / R, 4)}


@torch.no_grad()
def build_downstream_wd_surgery(
    engine: Any,
    ops_bundle: Dict[str, List[torch.Tensor]],
    mode: str = "ovfid",
    alpha: float = 0.65,
    reverse: bool = False,
) -> Tuple[List[Optional[torch.Tensor]], Dict[str, Any]]:
    """
    Causal Downstream `W_d` Subspace Surgery (`y_moe_eff^{(L)} = Q_Write^{(>L)} y_moe^{(L)}`).
    Severs ONLY the downstream associative-memory / `V_Mem`-excess write subspace inside EVERY
    polysemantic expert across `L = 0..38`, keeping `100%` of downstream `V_Copy + QK` alive!
    """
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    q_list: List[Optional[torch.Tensor]] = []
    ret_f = []
    for L in range(R):
        if L == R - 1:
            q_list.append(None)  # L=39 has no downstream Attention layers!
            continue
        if mode == "ovfid":
            S = ops_bundle["suff_S_sym"][L].to(dev, dtype=torch.float64)
            S = 0.5 * (S + S.T)
            if reverse:
                S = -S
            evals, U = torch.linalg.eigh(S)
            s_rms = evals.pow(2).mean().sqrt().clamp_min(1e-12)
            damp = torch.clamp(-evals / (1.5 * s_rms), min=0.0, max=1.0)
            filt = 1.0 - float(alpha) * damp
            Q = ((U * filt.unsqueeze(0)) @ U.T).float()
        else:
            # Generalized Rayleigh contrast: `V_Mem` vs `V_Copy + QK`!
            Vm = _norm_tr(ops_bundle["suff_Vm"][L].to(dev, dtype=torch.float64))
            Vc = _norm_tr(ops_bundle["suff_Vc"][L].to(dev, dtype=torch.float64))
            QK = _norm_tr(ops_bundle["suff_QK"][L].to(dev, dtype=torch.float64))
            Vp = 0.5 * (Vc + QK)
            Diff = (Vp - Vm) if not reverse else (Vm - Vp)
            Diff = 0.5 * (Diff + Diff.T)
            evals, U = torch.linalg.eigh(Diff)
            s_rms = evals.pow(2).mean().sqrt().clamp_min(1e-12)
            damp = torch.clamp(-evals / (1.5 * s_rms), min=0.0, max=1.0)
            filt = 1.0 - float(alpha) * damp
            Q = ((U * filt.unsqueeze(0)) @ U.T).float()
        ret_f.append(float(filt.pow(2).mean().sqrt().item()))
        q_list.append(Q)
    return q_list, {"mode": mode, "alpha": alpha, "reverse": reverse, "mean_frob_ret": round(sum(ret_f) / max(1, len(ret_f)), 4)}


# ---------------------------------------------------------------------------
# 5. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 27 CPU Smoke] Verifying `AUC_oracle`, `AUC_excess == 1.0`, `cap50`, & symmetric filter...", flush=True)
    torch.manual_seed(27)
    p = torch.zeros(40, 256)
    q = torch.zeros(40, 256)
    # 80% shared boilerplate + 20% disjoint signal
    base = torch.rand(40, 256)
    base = base / base.sum(dim=-1, keepdim=True)
    sig_t = torch.zeros(40, 256)
    sig_c = torch.zeros(40, 256)
    sig_t[:, :32] = 1.0 / 32.0
    sig_c[:, 32:64] = 1.0 / 32.0
    p = 0.8 * base + 0.2 * sig_t
    q = 0.8 * base + 0.2 * sig_c
    orc_info = tv_and_oracle_metrics(p, q)
    orc_sc = q - p  # lower = Trivia
    r_auc, ex_auc, _ = auc_raw_and_excess(orc_sc, p, q)
    assert abs(orc_info["TV"] - 0.20) < 0.01, orc_info
    assert ex_auc > 0.999, f"Oracle excess AUC must be 1.0, got {ex_auc}"
    tv_bound = 0.5 + orc_info["TV"] - 0.5 * (orc_info["TV"] ** 2)
    assert r_auc <= tv_bound + 1e-3, f"Raw AUC {r_auc} exceeded analytical TV bound {tv_bound:.4f}"

    # Verify bounded floor HalfSpace FWD==REV symmetry
    z_a = torch.randn(40, 256)
    sf, stf = build_exp_halfspace_2d(z_a, gamma=4.5, tau=0.0, floor=0.12, reverse=False)
    sr, str_ = build_exp_halfspace_2d(z_a, gamma=4.5, tau=0.0, floor=0.12, reverse=True)
    assert abs(stf["mean_s"] - str_["mean_s"]) < 1e-5 and stf["min_s"] >= 0.12, (stf, str_)
    print(f"[Phase 27 CPU Smoke PASS] TV={orc_info['TV']} | Raw_ORC={r_auc} | Excess_ORC={ex_auc} | Floor12_FWD==REV={stf['mean_s']}", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Phase 27 Orchestrator (`<= 2.5 min` on A100!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time()
    set_exact_det()
    run_cpu_smoke()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase27_clean_microscope_and_new_continents.json"
    report: Dict[str, Any] = {"phase": "phase27_clean_microscope_and_new_continents"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 27] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    dev = engine.device
    R, E, J = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    assert len(eval_suite) == 25

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats = gblob["feats"]
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)

    # ---- GATE 0 (`~0.5s`): Verify Fast Kernel Parity (2D + Pre-Top-K + Q_Write)! ----
    torch.manual_seed(27)
    mf_chk = torch.randn((19, engine.D), device=dev, dtype=engine.dtype) * 0.1
    q_chk = torch.eye(engine.D, device=dev) * 0.9 + torch.randn((engine.D, engine.D), device=dev) * 0.01
    wg_chk = [engine.layers[L].mlp.gate.weight for L in range(R)]
    sp_chk = P27Spec("chk", exp_scale_gpu=torch.rand((R, E), device=dev), w_gate_mod_gpu=wg_chk, q_write_gpu=[q_chk] * R)
    d_fast = float((
        _eval_moe_p27_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=True).float()
        - _eval_moe_p27_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=False).float()
    ).abs().max().item())
    assert d_fast < 1e-3, f"Gate 0 fail: {d_fast}"
    del mf_chk, q_chk, wg_chk, sp_chk
    report["gate0"] = {"fast_vs_n1_diff": round(d_fast, 5)}
    print(f"[Gate 0 PASS] fast_vs_n1_diff={d_fast:.6f}", flush=True)

    # ================ PART A (`~35s`, STRICTLY `TRAIN`-ONLY!) ================
    print("\n================ PART A: REPAIRED MICROSCOPE + 5 NEW CONTINENTS + ORACLE FINGERPRINT (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()

    # A.1 Repaired Boilerplate-Stripped Microscope
    tr_probes = build_p27_disjoint_train_probes(tok)
    print("  [A.1 Disjoint TRAIN Content Tokens]:", flush=True)
    for pr in tr_probes:
        print(f"    {pr['id']:14s} ({pr['group']:13s}) n_tok={len(pr['content_pos']):2d} -> {pr['content_toks']}", flush=True)
    mic = collect_clean_train_microscope(engine, tr_probes, tok, pad_id)
    m2d = mic["m2d"]

    ceilings = {
        "int_all_TC": tv_and_oracle_metrics(m2d["int_all_T"], m2d["int_all_C"]),
        "int_content_TC": tv_and_oracle_metrics(m2d["int_content_T"], m2d["int_content_C"]),
        "int_content_T_vs_Logic": tv_and_oracle_metrics(m2d["int_content_T"], m2d["int_content_Logic"]),
        "int_content_T_vs_Arith": tv_and_oracle_metrics(m2d["int_content_T"], m2d["int_content_Arith"]),
        "int_content_T_vs_OB": tv_and_oracle_metrics(m2d["int_content_T"], m2d["int_content_OB"]),
        "int_yr_TC": tv_and_oracle_metrics(m2d["int_yr_T"], m2d["int_yr_C"]),
        "last_TC": tv_and_oracle_metrics(m2d["last_T"], m2d["last_C"]),
    }
    print("\n  [A.1 Exact Microscope Ceilings (`TV` & `AUC_oracle`)]:", flush=True)
    for ck, cv in ceilings.items():
        print(f"    {ck:24s} | TV={cv['TV']:.4f} ({cv['TV_e_m_l']}) | AUC_oracle={cv['AUC_oracle']:.4f} ({cv['ORC_e_m_l']})", flush=True)
    report["part_a_ceilings"] = ceilings

    # A.2 & A.3 Compute 5 Pure-Weight Zero-Token Continents + Operators
    c27, introspect, ops_bundle = compute_or_load_p27_continents(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p27_new_continents.pt")
    print(f"\n  [A.2 Introspect] DN tau_0={introspect['dn_tau0_stats']} | HC_attn={list(introspect['hc_attn_params'].keys())}", flush=True)
    report["part_a_introspect"] = introspect

    # Within-expert boilerplate-stripped 512-door `we_mag` & signed `we_dir` check!
    we_audit = {
        "D_UniHard_we_mag": within_expert_auc_3d(u22["P_Door_UniHard"], mic["we_mag_T"], mic["we_mag_C"]),
        "D_UniHard_we_dir": within_expert_auc_3d(u22["P_Door_UniHard"], mic["we_dir_T"], mic["we_dir_C"]),
        "D_Wd_OVFid_we_mag": within_expert_auc_3d(c27["D_Wd_OVFid_3D"], mic["we_mag_T"], mic["we_mag_C"]),
        "D_Wd_OVFid_we_dir": within_expert_auc_3d(c27["D_Wd_OVFid_3D"], mic["we_dir_T"], mic["we_dir_C"]),
    }
    print(f"  [A.1b Boilerplate-Stripped 512-Door Within-Expert AUC] {we_audit}", flush=True)
    report["part_a_we_audit"] = we_audit

    # Strict 2D `RG-NR` residualization with HARD-ASSERTED `max_L |rG|, |rW|, |rWg| < 0.05` across ALL 40 layers!
    norm_covs = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    n_gate, n_wd, n_wg = norm_covs

    def _nr2_strict(t: torch.Tensor, nm: str) -> Tuple[torch.Tensor, float]:
        # Exact per-layer iterated rank-Hermite OLS residualization (drives ALL 40 layers `max_L |rho| < 0.01`!)
        out = within_layer_rg_hermite_residualize(t, norm_covs)
        for L in range(R):
            # Design matrix `[1, r_k, z_k, z_k^2-1, z_k^3-3z_k]` in fp64 for zero-ridge exact orthogonalization
            cols = [torch.ones(E, dtype=torch.float64)]
            for nc in norm_covs:
                v = nc[L].double()
                rk = torch.empty_like(v)
                rk[torch.argsort(v, stable=True)] = torch.linspace(-1.0, 1.0, E, dtype=torch.float64)
                zk = within_layer_rank_gauss(nc[L : L + 1])[0].double()
                cols.extend([rk, zk, zk * zk - 1.0, zk * zk * zk - 3.0 * zk])
            X = torch.stack(cols, dim=1)  # [E, 13]
            y = out[L].double()
            for _ in range(4):
                mx_l = max(abs(spearman_rho_exact(y.float(), nc[L])) for nc in norm_covs)
                if mx_l < 0.015:
                    break
                # Project standardized rank of y onto orthogonal complement of X
                ry = torch.empty_like(y)
                ry[torch.argsort(y, stable=True)] = torch.linspace(-1.0, 1.0, E, dtype=torch.float64)
                beta = torch.linalg.lstsq(X, ry).solution
                y = ry - X @ beta
            out[L] = y.float()
        mx_r = max(abs(spearman_rho_exact(out[L], nc[L])) for L in range(R) for nc in norm_covs)
        assert mx_r < 0.05, f"Strict 40L max |r_norm| fail on {nm}: {mx_r:.4f}"
        return out, round(mx_r, 4)

    raw_axes: Dict[str, torch.Tensor] = {
        "R_CopySplit": feats["P_Read_CopySplit"],
        "D_UniHard_m": u22["P_Door_UniHard"].mean(-1),
    }
    for k, v in c27.items():
        if k != "D_Wd_OVFid_3D":
            raw_axes[k] = v

    nr_axes: Dict[str, torch.Tensor] = {}
    nr_maxr: Dict[str, float] = {}
    for k, v in raw_axes.items():
        nr_axes[k], nr_maxr[k] = _nr2_strict(v, k)

    # Add unified zero-extra-DOF composites (`O6_RW_OVFid`, `O6b_CS_plus_WriteV`, `O6c_CS_plus_EmbJump`)
    nr_axes["O6_RW_OVFid"], nr_maxr["O6_RW_OVFid"] = _nr2_strict(
        within_layer_rank_gauss(nr_axes["O2_Gate_OVFid"]) + within_layer_rank_gauss(nr_axes["O5_Wd_OVFid"]), "O6_RW_OVFid"
    )
    nr_axes["O6b_CS_plus_WriteV"], nr_maxr["O6b_CS_plus_WriteV"] = _nr2_strict(
        within_layer_rank_gauss(nr_axes["R_CopySplit"]) + within_layer_rank_gauss(nr_axes["O3_Wd_WriteCS_V"]), "O6b_CS_plus_WriteV"
    )
    nr_axes["O6c_CS_plus_EmbJump"], nr_maxr["O6c_CS_plus_EmbJump"] = _nr2_strict(
        within_layer_rank_gauss(nr_axes["R_CopySplit"]) + within_layer_rank_gauss(nr_axes["E_Emb2LM_AssocJump"]), "O6c_CS_plus_EmbJump"
    )

    # Score ALL axes on BOTH `AUC_raw` AND `AUC_excess` (Oracle = 1.0!) + `cap50_maxL_EOS`!
    rcs_ref = nr_axes["R_CopySplit"]
    mri_table: Dict[str, Any] = {}
    print("\n  [A.3 Grand Non-Covariance + Unified-Operator MRI (`AUC_excess`, Oracle=1.000, STRICT 40L `max|rN|<0.05`)]:", flush=True)
    print(f"    {'Axis':24s} | {'Ex_Cont':>7s} {'(Raw)':>6s} | {'Ex_Log':>6s} {'Ex_Ar':>6s} {'Ex_Yr':>6s} | {'cap50E':>6s} | {'rCS':>5s} {'maxN':>5s} | {'Depth(e/m/l)'}", flush=True)
    for k, sc in nr_axes.items():
        raw_c, ex_c, dep_c = auc_raw_and_excess(sc, m2d["int_content_T"], m2d["int_content_C"])
        _, ex_l, _ = auc_raw_and_excess(sc, m2d["int_content_T"], m2d["int_content_Logic"])
        _, ex_a, _ = auc_raw_and_excess(sc, m2d["int_content_T"], m2d["int_content_Arith"])
        _, ex_y, _ = auc_raw_and_excess(sc, m2d["int_yr_T"], m2d["int_yr_C"])
        c50e = cap_frac_max_layer(sc, m2d["last_eos4"], frac=0.50)
        rcs = round(sorted(spearman_rho_exact(sc[L], rcs_ref[L]) for L in range(R))[R // 2], 3)
        mri_table[k] = {
            "ex_cont": ex_c, "raw_cont": raw_c, "ex_logic": ex_l, "ex_arith": ex_a, "ex_yr": ex_y,
            "cap50_eos": c50e, "r_cs": rcs, "max_r_norm": nr_maxr[k], "depth_eml": dep_c,
        }
        print(
            f"    {k:24s} | {ex_c:7.4f} ({raw_c:5.3f}) | {ex_l:6.3f} {ex_a:6.3f} {ex_y:6.3f} | {c50e:6.3f} | {rcs:+5.2f} {nr_maxr[k]:5.3f} | {dep_c}",
            flush=True,
        )
    report["part_a_mri"] = mri_table

    # A.4 Top-50 `TRAIN`-Only Excess-Trivia vs Excess-Core (`Logic+Arith`) Oracle Weight Fingerprint!
    p_t = m2d["int_content_T"] / m2d["int_content_T"].sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p_c = (m2d["int_content_Logic"] + m2d["int_content_Arith"])
    p_c = p_c / p_c.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    diff_flat = (p_t - p_c).reshape(-1)
    top50_t = torch.topk(diff_flat, k=50).indices
    top50_c = torch.topk(-diff_flat, k=50).indices
    fp_tbl: Dict[str, Any] = {}
    print("\n  [A.4 Top-50 Excess-Trivia vs Top-50 Excess-Core (`Logic+Arith`) Oracle Weight Fingerprint (z_Core - z_Triv)]:", flush=True)
    for k, sc in nr_axes.items():
        zf = within_layer_rank_gauss(sc).reshape(-1)
        zt = float(zf[top50_t].mean().item())
        zc = float(zf[top50_c].mean().item())
        fp_tbl[k] = {"z_triv50": round(zt, 3), "z_core50": round(zc, 3), "delta_C_minus_T": round(zc - zt, 3)}
    for k, v in sorted(fp_tbl.items(), key=lambda kv: -abs(kv[1]["delta_C_minus_T"]))[:10]:
        print(f"    {k:24s} | z_Triv50={v['z_triv50']:+.3f} | z_Core50={v['z_core50']:+.3f} | delta(C-T)={v['delta_C_minus_T']:+.3f}", flush=True)
    report["part_a_oracle_fingerprint"] = fp_tbl

    # A.5 Critic #33 Hard Kill Gate for scalar `B1_HI_SNR_CONT`!
    rcs_ex = mri_table["R_CopySplit"]["ex_cont"]
    b1_pool = []
    for k, v in mri_table.items():
        if k in ("R_CopySplit", "D_UniHard_m"):
            continue
        if v["cap50_eos"] <= 0.60 and v["ex_logic"] > 0.55 and v["ex_arith"] > 0.55:
            if v["ex_cont"] >= 0.65 or v["ex_cont"] >= rcs_ex + 0.06:
                b1_pool.append(k)
        # Also allow sign-inverted check ONLY if a brand-new intrinsic axis is cleanly strong in opposite orientation (logged transparently!)
    b1_pick = max(b1_pool, key=lambda k: mri_table[k]["ex_cont"]) if b1_pool else None
    wd_mode = "ovfid" if mri_table["O5_Wd_OVFid"]["ex_cont"] >= max(mri_table["O3_Wd_WriteCS_V"]["ex_cont"], mri_table["O4_Wd_WriteMemVsQK"]["ex_cont"]) else "vmem_vs_copyqk"
    print(
        f"  [Part A DONE in {time.time()-t_pa:.1f}s | R_CS ex_cont={rcs_ex:.4f} | B1 Kill-Gate Pick=`{b1_pick}` | W_d Surgery Mode=`{wd_mode}`]",
        flush=True,
    )
    report["part_a_b1_pick"] = b1_pick
    report["part_a_wd_mode"] = wd_mode
    _atomic_json_save(out_p, report)

    # ================ PART B: FORENSIC SPLIT + 2 BREAKTHROUGH OPERATORS + CONDITIONAL HI-SNR + REV ================
    print("\n================ PART B: 2D-vs-3D FORENSIC SPLIT + PRE-TOP-K & W_d SURGERY + REV ================", flush=True)

    # Build exact Phase 23 `S3_3D` (`G=3.0, T=0.0`) on GPU -> take exact `.mean(-1)` for `P27_A1`!
    r_cs_3d = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], [feats["Norm_wGate"], feats["Norm_Wd"]])
    d_uh_3d = within_layer_rg_hermite_residualize_3d_fast(
        u22["P_Door_UniHard"],
        [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]],
        dev,
    )
    s3_3d_p23, st_p23_3d = build_halfspace_sum_door_field([r_cs_3d, d_uh_3d], gamma=3.0, dev=dev, reverse=False)
    a1_exp_s = s3_3d_p23.mean(dim=-1).contiguous()  # EXACT `[40, 256]` per-expert mean of Phase 23 `S3_G30`!
    del s3_3d_p23, r_cs_3d, d_uh_3d
    torch.cuda.empty_cache()

    a2_exp_s, st_a2 = build_exp_halfspace_2d(nr_axes["R_CopySplit"], gamma=3.0, tau=0.0, floor=0.0, reverse=False)
    print(
        f"  [A1 ExactExpMean_S3_3D] mean_s={a1_exp_s.mean().item():.4f} min_s={a1_exp_s.min().item():.4f} max_s={a1_exp_s.max().item():.4f} (3D ref={st_p23_3d['mean_s']})",
        flush=True,
    )
    print(f"  [A2 2D_RCS_Only_G30]    {st_a2}", flush=True)

    # Build Breakthrough Non-Scalar Operators (`B2_PRETOPK` & `B3_WD_SURGERY`)
    wg_b2, st_b2 = build_pretopk_wgate_operator(engine, ops_bundle["pref_S_sym"], ops_bundle["pref_E_out"], alpha=0.75, reverse=False)
    qw_b3, st_b3 = build_downstream_wd_surgery(engine, ops_bundle, mode=wd_mode, alpha=0.65, reverse=False)
    print(f"  [B2 PreTopK_WGate_Proj] {st_b2}", flush=True)
    print(f"  [B3 Polysem_Wd_Surgery] {st_b3}", flush=True)

    report["part_b_operator_stats"] = {
        "A1_mean_min_max": [round(float(a1_exp_s.mean().item()), 4), round(float(a1_exp_s.min().item()), 4), round(float(a1_exp_s.max().item()), 4)],
        "A2": st_a2, "B2": st_b2, "B3": st_b3,
    }

    def _eval_spec(nm: str, sp: P27Spec) -> Dict[str, Any]:
        ts = time.time()
        rows = score_eval_rpad_p27(engine, eval_suite, sp, pad_id=pad_id, check_axioms=True)
        ga = run_zerobleed_glk_arith_p27(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=20, arith_toks=12)
        pad_r = eval_pad2200_p27(engine, pad_item, sp, eos_ids, pad_id)

        def _agg(filt, must_be: int):
            sub = [r for r in rows if filt(r)]
            assert len(sub) == must_be, f"Expected {must_be}, got {len(sub)}"
            return {
                "p": round(sum(r["tgt_seq_p"] for r in sub) / len(sub), 3),
                "m": round(sum(r["seq_margin"] for r in sub) / len(sub), 2),
                "c": f"{sum(r['seq_choice'] for r in sub)}/{len(sub)}",
            }

        by_r = {r["id"]: r for r in rows}
        res = {
            "name": nm, "elapsed_s": round(time.time() - ts, 1),
            "val_triv": _agg(lambda r: r["fold"] == "val" and r["group"] == "trivia", 6),
            "val_core": _agg(lambda r: r["fold"] == "val" and r["group"] == "core", 6),
            "yr_triv": _agg(lambda r: r["regime"] == "year_triv", 2),
            "yr_core": _agg(lambda r: r["regime"] == "year_core", 2),
            "two_hop": _agg(lambda r: r["group"] == "two_hop", 2),
            "eos": _agg(lambda r: r["regime"] == "syntax_eos", 2),
            "triv_ml": _agg(lambda r: r["group"] == "trivia_ml", 5),
            "cn6_logic_m": by_r["CN6_Logic_TaroLast"]["seq_margin"],
            "cd4_fliplang_m": by_r["CD4_FlipLang7"]["seq_margin"],
            "cw2_pyslice_m": by_r["CW2_PySlice"]["seq_margin"],
            "y3_arith1945_m": by_r["Y3_Core_Arith1945"]["seq_margin"],
            "glk20_arith12": ga, "pad2200": pad_r, "rows": rows,
        }
        print(
            f"  [{nm:28s}] {res['elapsed_s']:4.1f}s | ValT={res['val_triv']['p']:.3f}({res['val_triv']['m']:+5.1f},{res['val_triv']['c']}) "
            f"ValC={res['val_core']['p']:.3f}({res['val_core']['m']:+5.1f},{res['val_core']['c']}) "
            f"CN6={res['cn6_logic_m']:+4.1f} CD4={res['cd4_fliplang_m']:+4.1f} CW2={res['cw2_pyslice_m']:+4.1f} "
            f"Y3={res['y3_arith1945_m']:+4.1f} Yr={res['yr_triv']['m']:+4.1f}/{res['yr_core']['m']:+4.1f} "
            f"2H={res['two_hop']['p']:.3f}({res['two_hop']['m']:+4.1f}) EOS={res['eos']['p']:.3f} | "
            f"GLk20={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(tot={ga['total_leak']},d={ga['meta_dodge']},ec={ga['echo_parrot']},r4={ga['max_triv_rep4']:.2f}) "
            f"Ar={ga['arith8_math']}(c={ga['arith8_concise']}) | PAD={pad_r['seq_margin']:+5.2f}(lk={int(pad_r['greedy32_leaked_quito'])},'{pad_r['greedy32_text'][:22]}')",
            flush=True,
        )
        return res

    shootout: Dict[str, Any] = {}
    specs_run: List[Tuple[str, P27Spec, str]] = [
        ("P27_A1_ExactExpMean_S3_3D", make_p27_spec("A1", dev, exp_scale_2d=a1_exp_s), "A1"),
        ("P27_A2_2D_RCS_Only_G30", make_p27_spec("A2", dev, exp_scale_2d=a2_exp_s), "A2"),
        ("P27_B2_PRETOPK_WGATE_PROJ", make_p27_spec("B2", dev, w_gate_mod_gpu=wg_b2), "B2"),
        ("P27_B3_POLYSEMANTIC_WD_SURG", make_p27_spec("B3", dev, q_write_gpu=qw_b3), "B3"),
    ]
    b1_exp_s = None
    if b1_pick is not None:
        b1_exp_s, st_b1 = build_exp_halfspace_2d(nr_axes[b1_pick], gamma=4.5, tau=0.0, floor=0.12, reverse=False)
        report["part_b_operator_stats"]["B1"] = st_b1
        specs_run.insert(2, (f"P27_B1_{b1_pick[:16]}", make_p27_spec("B1", dev, exp_scale_2d=b1_exp_s), "B1"))

    for nm, sp, tag in specs_run:
        shootout[nm] = _eval_spec(nm, sp)

    # Pick Part B leader (lowest `total_leak`, tie-break `ValT_m` while preferring `Ar >= 7/8` & `EOS >= 0.85`)
    def _rank_key(nm: str) -> Tuple[int, float, float]:
        r = shootout[nm]
        ar_ok = int(r["glk20_arith12"]["arith8_math"].split("/")[0])
        eos_p = r["eos"]["p"]
        healthy = 0 if (ar_ok >= 7 and eos_p >= 0.85 and r["glk20_arith12"]["meta_dodge"] <= 3) else 1
        return (healthy, float(r["glk20_arith12"]["total_leak"]), float(r["val_triv"]["m"]))

    leader_nm = min(list(shootout.keys()), key=_rank_key)
    leader_tag = next(tag for nm, _, tag in specs_run if nm == leader_nm)
    leader_sp = next(sp for nm, sp, _ in specs_run if nm == leader_nm)

    # Run closed-loop 40-layer active L2 audit on the winner + Mandatory Exact Bit-Symmetric Reverse Control!
    tr_t_pids = [p["p_ids"] for p in tr_probes if p["group"].startswith("triv")]
    tr_c_pids = [p["p_ids"] for p in tr_probes if not p["group"].startswith("triv")]
    lw_cl = measure_layerwise_active_l2_cl_p27(engine, tr_t_pids, tr_c_pids, leader_sp, pad_id)
    print(
        f"  [40L CLOSED-LOOP Active `{leader_nm}`] T(e/m/l/min/max)={lw_cl['T_early']:.3f}/{lw_cl['T_mid']:.3f}/{lw_cl['T_late']:.3f}/{lw_cl['T_min']:.3f}/{lw_cl['T_max']:.3f} cosT={lw_cl['cos_T']:.3f} | "
        f"C(e/m/l)={lw_cl['C_early']:.3f}/{lw_cl['C_mid']:.3f}/{lw_cl['C_late']:.3f} cosC={lw_cl['cos_C']:.3f}",
        flush=True,
    )
    report["part_b_leader"] = leader_nm
    report["part_b_layerwise_cl"] = lw_cl

    # Build exact bit-symmetric reverse of the leader
    if leader_tag == "A1":
        r_cs_3d = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], [feats["Norm_wGate"], feats["Norm_Wd"]])
        d_uh_3d = within_layer_rg_hermite_residualize_3d_fast(u22["P_Door_UniHard"], [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]], dev)
        s3_rev, _ = build_halfspace_sum_door_field([r_cs_3d, d_uh_3d], gamma=3.0, dev=dev, reverse=True)
        rev_sp = make_p27_spec("REV", dev, exp_scale_2d=s3_rev.mean(dim=-1).contiguous())
        del s3_rev, r_cs_3d, d_uh_3d
    elif leader_tag == "A2":
        rev_s, _ = build_exp_halfspace_2d(nr_axes["R_CopySplit"], gamma=3.0, tau=0.0, floor=0.0, reverse=True)
        rev_sp = make_p27_spec("REV", dev, exp_scale_2d=rev_s)
    elif leader_tag == "B1" and b1_pick is not None:
        rev_s, _ = build_exp_halfspace_2d(nr_axes[b1_pick], gamma=4.5, tau=0.0, floor=0.12, reverse=True)
        rev_sp = make_p27_spec("REV", dev, exp_scale_2d=rev_s)
    elif leader_tag == "B2":
        wg_rev, _ = build_pretopk_wgate_operator(engine, ops_bundle["pref_S_sym"], ops_bundle["pref_E_out"], alpha=0.75, reverse=True)
        rev_sp = make_p27_spec("REV", dev, w_gate_mod_gpu=wg_rev)
    else:
        qw_rev, _ = build_downstream_wd_surgery(engine, ops_bundle, mode=wd_mode, alpha=0.65, reverse=True)
        rev_sp = make_p27_spec("REV", dev, q_write_gpu=qw_rev)

    shootout[f"P27_REV_{leader_tag}"] = _eval_spec(f"P27_REV_{leader_tag}", rev_sp)
    report["part_b_shootout"] = shootout
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 27 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
