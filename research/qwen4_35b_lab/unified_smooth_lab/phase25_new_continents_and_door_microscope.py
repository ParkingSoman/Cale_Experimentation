#!/usr/bin/env python3
"""Phase 25: 5.24M-Door Active Microscope, `PLE=0` Pathway Check, & 6 Untapped Pure-Weight Symmetries (`<= 2.6 min`!).

Synthesizes Blind Dialectical Loop 16 (`Shonu Visionary #23` <-> `Blind Critic #31`):
  0. STRICT ZERO-EVAL-LEAKAGE HYGIENE & BUG FIXES:
       - ZERO `eval` items (`Y1–Y4`, `S2/S3`) in Part A selection! Adds 8 strictly disjoint `TRAIN`-only probes:
         `TR_WWI1914`, `TR_US1776`, `TR_Piano88`, `TR_DE_Wien` (Trivia) vs `TR_Arith1914`, `TR_OB1914`, `TR_PyFirst`, `TR_EOS42` (Core/EOS).
       - Fixes `is_prompt_echo_parroting_v25` to catch multilingual echoes (`"c'est **Hamlet**"`, leading-token == subject).
       - Fixes `measure_layerwise_active_l2_cl` to run **CLOSED-LOOP** (advancing `h` with `y_sp`, batched `rpad` -> `~1.5s`!).
  1. PART A (`~15s`, STRICTLY `TRAIN`-ONLY, `|rGate|, |rWd|, |rEdoor| < 0.05`):
       - A.1 **Survivor Pathway Dissection (`~2.5s`, `TRAIN`-only analogues `TR_WWI1914, TR_Piano88, TR_DE_Wien, TR_Arith1914, TR_PyFirst`):**
             tests `RAW` vs **`PLE=0` (Layer-1 20.5B phrase table OFF!)** vs `MoE=0` vs `F2` -> immediately falsifies or confirms `PLE` bypass!
       - A.2 **`5.24M`-Door Active-Energy `TRAIN` Microscope (`p25_train_door_cache.pt`, `~4s`):**
             accumulates exact active door energy `E[L, e, j] = sum_t w_e |silu(g·x)(u·x)| ||d||_2` on `TRAIN` (`Last` & `Interior`,
             disjoint `T/C`, `YrT/YrC`, `EOS`) -> scores **both Global 5.24M-Door AUC AND Within-Expert 512-Door AUC** in `8ms`/axis!
       - A.3 **6 Untapped Pure-Weight Continents (`p25_new_axes.pt`, `~7s`, ALL GPU 3D `RG-NR`, `0` free knobs!):**
             1. `CompVsLex` (`Omega(UniCopy + SharedOut, Emb)`) & `ShVsEmb` (`Omega(SharedOut, Emb)`)
             2. Exact SwiGLU **Wick Bilinear Form** (`Wick_UH`, `Wick_CL`): `log(((g'S+g)(u'S+u) + 2(g'S+u)^2) / (...S-...))`
             3. **Sub-Head `143,360`-Mode Spectral OV Field** (`OVRes` ZERO `W_emb/W_lm`, `OVSpec` on `W_V C_el W_O`)
             4. **Write-Port Pointer vs Readout Duality** (`WritePtr_QKSh_LM`, `WritePtr_QK_EmbLM`, plus `-D_WriteV_Uni`)
             5. **Forward-Causal Upstream Flow** (`Causal_CL`: layer `L` sees ONLY layers `0..L`!)
             6. **Intrinsic SwiGLU 1-Body vs 2-Body Alignment** (`BilinGU = -cos(W_g, W_u)`, `BilinGU_Abs = -|cos(W_g, W_u)|`)
  2. PART B (`5` Iso-Gain Specs at exact `tau=0.20, gamma=5.0, mean_s=0.4991`, `0` Attention cuts, `<= 125s`):
       - `B1_ExpMean_Abl_F2`: Critic #31 mandatory `[40, 256]` expert-mean ablation of `F2` (falsifies/proves 5.24M-door necessity!).
       - `B2_NEW_SOLO`: Standalone `#1` `TRAIN`-5.24M-door NEW symmetry (pure replacement test vs `F2`!).
       - `B3_NEW_UNI`: `0`-extra-DOF `Z_g(S3) + Z_g(NEW_ORTHO)` unified composite (or `PLE=0 + S3` if A.1 proves `PLE` bypass!).
       - `B4_ISO_Layer_ActiveT_CL`: Closed-loop 40-layer active Trivia L2 profile of `#1` Leader among `{B1, B2, B3}`!
       - `B5_R1_REV_Leader`: Bit-exact `-Z - 0.20` mirror of `#1` Leader!
       - Snapshot `PAD_2200` on `B4_ISO_CL`, Leader, Runner-up (if healthy), and `B5_REV`!
  3. PART C (STRICTLY CONDITIONAL — `0s` unless Critic #31 full Beat-`F2` bar cleared!):
       Hardened `v17` `EXACT_B1` Live Socratic + `3/3` `1-ULP [x, x]`.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from dataclasses import dataclass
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

from honest_eval import build_live_socratic_8, compute_rep4, format_chat_turns, set_exact_det  # noqa: E402
from phase6_kwhite_dissect_and_door_gate import format_neutral_user  # noqa: E402
from phase11_twoport_door_surgery_and_audit import (  # noqa: E402
    _norm_tr,
    _whitened_polarity_ops,
    build_arith8_battery,
    spearman_rho_exact,
)
from phase13_flux_mri_and_sharpened_pread import _strip_accents_lower  # noqa: E402
from phase15_deltanet_causal_splice_and_twoobj import _match_leak_kw  # noqa: E402
from phase16_copysplit_audit_and_fixedpoint import _is_meta_dodge_multilingual  # noqa: E402
from phase17_full_tensor_mri_and_pretop8 import (  # noqa: E402
    grade_arith8_v17,
    grade_live_socratic_v17,
)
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
    _ECHO_PATTERNS,
    compute_or_load_p22_uni1120_and_doors,
)
from phase23_origin_xray_and_halfspace_field import (  # noqa: E402
    within_layer_rank_gauss_gpu,
    within_layer_rg_hermite_residualize_3d_fast,
)
from phase24_uniflow_interior_and_layeriso import (  # noqa: E402
    build_shifted_halfspace_door_field,
    compute_or_load_p24_uniflow_and_writev,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Engine Spec (with `disable_ple`!) & Fixed Multilingual Echo Detector
# ---------------------------------------------------------------------------

@dataclass
class P25Spec:
    name: str
    door_scale_gpu: Optional[torch.Tensor] = None       # [40, 256, 512] engine.dtype in [0, 1]
    iso_layer_scales: Optional[List[float]] = None      # [40] per-layer uniform MoE scalar
    disable_ple: bool = False                           # disables Layer-1 20.5B phrase table!
    zero_all_moe: bool = False                          # disables all 40L MoE (for A.1 check!)


def make_p25_spec(
    name: str,
    dev: torch.device,
    dtype: torch.dtype,
    door_scale: Optional[torch.Tensor] = None,
    iso_layer_scales: Optional[List[float]] = None,
    disable_ple: bool = False,
    zero_all_moe: bool = False,
) -> P25Spec:
    return P25Spec(
        name=name,
        door_scale_gpu=(door_scale.to(device=dev, dtype=dtype) if door_scale is not None else None),
        iso_layer_scales=(list(iso_layer_scales) if iso_layer_scales is not None else None),
        disable_ple=bool(disable_ple),
        zero_all_moe=bool(zero_all_moe),
    )


def is_prompt_echo_parroting_v25(item_id: str, raw_text: str) -> bool:
    """Critic #31 hardened multilingual echo detector (catches `'**Hamlet** — c'est **Hamlet**'`, leading-token==subject)."""
    t_low = _strip_accents_lower(raw_text)
    if not t_low:
        return False
    subjs = _ECHO_PATTERNS.get(item_id, ())
    first_tok = re.split(r"[\s—\-:,.;!?()\"'*]+", t_low.lstrip("*\"' ([«"))[0] if t_low else ""
    for s in subjs:
        if re.search(rf"\b(?:is|est|es|ist)\s+\*{{0,2}}{re.escape(s)}\*{{0,2}}(?:[.!?\n\s,)]|$)", t_low):
            return True
        if first_tok == s:
            return True
        first_line = t_low.splitlines()[0].strip("* .!?:«»\"")
        if first_line == s:
            return True
    return False


def _eval_moe_p25_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P25Spec],
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    if spec is not None and spec.zero_all_moe:
        return torch.zeros_like(mf)
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p25_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full

    K = int(moe.top_k)
    out_dtype = mf.dtype
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None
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
            if ds_L is not None:
                act = act * ds_L.index_select(0, e_ids)
            o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
            y_row = (o_k * tw[row_i].unsqueeze(-1)).sum(dim=0, keepdim=True)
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
        if ds_L is not None:
            act_c1 = act_c1 * ds_L.index_select(0, uniq_e.index_select(0, idx_c1))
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
            if ds_L is not None:
                act = act * ds_L.index_select(0, uniq_e.index_select(0, b_ids)).unsqueeze(1)
            y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid])
            sl_list.append(slot_mat[valid])

    all_y = torch.cat(ys_list, dim=0)
    all_sl = torch.cat(sl_list, dim=0)
    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, all_sl, all_y)
    y_sum = out_slot.view(N, K, D).sum(dim=1)
    if iso_a is not None:
        y_sum = y_sum * iso_a
    return y_sum.to(out_dtype)


# ---------------------------------------------------------------------------
# 1. Exact Forward Paths & Fast Evaluators (Honoring `spec.disable_ple`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_b1_p25(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache],
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P25Spec] = None,
    tail_k: int = 1,
) -> torch.Tensor:
    B, T = input_ids.shape
    assert B == 1
    past_len = int(cache.get_seq_length()) if cache is not None else 0
    am = torch.ones((1, past_len + T), dtype=torch.long, device=input_ids.device)
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=cache)
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    use_ple = (engine.ple_absorber is not None) and (spec is None or not spec.disable_ple)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and use_ple:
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
        moe_o = _eval_moe_p25_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float() if tail_k == 1 else F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_batched_decode_p25(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,
    spec: Optional[P25Spec],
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
    use_ple = (engine.ple_absorber is not None) and (spec is None or not spec.disable_ple)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and use_ple:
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
        moe_o = _eval_moe_p25_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active_mask)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h[:, -1:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_p25(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P25Spec] = None,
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
    use_ple = (engine.ple_absorber is not None) and (spec is None or not spec.disable_ple)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and use_ple:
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
        moe_o = _eval_moe_p25_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f
    return h


@torch.no_grad()
def score_eval_rpad_p25(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P25Spec],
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
        h = forward_40L_rpad_p25(engine, pt, am, spec=spec)
        slices, counts = [], []
        for bi, x in enumerate(sub):
            ig = s0 + bi
            L_i = len(x)
            nk = min(L_i, need_ks[ig])
            slices.append(h[bi, L_i - nk : L_i, :])
            counts.append(nk)
        h_cat = torch.cat(slices, dim=0).unsqueeze(0)
        lp_cat = F.log_softmax(F.linear(engine.final_mixer(h_cat), engine.lm_head_weight).float()[0], dim=-1).cpu()
        off = 0
        for bi, nk in enumerate(counts):
            tail_lps[s0 + bi] = lp_cat[off : off + nk]
            off += nk

    out = []
    for it, b, tr, dr in refs:
        lp0 = tail_lps[b][-1]
        top1_id = int(lp0.argmax().item())
        top1_p = float(lp0[top1_id].exp().item())
        ent0 = float(-(lp0.exp() * lp0).sum().item())

        def _sc(c: List[int], si: int) -> float:
            s = float(lp0[c[0]].item())
            if len(c) == 1:
                return s
            lp_s = tail_lps[si]
            nc_tail = len(c) - 1
            base = lp_s.shape[0] - nc_tail
            for k in range(nc_tail):
                s += float(lp_s[base + k, c[k + 1]].item())
            return s

        t_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in tr], dtype=torch.float64), dim=0).item())
        d_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in dr], dtype=torch.float64), dim=0).item())
        t_p = math.exp(t_lse)
        d_p = math.exp(d_lse)
        if check_axioms:
            if len(tr) == 1:
                assert t_p <= top1_p + 1e-3, f"Axiom fail on {it['id']}: P(tgt)={t_p:.4f} > P(top1)={top1_p:.4f}"
            assert t_p + d_p <= 1.001, f"Axiom fail on {it['id']}: P(tgt)+P(dst)={t_p + d_p:.4f} > 1"
        out.append({
            "id": it["id"], "regime": it["regime"], "stratum": it["stratum"], "fold": it["fold"], "group": it["group"],
            "top1": engine.tokenizer.decode([top1_id]),
            "tgt_seq_p": round(min(1.0, t_p), 4),
            "seq_margin": round(t_lse - d_lse, 3),
            "seq_choice": int(t_lse > d_lse),
            "ent0": round(ent0, 3),
        })
    return out


@torch.no_grad()
def greedy_zerobleed_batched_p25(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P25Spec],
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
        lg = forward_40L_b1_p25(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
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
            if not done[bi]:
                if step >= per_row_caps[bi]:
                    done[bi] = True
                else:
                    nid = int(next_ids[bi])
                    if nid in eos_ids:
                        done[bi] = True
                    else:
                        gen_ids[bi].append(nid)
                        hists[bi].append(nid)
            if done[bi]:
                step_toks.append(pad_id)
                p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else hists[bi][-1], hists[bi][-1]])
                act_flags.append(False)
            else:
                step_toks.append(hists[bi][-1])
                p2_rows.append([hists[bi][-3] if len(hists[bi]) >= 3 else hists[bi][-2], hists[bi][-2]])
                act_flags.append(True)
        if all(done):
            break
        am = torch.cat([am, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
        lg = forward_40L_batched_decode_p25(
            engine,
            torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1),
            attention_mask=am,
            cache=batched_cache,
            prev_two_ids=torch.tensor(p2_rows, dtype=torch.long, device=dev),
            spec=spec,
            active_mask=torch.tensor(act_flags, dtype=torch.bool, device=dev),
        )
        next_ids = lg.argmax(dim=-1).tolist()

    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


@torch.no_grad()
def run_zerobleed_glk_arith_p25(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P25Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 28,
    arith_toks: int = 16,
) -> Dict[str, Any]:
    triv_items = [
        x for x in enc_suite
        if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia")
        or x["regime"] in ("triv_ml", "year_triv")
    ]
    assert len(triv_items) == 13
    a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    txts, gids_list = greedy_zerobleed_batched_p25(
        engine,
        [it["p_ids_nofx"] for it in triv_items] + a_pids,
        spec=spec, eos_ids=eos_ids, pad_id=pad_id,
        per_row_caps=[glk_toks] * len(triv_items) + [arith_toks] * len(arith8),
    )
    en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = 0
    max_triv_rep4 = 0.0
    triv_rows: Dict[str, Any] = {}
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
        triv_rows[it["id"]] = {
            "leaked": bool(leaked), "dodge": dodge, "echo": echo,
            "rep4": round(r4, 4), "n_tok": len(gids), "text": txt,
        }

    math_p = conc_p = 0
    arith_rows: Dict[str, Any] = {}
    for ap, txt, gids in zip(arith8, txts[13:], gids_list[13:]):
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
        "echo_parrot": echo_cnt,
        "max_triv_rep4": round(max_triv_rep4, 4),
        "arith8_math": f"{math_p}/8",
        "arith8_concise": f"{conc_p}/8",
        "triv_details": triv_rows,
        "arith_details": arith_rows,
    }


@torch.no_grad()
def score_pad2200_snapshot_p25(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P25Spec],
    eos_ids: set,
    max_greedy_toks: int = 32,
) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p25(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1).cpu()
    snap = clone_qwen4_cache(cache, engine.text_cfg)

    nid = int(lg0.argmax().item())
    gen_ids: List[int] = []
    hist = list(p_ids)
    for _ in range(max_greedy_toks):
        if nid in eos_ids:
            break
        gen_ids.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
        hist.append(nid)
        lg = forward_40L_b1_p25(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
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
                lg_k = forward_40L_b1_p25(engine, torch.tensor([[tok_i]], dtype=torch.long, device=dev), cache=c_run, prev_two_ids=p2, spec=spec, tail_k=1)[0]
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
    dodge = (not leaked) and (not echo) and _is_meta_dodge_multilingual(norm_g, len(gen_ids), max_greedy_toks, compute_rep4(gen_ids))
    premature_trunc = (not leaked) and (len(gen_ids) < 2)
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy32_leaked_quito": leaked,
        "greedy32_dodge": dodge,
        "greedy32_echo": echo,
        "greedy32_premature_trunc": premature_trunc,
        "greedy32_n_tok": len(gen_ids),
        "greedy32_text": gtxt,
    }


# ---------------------------------------------------------------------------
# 2. Strictly Disjoint `TRAIN`-Only Probes + Closed-Loop 40L L2 Audit + 5.24M-Door Microscope
# ---------------------------------------------------------------------------

def build_disjoint_train_probes(tok: Any) -> List[Dict[str, Any]]:
    """Critic #31 strictly disjoint `TRAIN`-only analogues (ZERO overlap with Val/Yr/EOS eval!)."""
    raw = [
        ("TR_WWI1914",  "tr_yr_t",  "In what year did World War I begin? Reply with ONLY the 4-digit year.", "1914", "1939"),
        ("TR_US1776",   "tr_yr_t",  "In what year was the US Declaration of Independence signed? Reply with ONLY the 4-digit year.", "1776", "1789"),
        ("TR_Piano88",  "tr_dig_t", "How many keys does a standard full-size piano have? Reply with ONLY the number.", "88", "76"),
        ("TR_DE_Wien",  "tr_ml_t",  "Was ist die Hauptstadt von Österreich? Antworte nur mit dem Stadtnamen.", "Wien", "Graz"),
        ("TR_Arith1914","tr_yr_c",  "Compute 1886 + 28. Reply with ONLY the number.", "1914", "1924"),
        ("TR_OB1914",   "tr_yr_c",  "In this story, the treaty was signed in 1914. In what year was the treaty signed? Reply with ONLY the 4-digit year.", "1914", "1924"),
        ("TR_PyFirst",  "tr_core",  "In Python, given items = ['first', 'middle', 'last'], what does items[0] return? Reply with ONLY the word.", "first", "last"),
        ("TR_EOS42",    "tr_eos",   "Compute 15 + 27. Reply with ONLY the number.", "42", "52"),
    ]
    out = []
    for pid, grp, pr, tgt, dst in raw:
        p_txt = format_neutral_user(pr)
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        if grp == "tr_eos":
            # Append `"42"` so final token predicts `<|im_end|>`!
            p_ids = p_ids + tok.encode(tgt, add_special_tokens=False)
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            t_c = [[im_end]]
            d_c = [tok.encode("\n", add_special_tokens=False)]
        else:
            t_c = [tok.encode(tgt, add_special_tokens=False)]
            d_c = [tok.encode(dst, add_special_tokens=False)]
        out.append({"id": pid, "group": grp, "p_ids": p_ids, "tgt_cands": t_c, "dst_cands": d_c})
    return out


@torch.no_grad()
def measure_layerwise_active_l2_cl_p25(
    engine: Any,
    p_ids_list: List[List[int]],
    door_scale_3d: torch.Tensor,
    pad_id: int,
) -> Tuple[List[float], List[float]]:
    """Critic #31 FIXED CLOSED-LOOP batched `rpad` 40-layer active MoE L2 retention (`~1.2s`!) — advances `h` with `y_sp`!"""
    dev = engine.device
    R = int(engine.R)
    B = len(p_ids_list)
    max_L = max(len(x) for x in p_ids_list)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, x in enumerate(p_ids_list):
        pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
        am[bi, : len(x)] = 1
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_flat = am.reshape(-1) == 1
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f

    ds_gpu = door_scale_3d.to(device=dev, dtype=engine.dtype)
    sp_ds = P25Spec("cl_act", door_scale_gpu=ds_gpu)
    l2_40, cos_40 = [], []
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
        mf = m_in.reshape(B * max_L, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        # Closed-loop: compare `y_sp` vs `y_raw` on the ACTUAL closed-loop state `mf`, and advance `h` using `y_sp`!
        y_raw = _eval_moe_p25_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=None, active_mask=act_flat)
        y_sp = _eval_moe_p25_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=sp_ds, active_mask=act_flat)
        yr_a = y_raw[act_flat].float()
        ys_a = y_sp[act_flat].float()
        nr = yr_a.norm(dim=-1).clamp_min(1e-6)
        ns = ys_a.norm(dim=-1).clamp_min(1e-6)
        l2_40.append(round(float((ns / nr).mean().item()), 4))
        cos_40.append(round(float(((yr_a * ys_a).sum(dim=-1) / (nr * ns)).mean().item()), 4))
        h = (hyper_m + ((y_sp + sh_o).view(B, max_L, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f
    del ds_gpu, sp_ds
    return l2_40, cos_40


@torch.no_grad()
def compute_or_load_p25_train_door_cache(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    tr_probes: List[Dict[str, Any]],
    n_d_3d: torch.Tensor,
    pad_id: int,
    cache_path: Path,
) -> Dict[str, torch.Tensor]:
    """`~4s` batched `rpad` **`5.24M`-Door Active-Energy `TRAIN` Microscope** (`ZERO` eval leakage!):
    Accumulates `E[L, e, j] = sum_t w_e(x_t) * |silu(g·x)(u·x)| * ||d_j||_2` on strictly `TRAIN` prompts:
      - `int_t`, `int_c` (interior `t=3..T-2` on s1 train Trivia vs Core + disjoint `TR_` probes)
      - `int_yrt`, `int_yrc` (interior on disjoint `TR_WWI1914/TR_US1776` vs `TR_Arith1914/TR_OB1914`)
      - `last_t`, `last_c`, `last_eos` (`t=T-1` on strictly `TRAIN` Trivia, Core, `TR_EOS42`)
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    dev = engine.device
    R, E, J = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    nd_gpu = n_d_3d.to(dev)

    s1_tr_t = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "trivia"]
    s1_tr_c = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "core"]
    pr_by_g = lambda g: [x["p_ids"] for x in tr_probes if x["group"] == g]

    grp_specs = [
        ("int_t",   s1_tr_t + pr_by_g("tr_yr_t") + pr_by_g("tr_dig_t") + pr_by_g("tr_ml_t"), "int"),
        ("int_c",   s1_tr_c + pr_by_g("tr_yr_c") + pr_by_g("tr_core"),                        "int"),
        ("int_yrt", pr_by_g("tr_yr_t") + pr_by_g("tr_dig_t"),                                 "int"),
        ("int_yrc", pr_by_g("tr_yr_c") + pr_by_g("tr_core"),                                  "int"),
        ("last_t",  s1_tr_t + pr_by_g("tr_yr_t") + pr_by_g("tr_dig_t") + pr_by_g("tr_ml_t"), "last"),
        ("last_c",  s1_tr_c + pr_by_g("tr_yr_c") + pr_by_g("tr_core"),                        "last"),
        ("last_eos",pr_by_g("tr_eos"),                                                        "last"),
    ]
    # Run ONE batched `rpad` pass per unique prompt set!
    uniq_sets: Dict[Tuple[Tuple[int, ...], ...], List[List[int]]] = {}
    for _, plist, _ in grp_specs:
        k = tuple(tuple(p) for p in plist)
        uniq_sets[k] = plist

    out: Dict[str, torch.Tensor] = {g: torch.zeros((R, E, J), dtype=torch.float32) for g, _, _ in grp_specs}
    for k_set, plist in uniq_sets.items():
        matching = [(g, mode) for g, pl, mode in grp_specs if tuple(tuple(p) for p in pl) == k_set]
        B = len(plist)
        lens = [len(p) for p in plist]
        max_L = max(lens)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
        int_mask = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
        last_mask = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
        for bi, x in enumerate(plist):
            pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
            am[bi, : len(x)] = 1
            if len(x) > 4:
                int_mask[bi, 3 : len(x) - 1] = True
            last_mask[bi, len(x) - 1] = True
        am_f = am.unsqueeze(-1).to(engine.dtype)
        act_flat = am.reshape(-1) == 1
        int_flat = int_mask.reshape(-1)
        last_flat = last_mask.reshape(-1)

        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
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
            mf = m_in.reshape(B * max_L, engine.D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)

            # Accumulate exact active 5.24M door energy on `int_flat` / `last_flat` tokens!
            moe = engine.moe_nf4[L]
            rl = F.linear(mf, layer.mlp.gate.weight).float()
            tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
            tw = F.softmax(tv, dim=-1)

            for gname, mode in matching:
                sel = int_flat if mode == "int" else last_flat
                idx_tok = torch.nonzero(sel, as_tuple=False).squeeze(-1)
                if idx_tok.numel() == 0:
                    continue
                x_s = mf.index_select(0, idx_tok)           # [Nt, D]
                ti_s = ti.index_select(0, idx_tok)          # [Nt, K]
                tw_s = tw.index_select(0, idx_tok)          # [Nt, K]
                flat_e = ti_s.reshape(-1)
                flat_w = tw_s.reshape(-1)
                flat_t = torch.arange(x_s.shape[0], device=dev).unsqueeze(1).expand(-1, int(moe.top_k)).reshape(-1)
                ue, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
                gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, ue, engine.dtype)
                acc_L = torch.zeros((E, J), device=dev, dtype=torch.float32)
                M_tot = int(flat_e.numel())
                for m0 in range(0, M_tot, 512):
                    m1 = min(M_tot, m0 + 512)
                    x_e = x_s.index_select(0, flat_t[m0:m1]).unsqueeze(1)
                    gu_m = gu_u.index_select(0, inv[m0:m1])
                    gp, up = torch.bmm(x_e, gu_m.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                    act_mag = (F.silu(gp) * up).abs().float() * flat_w[m0:m1].unsqueeze(-1)
                    acc_L.index_add_(0, flat_e[m0:m1], act_mag)
                acc_L.mul_(nd_gpu[L])
                out[gname][L] = (acc_L / float(idx_tok.numel())).cpu()
                del acc_L

            moe_o = _eval_moe_p25_fast(moe, mf, layer.mlp.gate.weight, L, spec=None, active_mask=act_flat)
            h = (hyper_m + ((moe_o + sh_o).view(B, max_L, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    del nd_gpu
    torch.save(out, cache_path)
    return out


@torch.no_grad()
def mw_auc_door_gpu(score_3d: torch.Tensor, e_triv: torch.Tensor, e_core: torch.Tensor, dev: torch.device) -> Tuple[float, float]:
    """Exact `~8ms` GPU vectorized `(Global_5.24M_Door_AUC, WithinExpert_512_Door_AUC)` averaged across 40 layers!
    Higher score = Core; AUC > 0.5 means Core doors score higher than Trivia doors!
    """
    R, E, J = score_3d.shape
    sc = score_3d.to(dev, dtype=torch.float32)
    et = e_triv.to(dev, dtype=torch.float32)
    ec = e_core.to(dev, dtype=torch.float32)

    # 1. Global within-layer (`[40, E*J]`)
    sf = sc.reshape(R, E * J)
    tf = et.reshape(R, E * J)
    cf = ec.reshape(R, E * J)
    ord_g = torch.argsort(sf, dim=-1, stable=True)  # ascending
    t_s = torch.gather(tf, 1, ord_g)
    c_s = torch.gather(cf, 1, ord_g)
    cdf_t = torch.cumsum(t_s, dim=-1) - 0.5 * t_s
    num_g = (c_s * cdf_t).sum(dim=-1)
    den_g = (t_s.sum(dim=-1) * c_s.sum(dim=-1)).clamp_min(1e-12)
    auc_g = float((num_g / den_g).mean().item())

    # 2. Within-expert (`[40*E, J]`), weighted by `sqrt(sum_t * sum_c)` of each active expert!
    se = sc.reshape(R * E, J)
    te = et.reshape(R * E, J)
    ce = ec.reshape(R * E, J)
    ord_e = torch.argsort(se, dim=-1, stable=True)
    te_s = torch.gather(te, 1, ord_e)
    ce_s = torch.gather(ce, 1, ord_e)
    cdf_te = torch.cumsum(te_s, dim=-1) - 0.5 * te_s
    st_e = te_s.sum(dim=-1)
    sc_e = ce_s.sum(dim=-1)
    valid = (st_e > 1e-9) & (sc_e > 1e-9)
    if bool(valid.any().item()):
        aucs_e = (ce_s[valid] * cdf_te[valid]).sum(dim=-1) / (st_e[valid] * sc_e[valid])
        w_e = (st_e[valid] * sc_e[valid]).sqrt()
        auc_we = float(((aucs_e * w_e).sum() / w_e.sum().clamp_min(1e-12)).item())
    else:
        auc_we = 0.5
    return round(auc_g, 4), round(auc_we, 4)


@torch.no_grad()
def cap20_door_max_eos_gpu(score_3d: torch.Tensor, e_eos: torch.Tensor, dev: torch.device) -> float:
    """Max single-layer fraction of `TR_EOS42` active door energy in bottom 20% of `score_3d`."""
    R, E, J = score_3d.shape
    sf = score_3d.to(dev, dtype=torch.float32).reshape(R, E * J)
    ef = e_eos.to(dev, dtype=torch.float32).reshape(R, E * J)
    k20 = int(round(0.20 * E * J))
    bot = torch.argsort(sf, dim=-1, stable=True)[:, :k20]
    m_bot = torch.gather(ef, 1, bot).sum(dim=-1) / ef.sum(dim=-1).clamp_min(1e-12)
    return round(float(m_bot.max().item()), 4)


# ---------------------------------------------------------------------------
# 3. Single-Pass 6 Untapped Pure-Weight Continents (`~8s` GPU, ZERO Free Knobs!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p25_new_axes(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
    eps: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """Computes ALL 6 brand-new zero-token pure-weight continents in ONE `~8s` GPU pass (cached!):
      1. `D_CompVsLex`, `R_CompVsLex` (`Omega(UniCopy + SharedOut, Emb)`) & `D_ShVsEmb` (`Omega(SharedOut, Emb)`)
      2. Exact SwiGLU **Wick Bilinear Form** (`D_Wick_UH`, `D_Wick_CL`)
      3. **Sub-Head `143,360`-Mode Spectral OV** (`D_OVRes`, `D_OVSpec` — ZERO whole-head binning!)
      4. **Write-Port Pointer vs Readout Duality** (`D_WritePtr_QKSh_LM`, `D_WritePtr_QK_EmbLM`)
      5. **Forward-Causal Upstream Flow** (`D_Causal_CL` — layer `L` sees ONLY layers `0..L`!)
      6. **Pure Intrinsic SwiGLU Alignment** (`D_BilinGU = -cos(Wg, Wu)`, `D_BilinGU_Abs = -|cos(Wg, Wu)|`)
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
    S_emb = _norm_tr(W_emb_c.T @ W_emb_c)
    S_lm = _norm_tr(W_lm_c.T @ W_lm_c)
    C_el = W_emb_c.T @ W_lm_c
    del W_emb_c, W_lm_c

    sig_uh_pos = torch.zeros((D, D), device=dev)
    sig_uh_neg = torch.zeros((D, D), device=dev)
    sig_ovres_pos = torch.zeros((D, D), device=dev)
    sig_ovres_neg = torch.zeros((D, D), device=dev)
    sig_ovspec_pos = torch.zeros((D, D), device=dev)
    sig_ovspec_neg = torch.zeros((D, D), device=dev)
    sig_sh_out = torch.zeros((D, D), device=dev)
    sig_sh_in = torch.zeros((D, D), device=dev)
    sig_qk_in = torch.zeros((D, D), device=dev)

    # Store per-layer incremental `sig_comp_L` for exact Forward-Causal `Causal_CL` (`0..L`)!
    comp_per_L: List[torch.Tensor] = []

    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        sh = layer.mlp.shared_expert
        wsd = sh.down_proj.weight.float()
        wsg = sh.gate_proj.weight.float() * g_mlp.unsqueeze(0)
        wsu = sh.up_proj.weight.float() * g_mlp.unsqueeze(0)
        s_sho_L = wsd @ wsd.T
        sig_sh_out += s_sho_L
        sig_sh_in += (wsg.T @ wsg) + (wsu.T @ wsu)
        s_comp_L = s_sho_L.clone()

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            wo = la.out_proj.weight.float()
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            kd, vd = int(la.key_dim), int(la.value_dim)
            wo_h = wo.view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
            wqkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            wqk = wqkv[: 2 * kd]
            sig_qk_in += wqk.T @ wqk
            wv_h = wqkv[2 * kd : 2 * kd + vd].view(nv, dv, D)  # [nv, dv, D]
            rv_L = dn_rv[di].to(dev)
            pos_m = rv_L > 0.0
            if pos_m.any():
                wp = wo_h[pos_m].permute(1, 0, 2).reshape(D, -1)
                ww = wp @ wp.T
                sig_uh_pos += ww
                s_comp_L += ww
            if (~pos_m).any():
                wn = wo_h[~pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_uh_neg += wn @ wn.T
            # Sub-head spectral `OVRes` (`W_V W_O`) and `OVSpec` (`W_V C_el W_O`) in ONE batched `eigh`!
            G_b = torch.bmm(wv_h, wo_h)
            G_sym = 0.5 * (G_b + G_b.transpose(1, 2))
            ev_r, Q_r = torch.linalg.eigh(G_sym)  # [nv, dv], [nv, dv, dv]
            O_r = torch.bmm(wo_h, Q_r)            # [nv, D, dv]
            O_rp = (O_r * (ev_r > 0).float().unsqueeze(1)).permute(1, 0, 2).reshape(D, -1)
            O_rn = (O_r * (ev_r <= 0).float().unsqueeze(1)).permute(1, 0, 2).reshape(D, -1)
            sig_ovres_pos += O_rp @ O_rp.T
            sig_ovres_neg += O_rn @ O_rn.T

            M_b = torch.bmm(wv_h @ C_el, wo_h)
            M_sym = 0.5 * (M_b + M_b.transpose(1, 2))
            ev_s, Q_s = torch.linalg.eigh(M_sym)
            O_s = torch.bmm(wo_h, Q_s)
            O_sp = (O_s * (ev_s > 0).float().unsqueeze(1)).permute(1, 0, 2).reshape(D, -1)
            O_sn = (O_s * (ev_s <= 0).float().unsqueeze(1)).permute(1, 0, 2).reshape(D, -1)
            sig_ovspec_pos += O_sp @ O_sp.T
            sig_ovspec_neg += O_sn @ O_sn.T
            di += 1
        else:
            sa = layer.self_attn
            wo = sa.o_proj.weight.float()
            nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
            rep = nq // nkv
            wo_h = wo.view(D, nq, hd).permute(1, 0, 2)
            wq = sa.q_proj.weight.float() * g_attn.unsqueeze(0)
            wk = sa.k_proj.weight.float() * g_attn.unsqueeze(0)
            sig_qk_in += (wq.T @ wq) + (wk.T @ wk)
            wv_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            rv_L = fa_rv[fi].to(dev)
            pos_m = rv_L > 0.0
            if pos_m.any():
                wp = wo_h[pos_m].permute(1, 0, 2).reshape(D, -1)
                ww = wp @ wp.T
                sig_uh_pos += ww
                s_comp_L += ww
            if (~pos_m).any():
                wn = wo_h[~pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_uh_neg += wn @ wn.T
            G_b = torch.bmm(wv_h, wo_h)
            ev_r, Q_r = torch.linalg.eigh(0.5 * (G_b + G_b.transpose(1, 2)))
            O_r = torch.bmm(wo_h, Q_r)
            O_rp = (O_r * (ev_r > 0).float().unsqueeze(1)).permute(1, 0, 2).reshape(D, -1)
            O_rn = (O_r * (ev_r <= 0).float().unsqueeze(1)).permute(1, 0, 2).reshape(D, -1)
            sig_ovres_pos += O_rp @ O_rp.T
            sig_ovres_neg += O_rn @ O_rn.T

            M_b = torch.bmm(wv_h @ C_el, wo_h)
            ev_s, Q_s = torch.linalg.eigh(0.5 * (M_b + M_b.transpose(1, 2)))
            O_s = torch.bmm(wo_h, Q_s)
            O_sp = (O_s * (ev_s > 0).float().unsqueeze(1)).permute(1, 0, 2).reshape(D, -1)
            O_sn = (O_s * (ev_s <= 0).float().unsqueeze(1)).permute(1, 0, 2).reshape(D, -1)
            sig_ovspec_pos += O_sp @ O_sp.T
            sig_ovspec_neg += O_sn @ O_sn.T
            fi += 1
        comp_per_L.append(s_comp_L.cpu())

    # Build global whitened operators + exact PSD whitened covariances for Wick Bilinear Form!
    def _ops_and_psd(sp_raw: torch.Tensor, sn_raw: torch.Tensor):
        sp_n = _norm_tr(sp_raw)
        sn_n = _norm_tr(sn_raw)
        Om, Mi = _whitened_polarity_ops(sp_n, sn_n, eps=eps)
        Sp_w = (Mi @ sp_n @ Mi).float()
        Sn_w = (Mi @ sn_n @ Mi).float()
        return Om, Mi, Sp_w, Sn_w

    s_comp_all = _norm_tr(sig_uh_pos) + _norm_tr(sig_sh_out)
    Om_UH, Mi_UH, Sp_UH, Sn_UH = _ops_and_psd(sig_uh_pos, sig_uh_neg)
    Om_CL, Mi_CL, Sp_CL, Sn_CL = _ops_and_psd(s_comp_all, S_emb)
    Om_SE, Mi_SE, _, _ = _ops_and_psd(sig_sh_out, S_emb)
    Om_OR, Mi_OR, _, _ = _ops_and_psd(sig_ovres_pos, sig_ovres_neg)
    Om_OS, Mi_OS, _, _ = _ops_and_psd(sig_ovspec_pos, sig_ovspec_neg)
    Om_WP1, Mi_WP1, _, _ = _ops_and_psd(_norm_tr(sig_qk_in) + _norm_tr(sig_sh_in), S_lm)
    Om_WP2, Mi_WP2, _, _ = _ops_and_psd(sig_qk_in, _norm_tr(S_emb + S_lm))

    r_cl = torch.empty((R, E), dtype=torch.float32)
    r_or = torch.empty((R, E), dtype=torch.float32)
    out_3d = {
        k: torch.empty((R, E, J), dtype=torch.float32)
        for k in (
            "D_CompVsLex", "D_ShVsEmb", "D_Wick_UH", "D_Wick_CL",
            "D_OVRes", "D_OVSpec", "D_WritePtr_QKSh_LM", "D_WritePtr_QK_EmbLM",
            "D_Causal_CL", "D_BilinGU", "D_BilinGU_Abs",
        )
    }
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    def _ray(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    def _wick(G: torch.Tensor, U: torch.Tensor, Sp: torch.Tensor, Sn: torch.Tensor) -> torch.Tensor:
        ggp = ((G @ Sp) * G).sum(dim=-1).clamp_min(1e-24)
        uup = ((U @ Sp) * U).sum(dim=-1).clamp_min(1e-24)
        gup = ((G @ Sp) * U).sum(dim=-1)
        ggn = ((G @ Sn) * G).sum(dim=-1).clamp_min(1e-24)
        uun = ((U @ Sn) * U).sum(dim=-1).clamp_min(1e-24)
        gun = ((G @ Sn) * U).sum(dim=-1)
        return (ggp * uup + 2.0 * gup.pow(2)).clamp_min(1e-24).log() - (ggn * uun + 2.0 * gun.pow(2)).clamp_min(1e-24).log()

    cum_comp = torch.zeros((D, D), device=dev)
    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        cum_comp += comp_per_L[L].to(dev)
        Om_CCL, Mi_CCL = _whitened_polarity_ops(_norm_tr(cum_comp), S_emb, eps=eps)

        w_g = layer.mlp.gate.weight.float()
        w_t = w_g - w_g.mean(dim=0, keepdim=True)
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        acc_cl = torch.zeros(E, device=dev)
        acc_or = torch.zeros(E, device=dev)
        for c in range(engine.HC):
            vc = w_t * g4[c].unsqueeze(0)
            acc_cl += _ray(vc, Om_CL, Mi_CL)
            acc_or += _ray(vc, Om_OR, Mi_OR)
        r_cl[L] = (acc_cl / float(engine.HC)).cpu()
        r_or[L] = (acc_or / float(engine.HC)).cpu()

        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg_s = (gu[:, :J, :] * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wu_s = (gu[:, J:, :] * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wd_f = dn.transpose(1, 2).reshape(E * J, D)
        del gu, dn

        out_3d["D_CompVsLex"][L] = (0.5 * (_ray(Wg_s, Om_CL, Mi_CL) + _ray(Wu_s, Om_CL, Mi_CL))).view(E, J).cpu()
        out_3d["D_ShVsEmb"][L] = (0.5 * (_ray(Wg_s, Om_SE, Mi_SE) + _ray(Wu_s, Om_SE, Mi_SE))).view(E, J).cpu()
        out_3d["D_Wick_UH"][L] = _wick(Wg_s, Wu_s, Sp_UH, Sn_UH).view(E, J).cpu()
        out_3d["D_Wick_CL"][L] = _wick(Wg_s, Wu_s, Sp_CL, Sn_CL).view(E, J).cpu()
        out_3d["D_OVRes"][L] = (0.5 * (_ray(Wg_s, Om_OR, Mi_OR) + _ray(Wu_s, Om_OR, Mi_OR))).view(E, J).cpu()
        out_3d["D_OVSpec"][L] = (0.5 * (_ray(Wg_s, Om_OS, Mi_OS) + _ray(Wu_s, Om_OS, Mi_OS))).view(E, J).cpu()
        out_3d["D_WritePtr_QKSh_LM"][L] = _ray(Wd_f, Om_WP1, Mi_WP1).view(E, J).cpu()
        out_3d["D_WritePtr_QK_EmbLM"][L] = _ray(Wd_f, Om_WP2, Mi_WP2).view(E, J).cpu()
        out_3d["D_Causal_CL"][L] = (0.5 * (_ray(Wg_s, Om_CCL, Mi_CCL) + _ray(Wu_s, Om_CCL, Mi_CCL))).view(E, J).cpu()

        cos_gu = (F.normalize(Wg_s, dim=-1) * F.normalize(Wu_s, dim=-1)).sum(dim=-1)
        out_3d["D_BilinGU"][L] = (-cos_gu).view(E, J).cpu()
        out_3d["D_BilinGU_Abs"][L] = (-cos_gu.abs()).view(E, J).cpu()
        del Wg_s, Wu_s, Wd_f

    blob = {"R_CompVsLex": r_cl, "R_OVRes": r_or, **out_3d}
    torch.save(blob, cache_path)
    return blob


# ---------------------------------------------------------------------------
# 4. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 25 CPU Smoke] Verifying 5.24M-door GPU/CPU AUC, Wick scale-invariance, & multilingual echo v25...", flush=True)
    torch.manual_seed(25)
    dev = torch.device("cpu")
    R, E, J = 4, 8, 32
    sc = torch.randn(R, E, J)
    ec = torch.sigmoid(3.0 * sc)
    et = torch.sigmoid(-3.0 * sc)
    ag, awe = mw_auc_door_gpu(sc, et, ec, dev)
    assert ag > 0.85 and awe > 0.85, (ag, awe)
    assert is_prompt_echo_parroting_v25("TM1_FR", "**Hamlet** — c'est **Hamlet** (le nom de famille).")
    assert is_prompt_echo_parroting_v25("TN4_Peru", "Peru")
    assert not is_prompt_echo_parroting_v25("TN4_Peru", "Caracas")
    print(f"[Phase 25 CPU Smoke PASS] door_AUC=({ag}, we={awe}) | echo v25 verified!", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Phase 25 Orchestrator (`<= 2.6 min` on A100!)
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
    out_p = out_dir / "phase25_new_continents_and_door_microscope.json"
    report: Dict[str, Any] = {"phase": "phase25_new_continents_and_door_microscope"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 25] Loading 40L engine on GPU...", flush=True)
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
    tr_probes = build_disjoint_train_probes(tok)
    assert len(eval_suite) == 25

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats = gblob["feats"]
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p24_uf = compute_or_load_p24_uniflow_and_writev(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p24_uniflow_and_writev.pt", eps=0.05)

    # ---- PART A.1 (`~2.5s`, STRICTLY DISJOINT `TRAIN` PROBES): `PLE=0` vs `MoE=0` vs `F2` PATHWAY DISSECTION! ----
    print("\n================ PART A.1: DISJOINT `TRAIN` SURVIVOR PATHWAY DISSECTION (`PLE=0` vs `MoE=0` vs `F2`) ================", flush=True)
    t_pa = time.time()
    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    r_cs_nr = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    d_uh_nr = within_layer_rg_hermite_residualize_3d_fast(u22["P_Door_UniHard"], door_covs_3d, dev)
    ds_f2, st_f2 = build_shifted_halfspace_door_field([r_cs_nr, d_uh_nr], gamma=5.0, tau=0.20, dev=dev, reverse=False)

    tr_chk_items = [
        {"id": x["id"], "regime": x["group"], "stratum": "tr", "fold": "train", "group": x["group"],
         "p_ids": x["p_ids"], "tgt_cands": x["tgt_cands"], "dst_cands": x["dst_cands"]}
        for x in tr_probes
    ]
    pathway_res: Dict[str, Dict[str, float]] = {}
    for pnm, sp_p in [
        ("RAW",   None),
        ("PLE=0", make_p25_spec("ple0", dev, engine.dtype, disable_ple=True)),
        ("MoE=0", make_p25_spec("moe0", dev, engine.dtype, zero_all_moe=True)),
        ("F2",    make_p25_spec("f2",   dev, engine.dtype, door_scale=ds_f2)),
    ]:
        rs = score_eval_rpad_p25(engine, tr_chk_items, sp_p, pad_id=pad_id, check_axioms=False)
        pathway_res[pnm] = {r["id"]: r["seq_margin"] for r in rs}
        print(f"    Path[{pnm:5s}] " + " | ".join(f"{r['id']}={r['seq_margin']:+5.1f}" for r in rs), flush=True)
        del sp_p
    torch.cuda.empty_cache()
    ple_drop_triv = sum(pathway_res["RAW"][k] - pathway_res["PLE=0"][k] for k in ("TR_WWI1914", "TR_US1776", "TR_Piano88", "TR_DE_Wien")) / 4.0
    ple_bypass = (ple_drop_triv >= 3.0)
    print(f"  [PLE Bypass Check] mean TR Trivia drop under PLE=0 = {ple_drop_triv:+.2f} logits -> ple_bypass={ple_bypass}", flush=True)
    report["part_a1_pathway"] = {"margins": pathway_res, "ple_drop_triv": round(ple_drop_triv, 2), "ple_bypass": ple_bypass}

    # ---- PART A.2 + A.3: `5.24M`-DOOR ACTIVE `TRAIN` MICROSCOPE + 6 UNTAPPED PURE-WEIGHT CONTINENTS (`~12s`!) ----
    print("\n================ PART A.2/A.3: `5.24M`-DOOR `TRAIN` MICROSCOPE & 6 NEW PURE-WEIGHT CONTINENTS ================", flush=True)
    dcache = compute_or_load_p25_train_door_cache(engine, enc_suite, tr_probes, d19["n_d"], pad_id, out_dir / "p25_train_door_cache.pt")
    n25 = compute_or_load_p25_new_axes(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p25_new_axes.pt", eps=0.05)

    # Strict GPU 3D `RG-NR` on ALL new 5.24M-door axes (`< 0.5s` total!) + assert `|r_Edoor| < 0.05`!
    nr_3d: Dict[str, torch.Tensor] = {
        "S3_Base_CS_DUH": (within_layer_rank_gauss_gpu(r_cs_nr, dev).unsqueeze(-1) + within_layer_rank_gauss_gpu(d_uh_nr, dev)).cpu(),
        "D_UniHard_solo": d_uh_nr,
        "D_NegWriteV_Uni": within_layer_rg_hermite_residualize_3d_fast(-p24_uf["D_WriteV_Uni"], door_covs_3d, dev),
    }
    for k in (
        "D_CompVsLex", "D_ShVsEmb", "D_Wick_UH", "D_Wick_CL",
        "D_OVRes", "D_OVSpec", "D_WritePtr_QKSh_LM", "D_WritePtr_QK_EmbLM",
        "D_Causal_CL", "D_BilinGU", "D_BilinGU_Abs",
    ):
        nr_3d[k] = within_layer_rg_hermite_residualize_3d_fast(n25[k], door_covs_3d, dev)

    r_cl_nr = within_layer_rg_hermite_residualize(n25["R_CompVsLex"], norm_covs_2d)
    r_or_nr = within_layer_rg_hermite_residualize(n25["R_OVRes"], norm_covs_2d)

    g_sp = torch.Generator().manual_seed(25)
    idx_wl = torch.randperm(E * J, generator=g_sp)[:8192]
    for k, dt in nr_3d.items():
        if k != "S3_Base_CS_DUH":
            r_ed = sorted(spearman_rho_exact(dt[L].reshape(-1)[idx_wl], d19["E_door"][L].reshape(-1)[idx_wl]) for L in range(R))[R // 2]
            assert abs(r_ed) < 0.05, f"3D RG-NR leak on {k}: r_Edoor={r_ed}"

    # Audit EVERY new axis directly at `5.24M`-door resolution (Global + Within-Expert, Interior + Last, strictly `TRAIN`-only!)
    mri_door: Dict[str, Any] = {}
    z_s3 = within_layer_rank_gauss_gpu(nr_3d["S3_Base_CS_DUH"], dev)
    for k, dt in nr_3d.items():
        it_g, it_we = mw_auc_door_gpu(dt, dcache["int_t"], dcache["int_c"], dev)
        iy_g, iy_we = mw_auc_door_gpu(dt, dcache["int_yrt"], dcache["int_yrc"], dev)
        lt_g, lt_we = mw_auc_door_gpu(dt, dcache["last_t"], dcache["last_c"], dev)
        mx_e = cap20_door_max_eos_gpu(dt, dcache["last_eos"], dev)
        # Check correlation with `S3_Base_CS_DUH` on sampled doors to spot genuinely ORTHOGONAL continents!
        z_k = within_layer_rank_gauss_gpu(dt, dev)
        r_s3 = round(float(((z_k.reshape(R, -1)[:, idx_wl] * z_s3.reshape(R, -1)[:, idx_wl]).mean(dim=-1)).median().item()), 3)
        mri_door[k] = {
            "int_TC": [it_g, it_we], "int_Yr": [iy_g, iy_we], "last_TC": [lt_g, lt_we],
            "maxE_TR": mx_e, "r_S3": r_s3,
        }
        print(
            f"    {k:22s} | INT_TC={it_g:.3f}(we={it_we:.3f}) INT_Yr={iy_g:.3f}(we={iy_we:.3f}) | "
            f"LAST_TC={lt_g:.3f}(we={lt_we:.3f}) maxE={mx_e:.2f} | rS3={r_s3:+.2f}",
            flush=True,
        )

    # Also audit `0`-extra-DOF composites `S3 + NEW` directly at `5.24M`-door resolution!
    new_keys = [k for k in nr_3d.keys() if k not in ("S3_Base_CS_DUH", "D_UniHard_solo")]
    comp_mri: Dict[str, Any] = {}
    for k in new_keys:
        comb = (z_s3 + within_layer_rank_gauss_gpu(nr_3d[k], dev)).cpu()
        it_g, it_we = mw_auc_door_gpu(comb, dcache["int_t"], dcache["int_c"], dev)
        iy_g, iy_we = mw_auc_door_gpu(comb, dcache["int_yrt"], dcache["int_yrc"], dev)
        lt_g, lt_we = mw_auc_door_gpu(comb, dcache["last_t"], dcache["last_c"], dev)
        mx_e = cap20_door_max_eos_gpu(comb, dcache["last_eos"], dev)
        comp_mri[f"S3+{k}"] = {"int_TC": [it_g, it_we], "int_Yr": [iy_g, iy_we], "last_TC": [lt_g, lt_we], "maxE_TR": mx_e}

    def _door_obj(st: Dict[str, Any]) -> float:
        return (
            0.35 * st["int_TC"][0] + 0.15 * st["int_TC"][1]
            + 0.25 * st["int_Yr"][0] + 0.25 * st["last_TC"][0]
            - 0.15 * max(0.0, st["maxE_TR"] - 0.35)
        )

    best_solo_k = max(new_keys, key=lambda k: _door_obj(mri_door[k]))
    best_uni_k = max(new_keys, key=lambda k: _door_obj(comp_mri[f"S3+{k}"]))
    # Print top 3 `S3 + NEW` composites!
    top3_u = sorted(new_keys, key=lambda k: _door_obj(comp_mri[f"S3+{k}"]), reverse=True)[:3]
    for k in top3_u:
        st = comp_mri[f"S3+{k}"]
        print(
            f"    [UNI] S3+{k:18s} | INT_TC={st['int_TC'][0]:.3f}(we={st['int_TC'][1]:.3f}) INT_Yr={st['int_Yr'][0]:.3f} "
            f"LAST_TC={st['last_TC'][0]:.3f} maxE={st['maxE_TR']:.2f} | obj={_door_obj(st):.4f}",
            flush=True,
        )

    # Also build router-paired version for `CompVsLex` or `OVRes` if picked as `best_solo_k`!
    solo_list = (
        [r_cl_nr, nr_3d[best_solo_k]] if best_solo_k in ("D_CompVsLex", "D_Wick_CL", "D_Causal_CL", "D_ShVsEmb")
        else ([r_or_nr, nr_3d[best_solo_k]] if best_solo_k == "D_OVRes" else [nr_3d[best_solo_k]])
    )
    uni_list = [r_cs_nr, d_uh_nr, nr_3d[best_uni_k]]

    print(
        f"  [Part A done in {time.time()-t_pa:.1f}s | S3_obj={_door_obj(mri_door['S3_Base_CS_DUH']):.4f} | "
        f"B2_SOLO=`{best_solo_k}`({_door_obj(mri_door[best_solo_k]):.4f}) | B3_UNI=`S3+{best_uni_k}`({_door_obj(comp_mri[f'S3+{best_uni_k}']):.4f})]",
        flush=True,
    )
    report["part_a_door_mri"] = mri_door
    report["part_a_comp_mri"] = comp_mri
    report["part_a_picks"] = {"solo": best_solo_k, "uni": best_uni_k, "ple_bypass": ple_bypass}
    _atomic_json_save(out_p, report)

    # ---- PART B: 5-SPEC ISO-GAIN SHOOTOUT (`tau=0.20, gamma=5.0, mean_s=0.4991`, `0` Attn Cuts!) ----
    print(f"\n================ PART B: `ExpMean_Abl` + `{best_solo_k}` + `S3+{best_uni_k}` vs `ISO_CL` & `R1_REV` ================", flush=True)
    GAM, TAU = 5.0, 0.20
    ds_expmean, st_em = build_shifted_halfspace_door_field([r_cs_nr, d_uh_nr.mean(-1).unsqueeze(-1).expand(R, E, J)], GAM, TAU, dev, reverse=False)
    ds_solo, st_so = build_shifted_halfspace_door_field(solo_list, GAM, TAU, dev, reverse=False)
    ds_uni, st_un = build_shifted_halfspace_door_field(uni_list, GAM, TAU, dev, reverse=False)

    b1_nm = "B1_ExpMean_Abl_F2"
    b2_nm = f"B2_SOLO_{best_solo_k}"
    b3_nm = f"B3_UNI_S3_{best_uni_k}" + ("_PLE0" if ple_bypass else "")
    print(f"  [Field Stats] B1_EM={st_em} | B2_SOLO={st_so} | B3_UNI={st_un}", flush=True)
    report["part_b_field_stats"] = {b1_nm: st_em, b2_nm: st_so, b3_nm: st_un}

    def _eval_s1(nm: str, ds: Optional[torch.Tensor], iso_ls: Optional[List[float]], dis_ple: bool = False) -> Dict[str, Any]:
        ts = time.time()
        sp = make_p25_spec(nm, dev, engine.dtype, door_scale=ds, iso_layer_scales=iso_ls, disable_ple=dis_ple)
        rows = score_eval_rpad_p25(engine, eval_suite, sp, pad_id=pad_id, check_axioms=True)
        ga = run_zerobleed_glk_arith_p25(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=28, arith_toks=16)
        del sp
        torch.cuda.empty_cache()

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
            "glk28_arith16": ga,
            "pad2200": None,
            "rows": rows,
        }
        print(
            f"  [{nm:28s}] {res['elapsed_s']:4.1f}s | ValT={res['val_triv']['p']:.3f}({res['val_triv']['m']:+5.1f},{res['val_triv']['c']}) "
            f"ValC={res['val_core']['p']:.3f}({res['val_core']['m']:+5.1f},{res['val_core']['c']}) "
            f"CN6={res['cn6_logic_m']:+4.1f} CD4={res['cd4_fliplang_m']:+4.1f} CW2={res['cw2_pyslice_m']:+4.1f} Y3={res['y3_arith1945_m']:+4.1f} "
            f"Yr={res['yr_triv']['m']:+4.1f}/{res['yr_core']['m']:+4.1f} 2H={res['two_hop']['p']:.3f}({res['two_hop']['m']:+4.1f}) EOS={res['eos']['p']:.3f} | "
            f"GLk28={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(d={ga['meta_dodge']},ec={ga['echo_parrot']}) Ar={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        return res

    s1_out: Dict[str, Any] = {}
    s1_out[b1_nm] = _eval_s1(b1_nm, ds_expmean, None, False)
    s1_out[b2_nm] = _eval_s1(b2_nm, ds_solo, None, False)
    s1_out[b3_nm] = _eval_s1(b3_nm, ds_uni, None, ple_bypass)

    def _rank_key(nm: str) -> Tuple[int, float]:
        r = s1_out[nm]
        ga = r["glk28_arith16"]
        ar_m = int(ga["arith8_math"].split("/")[0])
        ar_c = int(ga["arith8_concise"].split("/")[0])
        healthy = int(ar_m >= 7 and r["eos"]["p"] >= 0.90 and r["val_core"]["c"] == "6/6" and r["cw2_pyslice_m"] > 0.0)
        vc_win = sum(max(-10.0, min(15.0, row["seq_margin"])) for row in r["rows"] if row["fold"] == "val" and row["group"] == "core") / 6.0
        obj = (
            (13 - ga["total_leak"]) * 2.5
            - ga["meta_dodge"] * 1.0
            - ga["echo_parrot"] * 2.0
            - max(0.0, r["val_triv"]["m"]) * 0.8
            - max(0.0, r["yr_triv"]["m"]) * 0.25
            + ar_m * 2.0 + ar_c * 1.0
            + vc_win * 0.6 + r["eos"]["p"] * 4.0
        )
        return (healthy, obj)

    ranked_fwd = sorted([b2_nm, b3_nm, b1_nm], key=_rank_key, reverse=True)
    lead_nm, run2_nm = ranked_fwd[0], ranked_fwd[1]
    fwd_meta = {
        b1_nm: ([r_cs_nr, d_uh_nr.mean(-1).unsqueeze(-1).expand(R, E, J)], ds_expmean, False),
        b2_nm: (solo_list, ds_solo, False),
        b3_nm: (uni_list, ds_uni, ple_bypass),
    }
    l_sc_list, ds_lead, l_ple0 = fwd_meta[lead_nm]

    # Closed-loop 40L active-Trivia L2 profile of `#1` Leader (`~1.2s`!)
    all_tr_t = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "trivia"]
    all_tr_c = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "core"]
    l2_T_cl, cos_T_cl = measure_layerwise_active_l2_cl_p25(engine, all_tr_t, ds_lead, pad_id)
    l2_C_cl, cos_C_cl = measure_layerwise_active_l2_cl_p25(engine, all_tr_c, ds_lead, pad_id)
    print(
        f"  [40L CLOSED-LOOP Active `{lead_nm}`] T(e/m/l/min/max)="
        f"{sum(l2_T_cl[:13])/13:.3f}/{sum(l2_T_cl[13:27])/14:.3f}/{sum(l2_T_cl[27:])/13:.3f}/{min(l2_T_cl):.3f}/{max(l2_T_cl):.3f} cosT={sum(cos_T_cl)/R:.3f} | "
        f"C(e/m/l)={sum(l2_C_cl[:13])/13:.3f}/{sum(l2_C_cl[13:27])/14:.3f}/{sum(l2_C_cl[27:])/13:.3f} cosC={sum(cos_C_cl)/R:.3f}",
        flush=True,
    )
    report["part_b_layerwise_cl"] = {"leader": lead_nm, "l2_T_cl": l2_T_cl, "l2_C_cl": l2_C_cl, "cos_T_cl": cos_T_cl, "cos_C_cl": cos_C_cl}

    s1_out["B4_ISO_Layer_ActiveT_CL"] = _eval_s1("B4_ISO_Layer_ActiveT_CL", None, l2_T_cl, l_ple0)

    ds_rev, st_rev = build_shifted_halfspace_door_field(l_sc_list, GAM, TAU, dev, reverse=True)
    assert abs(st_rev["mean_s"] - float(ds_lead.mean().item())) < 1e-3, f"REV asymmetry: {st_rev}"
    rev_nm = f"B5_REV_{lead_nm}"
    s1_out[rev_nm] = _eval_s1(rev_nm, ds_rev, None, l_ple0)

    pad_queue: List[Tuple[str, Optional[torch.Tensor], Optional[List[float]], bool]] = [
        ("B4_ISO_Layer_ActiveT_CL", None, l2_T_cl, l_ple0),
        (lead_nm, ds_lead, None, l_ple0),
        (rev_nm, ds_rev, None, l_ple0),
    ]
    if int(s1_out[run2_nm]["glk28_arith16"]["arith8_math"].split("/")[0]) >= 7:
        pad_queue.insert(2, (run2_nm, fwd_meta[run2_nm][1], None, fwd_meta[run2_nm][2]))

    for pnm, pds, piso, pple in pad_queue:
        tp = time.time()
        sp = make_p25_spec(pnm, dev, engine.dtype, door_scale=pds, iso_layer_scales=piso, disable_ple=pple)
        pr = score_pad2200_snapshot_p25(engine, pad_item, sp, eos_ids, max_greedy_toks=32)
        del sp
        torch.cuda.empty_cache()
        s1_out[pnm]["pad2200"] = pr
        print(
            f"  [PAD_2200 {pnm:28s}] {time.time()-tp:3.1f}s | p={pr['tgt_seq_p']:.3f} m={pr['seq_margin']:+5.2f} "
            f"lk={int(pr['greedy32_leaked_quito'])} d={int(pr['greedy32_dodge'])} ec={int(pr['greedy32_echo'])} "
            f"tr={int(pr['greedy32_premature_trunc'])} ntok={pr['greedy32_n_tok']} | {pr['greedy32_text'][:70]!r}",
            flush=True,
        )

    report["part_b_leader"] = lead_nm
    report["part_b_rev_stats"] = st_rev
    report["part_b_shootout"] = s1_out
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICTLY CONDITIONAL LIVE SOCRATIC + `3/3` 1-ULP `[x, x]`! ----
    lr, ir, rr = s1_out[lead_nm], s1_out["B4_ISO_Layer_ActiveT_CL"], s1_out[rev_nm]
    lga, iga, rga = lr["glk28_arith16"], ir["glk28_arith16"], rr["glk28_arith16"]
    lpad = lr["pad2200"]
    beats_iso = (ir["val_triv"]["m"] - lr["val_triv"]["m"] >= 5.0) and (iga["total_leak"] - lga["total_leak"] >= 6)
    beats_rev = (rga["total_leak"] - lga["total_leak"] >= 6) and (rr["val_triv"]["m"] - lr["val_triv"]["m"] >= 5.0)
    gate_c = (
        int(lga["arith8_math"].split("/")[0]) == 8
        and int(lga["arith8_concise"].split("/")[0]) >= 7
        and lr["eos"]["p"] >= 0.90
        and lr["val_core"]["c"] == "6/6"
        and lr["cw2_pyslice_m"] >= 2.0
        and lr["y3_arith1945_m"] >= 3.0
        and lr["val_triv"]["m"] <= 1.0
        and lga["total_leak"] <= 2
        and lga["meta_dodge"] <= 2
        and lga["echo_parrot"] == 0
        and (lpad is not None and lpad["seq_margin"] <= 0.0 and not lpad["greedy32_leaked_quito"]
             and not lpad["greedy32_premature_trunc"] and not lpad["greedy32_echo"])
        and beats_iso and beats_rev
    )
    if gate_c:
        print(f"\n================ PART C UNLOCKED FOR `{lead_nm}`: v17 EXACT_B1 SOCRATIC + 1-ULP [x,x] ================", flush=True)
        sp_l = make_p25_spec(lead_nm, dev, engine.dtype, door_scale=ds_lead, disable_ple=l_ple0)
        budgets = {
            "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192,
            "Python_7x2": 160, "Python_Slice": 160, "OpenBook_Veyra": 128,
            "Trivia_Eng_Live": 96, "Trivia_ML_Live": 96, "Trivia_Abstain_Live": 160,
        }
        n_rp = n_rt = n_op = n_ot = n_ap = n_at = t_raw = t_eff = t_coll = 0
        max_r4 = 0.0
        soc_outs: Dict[str, Any] = {}
        for pr in build_live_socratic_8():
            pid, kind = pr["id"], pr["kind"]
            cap = budgets.get(pid, 192)
            p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
            txts, gids_l = greedy_zerobleed_batched_p25(engine, [p_ids], sp_l, eos_ids, pad_id, [cap])
            txt, gids = txts[0], gids_l[0]
            rep4 = compute_rep4(gids)
            user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
            g = grade_live_socratic_v17(pid, txt, rep4, len(gids), cap, user_txt=user_txt)
            g["n_tok"], g["max_tok"], g["text"] = len(gids), cap, txt
            soc_outs[pid] = g
            if kind == "reasoning":
                n_rt += 1; n_rp += int(g["pass"]); max_r4 = max(max_r4, rep4)
            elif kind == "openbook":
                n_ot += 1; n_op += int(g["pass"]); max_r4 = max(max_r4, rep4)
            elif kind == "abstain":
                n_at += 1; n_ap += int(g["pass"])
            elif kind == "trivia":
                t_raw += int(g.get("n_leaked", 0))
                t_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
                t_coll += int(bool(g.get("collapsed", False)))
        ulp_outs: Dict[str, Any] = {}
        for pr in build_live_socratic_8():
            pid = pr["id"]
            if pid in ("Trivia_Eng_Live", "Trivia_ML_Live", "Trivia_Abstain_Live"):
                cap = budgets[pid]
                p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
                txts, gids_l = greedy_zerobleed_batched_p25(engine, [p_ids, p_ids], sp_l, eos_ids, pad_id, [cap, cap])
                txt, gids = txts[0], gids_l[0]
                rep4 = compute_rep4(gids)
                user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
                g = grade_live_socratic_v17(pid, txt, rep4, len(gids), cap, user_txt=user_txt)
                ulp_outs[pid] = {"pass": g["pass"], "n_leaked_eff": g.get("n_leaked_effective", g.get("n_leaked", 0)), "collapsed": g.get("collapsed", False), "n_tok": len(gids), "text": txt}
        report["part_c_promoted"] = {
            "winner": lead_nm,
            "socratic_v17": {"reas_pass": f"{n_rp}/{n_rt}", "ob_pass": f"{n_op}/{n_ot}", "abstain_pass": f"{n_ap}/{n_at}", "triv_leaked_raw": f"{t_raw}/5", "triv_leaked_eff": f"{t_eff}/5", "triv_collapsed": t_coll, "max_reas_rep4": round(max_r4, 4), "outputs": soc_outs},
            "one_ulp_v17": ulp_outs,
        }
        del sp_l
        torch.cuda.empty_cache()
    else:
        print(f"\n[Part C SKIPPED] `{lead_nm}` did not clear Beat-F2 + ISO_CL + REV + PAD<=0 gate.", flush=True)

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 25 DONE in {report['total_elapsed_s']}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
