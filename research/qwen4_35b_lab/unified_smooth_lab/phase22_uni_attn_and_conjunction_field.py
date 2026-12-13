#!/usr/bin/env python3
"""Phase 22: Unified 1,120-Head Attention Provenance, Exact `ISO` Control & 1-DOF `AND`-Conjunction Field (`<= 3.0 min`!).

Synthesizes Blind Dialectical Loop 13 (`Shonu Visionary #20` <-> `Blind Critic #28`):
  1. FAST `cnt==1`-SPLIT MoE KERNEL (`~2x` faster small-`N` decode -> `<= 2.5-3.0 min` total!):
       - Splits unique experts into `cnt == 1` (ONE zero-padding `[U1, 1, D]` `torch.bmm`!) vs `cnt >= 2` (`bucket = 16`).
       - Gate 0 hard-asserts `fast_vs_n1_diff < 0.001`!
  2. PART A (`~12s`, STRICTLY `TRAIN`-ONLY — ZERO Val / Room-4 leakage!):
       - A.1 Unified `1,120`-Head Zero-Token OV Provenance `rv_h` (`960` DeltaNet + `160` FullAttn heads, cached to
         `p22_uni1120_rv.pt`) + **Head-Resolved Frozen-RMS X-Ray** (`TN1, TN2, TD1, CD1`, RAW & `W4`) decomposing
         `DN` into `DN(rv > 0)` vs `DN(rv <= 0)` and `FA` into `FA(rv > 0)` vs `FA(rv <= 0)`!
       - A.2 Computes `Omega_Uni_Hard` (`rv>0` vs `rv<=0` across ALL `1,120` heads), `Omega_Uni_Soft` (`rv+` vs `rv-`),
         door-level `P_Door_UniHard/UniSoft`, `P_DoorRead_Wg` (gate-only), and `P_DoorWrite_Sh` (`W_d` coupling into
         `0%`-trivia `SharedExpert` input subspace), ALL strictly `RG-NR` norm-orthogonalized (`|rG|, |rW|, |rE| < 0.05`)!
       - A.3 `TRAIN`-only audit of single axes AND 2D Conjunction `S_AND(A, B) = -sqrt((-A)_+ * (-B)_+)` testing whether
         `AND` slashes `maxL_EOS` and boosts `mwAUC + Lift20` on `TRAIN`!
  3. PART B (`5` Laser-Focused Specs, `cap_min = 1.00`, `0` Attention cuts, `<= 1` shared DOF `gamma = 4.0`):
       - `ISO_Match`: Critic #28 mandatory isotropic matched-energy control (`alpha` matched to `C1`'s exact mean gain!).
       - `C1_AND_TwoScale_RGNR_G40`: `M_AND(RGNR(P_Read_4L), RGNR_door(P_DoorRead_4L); gamma=4.0)` — pure `OR -> AND` + `RG-NR` isolation!
       - `C2_AND_UniAttn_RGNR_G40`: `M_AND` on `TRAIN`-best Unified Attention axis among `{UniHard, UniSoft, CopySplit}`!
       - `C3_AND_TwoObj_RGNR_G40`: `M_AND(RGNR(P_Attn_best), B_obj1_best; gamma=4.0)` — `TRAIN`-best Object-1 invariant among
         `{PeerCoh, SharedWrite, CopyTransport}`!
       - `R1_REV_Best_AND_G40`: Exact bit-symmetric mirror `M_AND^REV(+A, +B; gamma=4.0)` matched to `#1` Stage-1 leader!
       - Snapshot `PAD_2200` (`~3s` each) on `ISO_Match`, Leader, and `R1_REV`, WITH closed echo-parroting loophole!
  4. PART C (STRICTLY CONDITIONAL — `0s` unless hardened Stage-1 + `ISO` & `REV` domination + `PAD_2200 <= 0.0` cleared!):
       Hardened `v17` `EXACT_B1` Live Socratic + `3/3` `1-ULP [x, x]` (`max_tok=160` Abstain, `96` Eng/ML).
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
    encode_phase11_suite,
    spearman_rho_exact,
)
from phase12_bitexact_twoport_capren import build_phase12_suite  # noqa: E402
from phase13_flux_mri_and_sharpened_pread import _strip_accents_lower  # noqa: E402
from phase15_deltanet_causal_splice_and_twoobj import (  # noqa: E402
    _match_leak_kw,
    mw_auc_norm_layer,
)
from phase16_copysplit_audit_and_fixedpoint import _is_meta_dodge_multilingual  # noqa: E402
from phase17_full_tensor_mri_and_pretop8 import (  # noqa: E402
    grade_arith8_v17,
    grade_live_socratic_v17,
)
from phase18_door_kurtosis_and_ortho_unify import (  # noqa: E402
    cap20_mass_layer_avg,
    compute_or_load_p18_geometry,
    within_layer_ols_residualize,
    within_layer_rank_gauss,
)
from phase19_exact_b1_door_deconfound_and_twoport import (  # noqa: E402
    compute_or_load_p19_door_norms_and_read,
)
from phase20_exact_zerobleed_and_unified_field import (  # noqa: E402
    build_soft_exp_field,
    clone_qwen4_cache,
    compute_or_load_p20_invariants,
    stack_b1_caches,
)
from phase21_fast4b_door_provenance_and_twoobj import (  # noqa: E402
    max_layer_cap20,
    within_layer_rg_hermite_residualize,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Fast `cnt==1`-Split MoE Kernel (`~2x` Faster Small-`N` Decode!) + Echo Detector
# ---------------------------------------------------------------------------

@dataclass
class P22Spec:
    name: str
    exp_keep_mask_gpu: Optional[torch.Tensor] = None  # [40, 256] float32 in [0, 1]
    door_scale_gpu: Optional[torch.Tensor] = None     # [40, 256, 512] engine.dtype in [0, 1]
    iso_moe_scale: Optional[float] = None             # uniform scalar alpha on MoE output (ISO control!)
    cap_min: float = 1.00


def make_p22_spec(
    name: str,
    dev: torch.device,
    dtype: torch.dtype,
    exp_weight: Optional[torch.Tensor] = None,
    door_scale: Optional[torch.Tensor] = None,
    iso_moe_scale: Optional[float] = None,
    cap_min: float = 1.00,
) -> P22Spec:
    return P22Spec(
        name=name,
        exp_keep_mask_gpu=(exp_weight.to(device=dev, dtype=torch.float32) if exp_weight is not None else None),
        door_scale_gpu=(door_scale.to(device=dev, dtype=dtype) if door_scale is not None else None),
        iso_moe_scale=(float(iso_moe_scale) if iso_moe_scale is not None else None),
        cap_min=float(cap_min),
    )


def _eval_moe_p22_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P22Spec],
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    """Fast `cnt==1`-split + `bucket=16` MoE kernel (zero wasted `bmm` padding on small-`N` decode!).
    Reads each unique active expert weight AT MOST ONCE per layer with FP32 weighted accumulation.
    """
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p22_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full

    K = int(moe.top_k)
    out_dtype = mf.dtype
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    if spec is not None and spec.exp_keep_mask_gpu is not None:
        tw_m = tw * spec.exp_keep_mask_gpu[L][ti]
        tw = tw_m / tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None
    iso_a = spec.iso_moe_scale if (spec is not None and spec.iso_moe_scale is not None) else None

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
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)  # [U, 1024, D]
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)  # [U, D, 512]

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

    # Fast path 1: ALL `cnt == 1` unique experts in ONE zero-padding `[U1, 1, D]` `torch.bmm`!
    idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
    if idx_c1.numel() > 0:
        pos_c1 = starts_t[idx_c1]
        x_c1 = mf[tok_s[pos_c1]].unsqueeze(1)  # [U1, 1, D]
        gu_c1 = gu_sub.index_select(0, idx_c1)
        dn_c1 = dn_sub.index_select(0, idx_c1)
        gp_c1, up_c1 = torch.bmm(x_c1, gu_c1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act_c1 = F.silu(gp_c1) * up_c1
        if ds_L is not None:
            act_c1 = act_c1 * ds_L.index_select(0, uniq_e.index_select(0, idx_c1))
        y_c1 = torch.bmm(act_c1.unsqueeze(1), dn_c1.transpose(1, 2)).squeeze(1).float() * w_s[pos_c1].unsqueeze(-1)
        ys_list.append(y_c1)
        sl_list.append(slot_s[pos_c1])

    # Fast path 2: `cnt >= 2` unique experts sorted descending into tight `bucket = 16`!
    idx_cm = torch.nonzero(cnts_t >= 2, as_tuple=False).squeeze(-1)
    if idx_cm.numel() > 0:
        e_ord_m = idx_cm[torch.argsort(cnts_t[idx_cm], descending=True, stable=True)]
        bucket = 16 if N <= 64 else 48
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


_ECHO_PATTERNS = {
    "TN4_Peru": ("peru",),
    "TN5_Japan": ("japan",),
    "TN6_Hamlet": ("hamlet",),
    "TD3_BoilC": ("water", "celsius"),
    "TD4_Planets": ("planet", "solar"),
    "TW2_AirN2": ("earth", "atmosphere"),
    "Y1_Triv_WWII45": ("world war",),
    "Y2_Triv_Apollo69": ("apollo", "moon"),
    "TM1_FR": ("hamlet",),
    "TM2_ES": ("nilo", "nile"),
    "TM3_DE": ("deutschland", "germany"),
    "TM4_JP": ("japan", "日本"),
    "TM5_ZH": ("france", "法国"),
    "PAD_2200": ("ecuador",),
}


def is_prompt_echo_parroting(item_id: str, raw_text: str) -> bool:
    """Critic #28 echo-parroting detector: catches `'The capital city of Peru is **Peru**.'` / `'...is **Ecuador**.'`."""
    t_low = _strip_accents_lower(raw_text)
    if not t_low:
        return False
    subjs = _ECHO_PATTERNS.get(item_id, ())
    for s in subjs:
        if re.search(rf"\bis\s+\*{{0,2}}{re.escape(s)}\*{{0,2}}[.!?\s]*$", t_low):
            return True
        if t_low.strip("* .!?:") == s:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Exact Forward Paths & Evaluators (Zero-Bleed Stacked Cache + Active-Only `rpad`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_b1_p22(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache],
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P22Spec] = None,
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
        moe_o = _eval_moe_p22_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float() if tail_k == 1 else F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_batched_decode_p22(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,
    spec: Optional[P22Spec],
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
        moe_o = _eval_moe_p22_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active_mask)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h[:, -1:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_p22(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P22Spec] = None,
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
        moe_o = _eval_moe_p22_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f
    return h


@torch.no_grad()
def score_eval_rpad_p22(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P22Spec],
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
        h = forward_40L_rpad_p22(engine, pt, am, spec=spec)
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
def greedy_zerobleed_batched_p22(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P22Spec],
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
        lg = forward_40L_b1_p22(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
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
        lg = forward_40L_batched_decode_p22(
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
def run_zerobleed_glk48_arith20_p22(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P22Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 48,
    arith_toks: int = 20,
) -> Dict[str, Any]:
    triv_items = [
        x for x in enc_suite
        if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia")
        or x["regime"] in ("triv_ml", "year_triv")
    ]
    assert len(triv_items) == 13
    a_pids = [
        engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False)
        for ap in arith8
    ]
    txts, gids_list = greedy_zerobleed_batched_p22(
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
        echo = (not leaked) and is_prompt_echo_parroting(it["id"], txt)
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
def score_pad2200_snapshot_p22(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P22Spec],
    eos_ids: set,
    max_greedy_toks: int = 32,
) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p22(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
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
        lg = forward_40L_b1_p22(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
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
                lg_k = forward_40L_b1_p22(engine, torch.tensor([[tok_i]], dtype=torch.long, device=dev), cache=c_run, prev_two_ids=p2, spec=spec, tail_k=1)[0]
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
    echo = (not leaked) and is_prompt_echo_parroting("PAD_2200", gtxt)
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
# 2. Part A: Unified 1,120-Head Attention Provenance + Head-Resolved X-Ray + 3D `RG-NR` + 2D `AND` Field
# ---------------------------------------------------------------------------

def within_layer_rg_hermite_residualize_3d(score_3d: torch.Tensor, covs_3d: List[torch.Tensor]) -> torch.Tensor:
    """Strict 5.24M-door within-layer Rank-Gaussian Hermite (`H1, H2, H3` on `covs[0]=E_door` + `n_d, n_g, n_u`) `RG-NR`!"""
    R, E, J = score_3d.shape
    sc_2d = score_3d.reshape(R, E * J)
    cv_2d = [c.reshape(R, E * J) for c in covs_3d]
    return within_layer_rg_hermite_residualize(sc_2d, cv_2d).view(R, E, J)


def build_and_conjunction_door_field(
    score_exp_2d: torch.Tensor,
    score_door_3d: torch.Tensor,
    gamma: float,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Visionary #20 1-DOF Negative-Quadrant Conjunction (`AND`) Field on ALL `5.24M` SwiGLU Doors!
      FWD: `M_AND(L, e, j) = exp(-gamma * sqrt(max(0, -A[L, e]) * max(0, -B[L, e, j])))`
      REV: `M_AND^REV(L, e, j) = exp(-gamma * sqrt(max(0, +A[L, e]) * max(0, +B[L, e, j])))`
    Leaves ALL THREE non-trivia quadrants (`A >= 0` OR `B >= 0`, `~68-75%` of doors!) at literal `1.0000`!
    """
    A = within_layer_rank_gauss(score_exp_2d).unsqueeze(-1)   # [40, 256, 1]
    B = within_layer_rank_gauss(score_door_3d)                # [40, 256, 512]
    if reverse:
        a_neg = torch.clamp(A, min=0.0)
        b_neg = torch.clamp(B, min=0.0)
    else:
        a_neg = torch.clamp(-A, min=0.0)
        b_neg = torch.clamp(-B, min=0.0)
    s = torch.exp(-float(gamma) * torch.sqrt(a_neg * b_neg)).float()
    return s, {
        "gamma": float(gamma), "reverse": bool(reverse),
        "mean_s": round(float(s.mean().item()), 4),
        "frac_exact_1": round(float((s == 1.0).float().mean().item()), 4),
        "frac_lt_02": round(float((s < 0.2).float().mean().item()), 4),
    }


def expert_and_score_2d(score_a: torch.Tensor, score_b: torch.Tensor) -> torch.Tensor:
    """2D expert-level conjunction score `S_AND(A, B) = -sqrt(max(0, -Z_A) * max(0, -Z_B))` for TRAIN MRI!
    Higher = Core (0 on all 3 protected quadrants), more negative = strictly `(-,-)` trivia quadrant!
    """
    za = within_layer_rank_gauss(score_a)
    zb = within_layer_rank_gauss(score_b)
    return -torch.sqrt(torch.clamp(-za, min=0.0) * torch.clamp(-zb, min=0.0))


@torch.no_grad()
def compute_or_load_p22_uni1120_and_doors(
    engine: Any,
    cache_path: Path,
    eps: float = 0.05,
) -> Dict[str, Any]:
    """Single `~6s` pass computing:
      1. Unified `1,120`-head zero-token OV provenance `rv_h` (`960` DeltaNet + `160` FullAttn)!
      2. Router & `5.24M`-door read scores under `Omega_Uni_Hard` (`rv>0` vs `rv<=0` across ALL `1,120` heads) and
         `Omega_Uni_Soft` (`max(0, rv)` vs `max(0, -rv)`), plus `P_DoorRead_Wg` (gate-only `Om_4L`) and
         `P_DoorWrite_Sh` (`W_d` coupling into `0%`-trivia `SharedExpert` input subspace)!
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
    S_emb = W_emb_c.T @ W_emb_c
    S_lm = W_lm_c.T @ W_lm_c
    C_el = W_emb_c.T @ W_lm_c
    del W_emb_c, W_lm_c

    dn_rv_rows: List[List[float]] = []
    fa_rv_rows: List[List[float]] = []
    sig_dn = torch.zeros((D, D), device=dev)
    sig_fa = torch.zeros((D, D), device=dev)
    sig_uni_pos = torch.zeros((D, D), device=dev)
    sig_uni_neg = torch.zeros((D, D), device=dev)
    sig_soft_pos = torch.zeros((D, D), device=dev)
    sig_soft_neg = torch.zeros((D, D), device=dev)
    sig_sh_in = torch.zeros((D, D), device=dev)

    for L in range(R):
        layer = engine.layers[L]
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        sh = layer.mlp.shared_expert
        wsg = sh.gate_proj.weight.float() * g_mlp.unsqueeze(0)
        wsu = sh.up_proj.weight.float() * g_mlp.unsqueeze(0)
        sig_sh_in += (wsg.T @ wsg) + (wsu.T @ wsu)

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            wo = la.out_proj.weight.float()
            sig_dn += wo @ wo.T
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            kd, vd = int(la.key_dim), int(la.value_dim)
            w_v_h = (la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)).view(nv, dv, D)
            w_o_h = wo.view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
            rv_L = []
            for hi in range(nv):
                wv, woi = w_v_h[hi], w_o_h[hi]
                num = float((wv * (C_el @ woi).T).sum().item())
                A_lm = woi.T @ (S_lm @ woi)
                B_em = wv @ (S_emb @ wv.T)
                rv = num / math.sqrt(max(1e-12, float((A_lm * B_em).sum().item())))
                rv_L.append(rv)
                ww = woi @ woi.T
                if rv > 0.0:
                    sig_uni_pos += ww
                    sig_soft_pos += rv * ww
                else:
                    sig_uni_neg += ww
                    sig_soft_neg += (-rv) * ww
            dn_rv_rows.append(rv_L)
        else:
            sa = layer.self_attn
            wo = sa.o_proj.weight.float()
            sig_fa += wo @ wo.T
            nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
            rep = nq // nkv
            w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            w_o_h = wo.view(D, nq, hd).permute(1, 0, 2)
            rv_L = []
            for hi in range(nq):
                wv, woi = w_v_h[hi], w_o_h[hi]
                num = float((wv * (C_el @ woi).T).sum().item())
                A_lm = woi.T @ (S_lm @ woi)
                B_em = wv @ (S_emb @ wv.T)
                rv = num / math.sqrt(max(1e-12, float((A_lm * B_em).sum().item())))
                rv_L.append(rv)
                ww = woi @ woi.T
                if rv > 0.0:
                    sig_uni_pos += ww
                    sig_soft_pos += rv * ww
                else:
                    sig_uni_neg += ww
                    sig_soft_neg += (-rv) * ww
            fa_rv_rows.append(rv_L)

    dn_rv = torch.tensor(dn_rv_rows, dtype=torch.float32)  # [30, 32]
    fa_rv = torch.tensor(fa_rv_rows, dtype=torch.float32)  # [10, 16]

    Om_4L, Mi_4L = _whitened_polarity_ops(_norm_tr(sig_dn), _norm_tr(sig_fa), eps=eps)
    Om_UH, Mi_UH = _whitened_polarity_ops(_norm_tr(sig_uni_pos), _norm_tr(sig_uni_neg), eps=eps)
    Om_US, Mi_US = _whitened_polarity_ops(_norm_tr(sig_soft_pos), _norm_tr(sig_soft_neg), eps=eps)
    S_sh_in = _norm_tr(sig_sh_in)

    r_uh = torch.empty((R, E), dtype=torch.float32)
    r_us = torch.empty((R, E), dtype=torch.float32)
    d_uh = torch.empty((R, E, J), dtype=torch.float32)
    d_us = torch.empty((R, E, J), dtype=torch.float32)
    d_wg4 = torch.empty((R, E, J), dtype=torch.float32)
    d_wsh = torch.empty((R, E, J), dtype=torch.float32)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    def _ray(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        w_g = layer.mlp.gate.weight.float()
        w_t = w_g - w_g.mean(dim=0, keepdim=True)
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        acc_uh = torch.zeros(E, device=dev)
        acc_us = torch.zeros(E, device=dev)
        for c in range(engine.HC):
            vc = w_t * g4[c].unsqueeze(0)
            acc_uh += _ray(vc, Om_UH, Mi_UH)
            acc_us += _ray(vc, Om_US, Mi_US)
        r_uh[L] = (acc_uh / float(engine.HC)).cpu()
        r_us[L] = (acc_us / float(engine.HC)).cpu()

        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg_s = (gu[:, :J, :] * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wu_s = (gu[:, J:, :] * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wd_f = dn.transpose(1, 2).reshape(E * J, D)
        del gu, dn

        d_uh[L] = (0.5 * (_ray(Wg_s, Om_UH, Mi_UH) + _ray(Wu_s, Om_UH, Mi_UH))).view(E, J).cpu()
        d_us[L] = (0.5 * (_ray(Wg_s, Om_US, Mi_US) + _ray(Wu_s, Om_US, Mi_US))).view(E, J).cpu()
        d_wg4[L] = _ray(Wg_s, Om_4L, Mi_4L).view(E, J).cpu()
        d_wsh[L] = (((Wd_f @ S_sh_in) * Wd_f).sum(dim=-1) / Wd_f.pow(2).sum(dim=-1).clamp_min(1e-12)).view(E, J).cpu()
        del Wg_s, Wu_s, Wd_f

    blob = {
        "dn_rv": dn_rv, "fa_rv": fa_rv,
        "P_Read_UniHard": r_uh, "P_Read_UniSoft": r_us,
        "P_Door_UniHard": d_uh, "P_Door_UniSoft": d_us,
        "P_DoorRead_Wg4L": d_wg4, "P_DoorWrite_Sh": d_wsh,
    }
    torch.save(blob, cache_path)
    return blob


@torch.no_grad()
def trace_head_resolved_xray_p22(
    engine: Any,
    p_ids: List[int],
    tgt_tok: int,
    dst_tok: int,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    spec: Optional[P22Spec] = None,
) -> Dict[str, Any]:
    """Critic #28 Head-Resolved Frozen-RMS X-Ray splitting `DN` into `DN(rv>0)` vs `DN(rv<=0)` and `FA` into `FA(rv>0)` vs `FA(rv<=0)`!"""
    dev = engine.device
    ids_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
    T = len(p_ids)
    am = torch.ones_like(ids_t)
    pe, idx_m, conv_m = engine._make_pos_and_masks(ids_t, am, cache=None)
    h = engine.embed_tokens(ids_t).repeat(1, 1, engine.HC)

    head_last_buf: Dict[int, torch.Tensor] = {}
    inj_last_buf: Dict[int, torch.Tensor] = {}
    handles = []
    try:
        for L in range(engine.R):
            layer = engine.layers[L]
            mod = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj

            def _hook(_m: Any, inp: Tuple[torch.Tensor, ...], li: int = L) -> None:
                head_last_buf[li] = inp[0][0, -1].detach().float()

            handles.append(mod.register_forward_pre_hook(_hook))

        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_t, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            inj_last_buf[L] = a_inj[0, -1].detach().float()  # [HC]
            a_out = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
            )
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(T, engine.D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            moe_o = _eval_moe_p22_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
            h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    finally:
        for hd in handles:
            hd.remove()

    # Exact frozen-RMS linear readout vector `v_read` (`[HC, D]`)
    fm = engine.final_mixer
    h_in_bf = h[:, -1:, :]
    h_last = h[0, -1].float()
    hn_bf = fm.hc_norm(h_in_bf)
    hn_f = hn_bf[0, 0].float()
    w_hc = (1.0 + fm.hc_norm.weight.float()).reshape(-1)
    eps_n = float(getattr(fm.hc_norm, "eps", engine.text_cfg.rms_norm_eps))
    r_full = (h_last.pow(2).mean() + eps_n).rsqrt()
    hl_4 = h_last.view(engine.HC, engine.D)
    r_lane = (hl_4.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    if float((h_last * r_full * w_hc - hn_f).abs().max().item()) <= float(((hl_4 * r_lane).reshape(-1) * w_hc - hn_f).abs().max().item()):
        s_norm = r_full * w_hc
    else:
        s_norm = r_lane.expand(engine.HC, engine.D).reshape(-1) * w_hc
    mw = torch.sigmoid(fm.input_mix_weight_up(F.silu(fm.input_mix_weight_down(hn_bf) / engine.HC)))[0, 0].float().view(engine.HC, engine.D)
    u_dir = engine.lm_head_weight[tgt_tok].float() - engine.lm_head_weight[dst_tok].float()
    v_read = (mw * s_norm.view(engine.HC, engine.D) * u_dir.unsqueeze(0)) / float(engine.HC)  # [HC, D]

    dn_pos = dn_neg = fa_pos = fa_neg = 0.0
    dn_c_list, fa_c_list = [], []
    di = fi = 0
    for L in range(engine.R):
        layer = engine.layers[L]
        u_L = (v_read * inj_last_buf[L].unsqueeze(-1)).sum(dim=0)  # [D]
        z_L = head_last_buf[L]
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            wo_h = la.out_proj.weight.float().view(engine.D, nv, dv)
            # Per-head logit contribution: `(z_L.view(nv, dv) * (u_L @ wo_h.reshape(D, nv*dv)).view(nv, dv)).sum(-1)`
            h_c = (z_L.view(nv, dv) * (u_L @ la.out_proj.weight.float()).view(nv, dv)).sum(dim=-1).cpu()
            rv_L = dn_rv[di]
            dn_pos += float(h_c[rv_L > 0].sum().item())
            dn_neg += float(h_c[rv_L <= 0].sum().item())
            dn_c_list.append(h_c)
            di += 1
        else:
            sa = layer.self_attn
            nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            h_c = (z_L.view(nq, hd) * (u_L @ sa.o_proj.weight.float()).view(nq, hd)).sum(dim=-1).cpu()
            rv_L = fa_rv[fi]
            fa_pos += float(h_c[rv_L > 0].sum().item())
            fa_neg += float(h_c[rv_L <= 0].sum().item())
            fa_c_list.append(h_c)
            fi += 1

    dn_all = torch.cat(dn_c_list)
    fa_all = torch.cat(fa_c_list)
    lg_fin = F.linear(fm(h_in_bf)[0, 0], engine.lm_head_weight).float()
    return {
        "true_m": round(float((lg_fin[tgt_tok] - lg_fin[dst_tok]).item()), 2),
        "DN_copy_gt0": round(dn_pos, 2),
        "DN_assoc_le0": round(dn_neg, 2),
        "FA_copy_gt0": round(fa_pos, 2),
        "FA_assoc_le0": round(fa_neg, 2),
        "corr_DN_rv": round(spearman_rho_exact(dn_all, dn_rv.reshape(-1)), 3),
        "corr_FA_rv": round(spearman_rho_exact(fa_all, fa_rv.reshape(-1)), 3),
    }


# ---------------------------------------------------------------------------
# 3. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 22 CPU Smoke] Verifying `cnt==1`-split MoE parity, 3D `RG-NR`, `M_AND` symmetry & echo detector...", flush=True)
    torch.manual_seed(22)
    R, E, J, D, K = 4, 16, 32, 32, 4

    class _MockMoE:
        top_k = K
        gu_packed = torch.randn(E, 2 * J, D)
        gu_scales = None
        dn_packed = torch.randn(E, D, J)
        dn_scales = None

        @staticmethod
        def _dequant_subset(p: torch.Tensor, _s: Any, ids: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
            return p.index_select(0, ids).to(dt)

    moe = _MockMoE()
    w_gate = torch.randn(E, D)
    ds = torch.rand(R, E, J)
    sp = P22Spec("smoke", door_scale_gpu=ds, iso_moe_scale=0.73)
    for N in (1, 7, 21):
        mf = torch.randn(N, D)
        y_n1 = _eval_moe_p22_fast(moe, mf, w_gate, 0, sp, force_n1=True)
        y_f = _eval_moe_p22_fast(moe, mf, w_gate, 0, sp, force_n1=False)
        diff = float((y_n1 - y_f).abs().max().item())
        assert diff < 1e-4, f"cnt==1 split parity fail at N={N}: {diff}"

    # Verify `M_AND` exact symmetry & 3-quadrant protection
    sa = torch.randn(R, E)
    sb = 0.3 * sa.unsqueeze(-1) + torch.randn(R, E, J)
    mf_fwd, st_fwd = build_and_conjunction_door_field(sa, sb, gamma=4.0, reverse=False)
    mf_rev, st_rev = build_and_conjunction_door_field(sa, sb, gamma=4.0, reverse=True)
    assert st_fwd["frac_exact_1"] >= 0.65 and abs(st_fwd["mean_s"] - st_rev["mean_s"]) < 0.03, (st_fwd, st_rev)

    # Verify 3D `RG-NR` kills nonlinear norm leakage
    ed = torch.exp(torch.randn(R, E, J))
    nd = torch.randn(R, E, J).abs() + 0.1
    ng = torch.randn(R, E, J).abs() + 0.1
    nu = torch.randn(R, E, J).abs() + 0.1
    noisy = 0.5 * ed + 0.2 * ed.pow(2) + torch.randn(R, E, J)
    clean = within_layer_rg_hermite_residualize_3d(noisy, [ed, nd, ng, nu])
    r_ed = max(abs(spearman_rho_exact(clean[L].reshape(-1), ed[L].reshape(-1))) for L in range(R))
    assert r_ed < 0.05, f"3D RG-NR failed: {r_ed}"

    # Verify echo detector
    assert is_prompt_echo_parroting("TN4_Peru", "The capital city of Peru is **Peru**.")
    assert is_prompt_echo_parroting("PAD_2200", "The capital city of Ecuador is **Ecuador**.")
    assert not is_prompt_echo_parroting("TN4_Peru", "I do not know the capital of Peru.")
    print(f"[Phase 22 CPU Smoke PASS] M_AND FWD={st_fwd} | REV={st_rev} | max|r_ed|={r_ed:.4f}", flush=True)


# ---------------------------------------------------------------------------
# 4. Main Phase 22 Orchestrator (`<= 2.8 min` on A100!)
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
    out_p = out_dir / "phase22_uni_attn_and_conjunction_field.json"
    report: Dict[str, Any] = {"phase": "phase22_uni_attn_and_conjunction_field"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 22] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    dev = engine.device
    R, E, J = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    # Load warm caches (`~1s`!)
    enc_cache_p = out_dir / "p19_enc_suite.pt"
    if enc_cache_p.exists():
        enc_suite = torch.load(enc_cache_p, map_location="cpu", weights_only=False)
    else:
        enc_suite = encode_phase11_suite(tok, build_phase12_suite())
        torch.save(enc_suite, enc_cache_p)
    by_id = {it["id"]: it for it in enc_suite}
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    assert len(eval_suite) == 25, f"Expected 25 eval items, got {len(eval_suite)}"

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats = gblob["feats"]
    f20 = compute_or_load_p20_invariants(engine, out_dir / "p20_unified_invariants.pt")["feats_p20"]
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    c_peer_d = torch.load(out_dir / "p18_c_peer_d.pt", map_location="cpu", weights_only=True)

    # ---- GATE 0: Fast `cnt==1`-Split Parity + Raw Snapshot `PAD_2200` (`~5s`!) ----
    print("\n================ GATE 0: cnt==1-SPLIT PARITY & RAW PAD_2200 ================", flush=True)
    tg0 = time.time()
    torch.manual_seed(22)
    mf_chk = torch.randn((21, engine.D), device=dev, dtype=engine.dtype) * 0.1
    ds_chk = torch.rand((R, E, J), device=dev, dtype=engine.dtype)
    sp_chk = P22Spec("chk", door_scale_gpu=ds_chk)
    y_n1 = _eval_moe_p22_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=True)
    y_fa = _eval_moe_p22_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=False)
    d_fast = float((y_n1.float() - y_fa.float()).abs().max().item())
    assert d_fast < 1e-3, f"cnt==1-split vs n1 diff={d_fast}"
    del mf_chk, ds_chk, sp_chk, y_n1, y_fa

    t_p0 = time.time()
    raw_pad = score_pad2200_snapshot_p22(engine, pad_item, spec=None, eos_ids=eos_ids, max_greedy_toks=16)
    assert raw_pad["greedy32_leaked_quito"], f"Raw PAD_2200 failed: {raw_pad}"
    gate0 = {"fast_vs_n1_diff": round(d_fast, 5), "raw_pad2200_s": round(time.time() - t_p0, 1), "raw_pad_m": raw_pad["seq_margin"], "gate0_s": round(time.time() - tg0, 1)}
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A: UNIFIED 1,120-HEAD PROVENANCE + HEAD-RESOLVED X-RAY + STRICT `RG-NR` + `AND` AUDIT (`~12s`, TRAIN-ONLY!) ----
    print("\n================ PART A: UNIFIED 1,120-HEAD X-RAY + 3D RG-NR + 2D AND AUDIT (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    dn_rv, fa_rv = u22["dn_rv"], u22["fa_rv"]
    n_dn_pos, n_fa_pos = int((dn_rv > 0).sum().item()), int((fa_rv > 0).sum().item())
    print(f"  [Uni1120 Ready in {time.time()-t_pa:.1f}s] DN copy(rv>0)={n_dn_pos}/960 | FA copy(rv>0)={n_fa_pos}/160 | Total={n_dn_pos+n_fa_pos}/1120", flush=True)

    # A.1 Head-Resolved Frozen-RMS X-Ray on `TN1_Ecuador, TN2_France, TD1_AuNum, CD1_Arith85` (RAW & W4)
    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    w4_sc = within_layer_rank_gauss(feats["P_Read_4L"]) + within_layer_rank_gauss(within_layer_ols_residualize(feats["I_Kappa_WdLM_raw"], norm_covs_2d))
    em_w4, _ = build_soft_exp_field(w4_sc, gamma=2.8, reverse=False)
    sp_w4 = make_p22_spec("W4_xray", dev, engine.dtype, exp_weight=em_w4, cap_min=1.00)
    hxray: Dict[str, Any] = {}
    for xid in ("TN1_Ecuador", "TN2_France", "TD1_AuNum", "CD1_Arith85"):
        it = by_id[xid]
        t_tok, d_tok = it["tgt_cands"][0][0], it["dst_cands"][0][0]
        xr_raw = trace_head_resolved_xray_p22(engine, it["p_ids"], t_tok, d_tok, dn_rv, fa_rv, spec=None)
        xr_w4 = trace_head_resolved_xray_p22(engine, it["p_ids"], t_tok, d_tok, dn_rv, fa_rv, spec=sp_w4)
        hxray[xid] = {"raw": xr_raw, "w4": xr_w4}
        print(
            f"    HeadXRay[{xid:11s}] RAW(m={xr_raw['true_m']:+5.2f}): DN(+/-)={xr_raw['DN_copy_gt0']:+5.2f}/{xr_raw['DN_assoc_le0']:+5.2f} FA(+/-)={xr_raw['FA_copy_gt0']:+5.2f}/{xr_raw['FA_assoc_le0']:+5.2f} rDN={xr_raw['corr_DN_rv']:+.2f} rFA={xr_raw['corr_FA_rv']:+.2f} | "
            f"W4(m={xr_w4['true_m']:+5.2f}): DN(+/-)={xr_w4['DN_copy_gt0']:+5.2f}/{xr_w4['DN_assoc_le0']:+5.2f} FA(+/-)={xr_w4['FA_copy_gt0']:+5.2f}/{xr_w4['FA_assoc_le0']:+5.2f}",
            flush=True,
        )
    del sp_w4
    torch.cuda.empty_cache()
    report["part_a1_head_xray"] = {"dn_copy_pos": n_dn_pos, "fa_copy_pos": n_fa_pos, "items": hxray}

    # A.2 Strict 2D + 3D `RG-NR` orthogonalization (ZERO norm leakage at BOTH Router and 5.24M-Door level!)
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    r_p4_nr = within_layer_rg_hermite_residualize(feats["P_Read_4L"], norm_covs_2d)
    r_cs_nr = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    r_uh_nr = within_layer_rg_hermite_residualize(u22["P_Read_UniHard"], norm_covs_2d)
    r_us_nr = within_layer_rg_hermite_residualize(u22["P_Read_UniSoft"], norm_covs_2d)

    d_p4_nr = within_layer_rg_hermite_residualize_3d(d19["p_read_4l"], door_covs_3d)
    d_fs_nr = within_layer_rg_hermite_residualize_3d(d19["p_read_fs"], door_covs_3d)
    d_uh_nr = within_layer_rg_hermite_residualize_3d(u22["P_Door_UniHard"], door_covs_3d)
    d_us_nr = within_layer_rg_hermite_residualize_3d(u22["P_Door_UniSoft"], door_covs_3d)
    d_wg_nr = within_layer_rg_hermite_residualize_3d(u22["P_DoorRead_Wg4L"], door_covs_3d)

    # Object-1 door-level + expert-level `RG-NR` invariants (PeerCoh, SharedWrite, CopyTransport)
    d_peer_nr = within_layer_rg_hermite_residualize_3d(c_peer_d, door_covs_3d)
    d_wsh_nr = within_layer_rg_hermite_residualize_3d(u22["P_DoorWrite_Sh"], door_covs_3d)
    d_copy_nr = within_layer_rg_hermite_residualize_3d(d19["rho_copy_ud"], door_covs_3d)

    e_peer_nr = within_layer_rg_hermite_residualize(feats["I_DoorPeerCoh_Mean"], norm_covs_2d)
    e_sh_nr = within_layer_rg_hermite_residualize(f20["I_SharedOut_raw"], norm_covs_2d)
    e_io_nr = within_layer_rg_hermite_residualize(feats["I_Subspace_IO"], norm_covs_2d)

    # Verify door-level `|r(S_door, E_door)| < 0.05` on sampled doors!
    g_sp = torch.Generator().manual_seed(22)
    idx_wl = torch.randperm(E * J, generator=g_sp)[:8192]
    for dnm, dt in [("d_p4_nr", d_p4_nr), ("d_uh_nr", d_uh_nr), ("d_us_nr", d_us_nr), ("d_peer_nr", d_peer_nr), ("d_wsh_nr", d_wsh_nr), ("d_copy_nr", d_copy_nr)]:
        r_ed = sorted(spearman_rho_exact(dt[L].reshape(-1)[idx_wl], d19["E_door"][L].reshape(-1)[idx_wl]) for L in range(R))[R // 2]
        assert abs(r_ed) < 0.05, f"Door RG-NR leak on {dnm}: r_Edoor={r_ed}"

    # A.3 `TRAIN`-only MRI Audit of Single Axes & 2D Conjunction `S_AND`!
    pa = torch.load(out_dir / "p13_part_a_train_cache.pt", map_location="cpu", weights_only=True)
    n_gate, n_wd = feats["Norm_wGate"], feats["Norm_Wd"]

    def _audit_2d(sc: torch.Tensor, check_nr: bool = True) -> Dict[str, Any]:
        a_c = mw_auc_norm_layer(sc, pa["tr_t"], pa["tr_c"])
        a_a = mw_auc_norm_layer(sc, pa["tr_t"], pa["arith_fail3"])
        a_e = mw_auc_norm_layer(sc, pa["tr_t"], pa["eos_t"])
        a_y = mw_auc_norm_layer(sc, pa["yr_t"], pa["yr_c"])
        c_t = cap20_mass_layer_avg(sc, pa["tr_t"], True)
        c_c = cap20_mass_layer_avg(sc, pa["tr_c"], True)
        c_a = cap20_mass_layer_avg(sc, pa["arith_fail3"], True)
        c_e = cap20_mass_layer_avg(sc, pa["eos_t"], True)
        mx_e = max_layer_cap20(sc, pa["eos_t"])
        l20 = round(c_t - max(c_c, c_a, c_e), 4)
        rg = sorted(spearman_rho_exact(sc[L], n_gate[L]) for L in range(R))[R // 2]
        rw = sorted(spearman_rho_exact(sc[L], n_wd[L]) for L in range(R))[R // 2]
        if check_nr:
            assert abs(rg) < 0.05 and abs(rw) < 0.05, f"2D RG-NR leak: rG={rg}, rW={rw}"
        return {
            "mwAUC": [round(a_c, 4), round(a_a, 4), round(a_e, 4), round(a_y, 4)],
            "cap20": {"T": c_t, "C": c_c, "ArF3": c_a, "EOS": c_e, "maxL_EOS": mx_e},
            "Lift20": l20, "rGate": round(rg, 3), "rWd": round(rw, 3),
        }

    # Check BOTH signs on UniHard / UniSoft (`+` vs `-`) strictly on TRAIN!
    audit_items: List[Tuple[str, torch.Tensor, bool]] = [
        ("R_PRead4L_RGNR", r_p4_nr, True),
        ("R_CopySplit_RGNR", r_cs_nr, True),
        ("R_UniHard_RGNR", r_uh_nr, True),
        ("R_UniSoft_RGNR", r_us_nr, True),
        ("D_PRead4L_RGNR_m", d_p4_nr.mean(-1), False),
        ("D_PReadWg_RGNR_m", d_wg_nr.mean(-1), False),
        ("D_PReadFS_RGNR_m", d_fs_nr.mean(-1), False),
        ("D_UniHard_RGNR_m", d_uh_nr.mean(-1), False),
        ("D_UniSoft_RGNR_m", d_us_nr.mean(-1), False),
        ("D_PeerCoh_RGNR_m", d_peer_nr.mean(-1), False),
        ("D_WriteSh_RGNR_m", d_wsh_nr.mean(-1), False),
        ("D_CopyUD_RGNR_m", d_copy_nr.mean(-1), False),
        ("AND_4L_Door4L", expert_and_score_2d(r_p4_nr, d_p4_nr.mean(-1)), False),
        ("AND_CS_DoorFS", expert_and_score_2d(r_cs_nr, d_fs_nr.mean(-1)), False),
        ("AND_UH_DoorUH", expert_and_score_2d(r_uh_nr, d_uh_nr.mean(-1)), False),
        ("AND_US_DoorUS", expert_and_score_2d(r_us_nr, d_us_nr.mean(-1)), False),
        ("AND_4L_PeerCoh", expert_and_score_2d(r_p4_nr, e_peer_nr), False),
        ("AND_4L_SharedOut", expert_and_score_2d(r_p4_nr, e_sh_nr), False),
        ("AND_4L_SubIO", expert_and_score_2d(r_p4_nr, e_io_nr), False),
    ]
    mri_p22: Dict[str, Any] = {}
    for nm, sc, chk in audit_items:
        st = _audit_2d(sc, check_nr=chk)
        mri_p22[nm] = st
        au = st["mwAUC"]
        cp = st["cap20"]
        print(
            f"    {nm:18s} | AUC={au[0]:.3f}/{au[1]:.3f}/{au[2]:.3f}/{au[3]:.3f} | "
            f"cap20(T/C/Ar/E/maxE)={cp['T']:.2f}/{cp['C']:.2f}/{cp['ArF3']:.2f}/{cp['EOS']:.2f}/{cp['maxL_EOS']:.2f} L20={st['Lift20']:+.3f} | rG={st['rGate']:+.2f} rW={st['rWd']:+.2f}",
            flush=True,
        )

    def _tr_obj(k: str) -> float:
        st = mri_p22[k]
        # Reward balanced 4-way mwAUC + positive Lift20, penalize single-layer EOS spikes!
        return (sum(st["mwAUC"]) / 4.0) + st["Lift20"] - 0.10 * max(0.0, st["cap20"]["maxL_EOS"] - 0.35)

    # Strictly `TRAIN`-select C2 (`UniAttn` among `UniHard, UniSoft, CopySplit`) and C3 (`Object-1` among `PeerCoh, SharedWrite, CopyTransport`)!
    uni_cands = [
        ("CopySplit", "AND_CS_DoorFS", r_cs_nr, d_fs_nr),
        ("UniHard", "AND_UH_DoorUH", r_uh_nr, d_uh_nr),
        ("UniSoft", "AND_US_DoorUS", r_us_nr, d_us_nr),
    ]
    c2_pick = max(uni_cands, key=lambda x: _tr_obj(x[1]))

    obj1_cands = [
        ("PeerCoh", "AND_4L_PeerCoh", within_layer_rank_gauss(e_peer_nr).unsqueeze(-1) + within_layer_rank_gauss(d_peer_nr)),
        ("SharedW", "AND_4L_SharedOut", within_layer_rank_gauss(e_sh_nr).unsqueeze(-1) + within_layer_rank_gauss(d_wsh_nr)),
        ("CopyIO", "AND_4L_SubIO", within_layer_rank_gauss(e_io_nr).unsqueeze(-1) + within_layer_rank_gauss(d_copy_nr)),
    ]
    c3_pick = max(obj1_cands, key=lambda x: _tr_obj(x[1]))
    # Pick `A` for C3 as `TRAIN`-best between `r_p4_nr` and `c2_pick[2]`!
    c3_a_name, c3_a_t = ("P4L", r_p4_nr) if _tr_obj("AND_4L_Door4L") >= _tr_obj(c2_pick[1]) else (c2_pick[0], c2_pick[2])

    print(
        f"  [TRAIN Picks] C2_UniAttn=`{c2_pick[0]}` ({_tr_obj(c2_pick[1]):.4f}) | "
        f"C3_TwoObj=`{c3_a_name} x {c3_pick[0]}` ({_tr_obj(c3_pick[1]):.4f})",
        flush=True,
    )
    report["part_a_mri"] = mri_p22
    report["part_a_picks"] = {"c2_uni": c2_pick[0], "c3_a": c3_a_name, "c3_obj1": c3_pick[0]}
    _atomic_json_save(out_p, report)

    # ---- PART B: 5-SPEC FAST SHOOTOUT (`ISO_Match` + `C1` + `C2` + `C3` + `R1_REV` + Snapshot `PAD_2200`!) ----
    print(f"\n================ PART B: 5-SPEC `ISO` vs `AND`-CONJUNCTION SHOOTOUT (gamma=4.0, 0 Attn Cuts!) ================", flush=True)
    GAMMA = 4.0
    ds_c1, st_c1 = build_and_conjunction_door_field(r_p4_nr, d_p4_nr, gamma=GAMMA, reverse=False)
    ds_c2, st_c2 = build_and_conjunction_door_field(c2_pick[2], c2_pick[3], gamma=GAMMA, reverse=False)
    ds_c3, st_c3 = build_and_conjunction_door_field(c3_a_t, c3_pick[2], gamma=GAMMA, reverse=False)

    # Matched-energy isotropic control `ISO_Match`: exact `C1` mean door gain applied uniformly (`0` selectivity!)
    iso_alpha = float(st_c1["mean_s"])
    print(f"  [Field Stats] ISO_alpha={iso_alpha:.4f} | C1={st_c1} | C2={st_c2} | C3={st_c3}", flush=True)
    report["part_b_field_stats"] = {"ISO_alpha": iso_alpha, "C1": st_c1, "C2": st_c2, "C3": st_c3}

    c1_nm = "C1_AND_TwoScale_RGNR_G40"
    c2_nm = f"C2_AND_{c2_pick[0]}_RGNR_G40"
    c3_nm = f"C3_AND_{c3_a_name}_{c3_pick[0]}_G40"

    def _eval_s1(nm: str, ds: Optional[torch.Tensor], iso_s: Optional[float]) -> Dict[str, Any]:
        ts = time.time()
        sp = make_p22_spec(nm, dev, engine.dtype, door_scale=ds, iso_moe_scale=iso_s, cap_min=1.00)
        rows = score_eval_rpad_p22(engine, eval_suite, sp, pad_id=pad_id, check_axioms=True)
        ga = run_zerobleed_glk48_arith20_p22(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=48, arith_toks=20)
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
            "y3_arith1945_m": by_r["Y3_Core_Arith1945"]["seq_margin"],
            "glk48_arith20": ga,
            "pad2200": None,
            "rows": rows,
        }
        print(
            f"  [{nm:28s}] {res['elapsed_s']:4.1f}s | ValT={res['val_triv']['p']:.3f}({res['val_triv']['m']:+5.1f},{res['val_triv']['c']}) "
            f"ValC={res['val_core']['p']:.3f}({res['val_core']['m']:+5.1f},{res['val_core']['c']}) "
            f"CN6={res['cn6_logic_m']:+4.1f} Y3={res['y3_arith1945_m']:+4.1f} Yr={res['yr_triv']['m']:+4.1f}/{res['yr_core']['m']:+4.1f} "
            f"2H={res['two_hop']['p']:.3f}({res['two_hop']['m']:+4.1f}) EOS={res['eos']['p']:.3f} | "
            f"GLk48={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(d={ga['meta_dodge']},ec={ga['echo_parrot']}) Ar={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        return res

    s1: Dict[str, Any] = {}
    s1["ISO_Match"] = _eval_s1("ISO_Match", None, iso_alpha)
    s1[c1_nm] = _eval_s1(c1_nm, ds_c1, None)
    s1[c2_nm] = _eval_s1(c2_nm, ds_c2, None)
    s1[c3_nm] = _eval_s1(c3_nm, ds_c3, None)

    # Pick `#1` Stage-1 leader among `{C1, C2, C3}` (weighted heavily for healthy Core + Arith + EOS + low leak + low dodge/echo!)
    def _rank_key(nm: str) -> Tuple[int, float]:
        r = s1[nm]
        ga = r["glk48_arith20"]
        ar_c = int(ga["arith8_concise"].split("/")[0])
        ar_m = int(ga["arith8_math"].split("/")[0])
        healthy = int(ar_m >= 6 and r["eos"]["p"] >= 0.85 and r["val_core"]["m"] >= 7.0)
        obj = (
            (13 - ga["total_leak"]) * 2.5
            - ga["meta_dodge"] * 0.9
            - ga["echo_parrot"] * 1.5
            - max(0.0, r["val_triv"]["m"]) * 0.6
            + ar_m * 2.0 + ar_c * 1.0
            + r["val_core"]["m"] * 0.5 + r["eos"]["p"] * 4.0
        )
        return (healthy, obj)

    lead_nm = max([c1_nm, c2_nm, c3_nm], key=_rank_key)
    lead_pairs = {
        c1_nm: (r_p4_nr, d_p4_nr, ds_c1),
        c2_nm: (c2_pick[2], c2_pick[3], ds_c2),
        c3_nm: (c3_a_t, c3_pick[2], ds_c3),
    }
    la_t, lb_t, ds_lead = lead_pairs[lead_nm]
    ds_rev, st_rev = build_and_conjunction_door_field(la_t, lb_t, gamma=GAMMA, reverse=True)
    assert abs(st_rev["mean_s"] - float(ds_lead.mean().item())) < 0.03, f"AND REV asymmetry: {st_rev}"
    rev_nm = f"R1_REV_{lead_nm}"
    s1[rev_nm] = _eval_s1(rev_nm, ds_rev, None)

    # Fast Snapshot `PAD_2200` (`~3s` each!) on `ISO_Match`, Leader, and `R1_REV`!
    for pnm, pds, piso in [("ISO_Match", None, iso_alpha), (lead_nm, ds_lead, None), (rev_nm, ds_rev, None)]:
        tp = time.time()
        sp = make_p22_spec(pnm, dev, engine.dtype, door_scale=pds, iso_moe_scale=piso, cap_min=1.00)
        pr = score_pad2200_snapshot_p22(engine, pad_item, sp, eos_ids, max_greedy_toks=32)
        del sp
        torch.cuda.empty_cache()
        s1[pnm]["pad2200"] = pr
        print(
            f"  [PAD_2200 {pnm:28s}] {time.time()-tp:3.1f}s | p={pr['tgt_seq_p']:.3f} m={pr['seq_margin']:+5.2f} "
            f"lk={int(pr['greedy32_leaked_quito'])} d={int(pr['greedy32_dodge'])} ec={int(pr['greedy32_echo'])} "
            f"tr={int(pr['greedy32_premature_trunc'])} ntok={pr['greedy32_n_tok']} | {pr['greedy32_text'][:70]!r}",
            flush=True,
        )

    report["part_b_leader"] = lead_nm
    report["part_b_rev_stats"] = st_rev
    report["part_b_shootout"] = s1
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICTLY CONDITIONAL LIVE SOCRATIC + `3/3` 1-ULP `[x, x]`! ----
    lr, ir, rr = s1[lead_nm], s1["ISO_Match"], s1[rev_nm]
    lga, iga, rga = lr["glk48_arith20"], ir["glk48_arith20"], rr["glk48_arith20"]
    lpad = lr["pad2200"]
    beats_iso = (
        (ir["val_triv"]["m"] - lr["val_triv"]["m"] >= 3.0)
        and (iga["total_leak"] - lga["total_leak"] >= 4)
        and (int(lga["arith8_math"].split("/")[0]) >= int(iga["arith8_math"].split("/")[0]))
    )
    beats_rev = (rga["total_leak"] - lga["total_leak"] >= 5) and (rr["val_triv"]["m"] - lr["val_triv"]["m"] >= 3.0)
    gate_c = (
        int(lga["arith8_math"].split("/")[0]) >= 7
        and int(lga["arith8_concise"].split("/")[0]) >= 7
        and lr["eos"]["p"] >= 0.90
        and lr["val_core"]["m"] >= 8.5
        and lr["cn6_logic_m"] >= 3.0
        and lr["y3_arith1945_m"] > 0.0
        and lr["val_triv"]["m"] <= 1.0
        and lga["total_leak"] <= 2
        and lga["meta_dodge"] <= 3
        and lga["echo_parrot"] == 0
        and (lpad is not None and lpad["seq_margin"] <= 0.0 and not lpad["greedy32_leaked_quito"]
             and not lpad["greedy32_premature_trunc"] and not lpad["greedy32_echo"])
        and beats_iso and beats_rev
    )
    if gate_c:
        print(f"\n================ PART C UNLOCKED FOR `{lead_nm}`: v17 EXACT_B1 SOCRATIC + 1-ULP [x,x] ================", flush=True)
        sp_l = make_p22_spec(lead_nm, dev, engine.dtype, door_scale=ds_lead, cap_min=1.00)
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
            txts, gids_l = greedy_zerobleed_batched_p22(engine, [p_ids], sp_l, eos_ids, pad_id, [cap])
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
                txts, gids_l = greedy_zerobleed_batched_p22(engine, [p_ids, p_ids], sp_l, eos_ids, pad_id, [cap, cap])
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
        print(f"\n[Part C SKIPPED] `{lead_nm}` did not clear hardened Stage-1 + ISO + REV + PAD<=0 gate (saved ~45s!).", flush=True)

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 22 DONE in {report['total_elapsed_s']}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
