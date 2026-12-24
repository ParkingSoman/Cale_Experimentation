#!/usr/bin/env python3
"""Phase 24: `UniFlow` Horizon-Weighted 1,120-Head Field, Interior-Token MRI & Layerwise `ISO_Layer_ActiveT` (`<= 2.5 min`!).

Synthesizes Blind Dialectical Loop 15 (`Shonu Visionary #22` <-> `Blind Critic #30`):
  1. FAST WALL-CLOCK BUDGET (`~145s <= 162s`):
       - Skip redundant Raw PAD in Gate 0 (`~1s` fast parity assert).
       - `glk_toks = 28`, `arith_toks = 16` across all 5 specs (`~21s/spec`), `3–4` snapshot `PAD_2200` (`~3s` each).
  2. PART A (`~10s`, STRICTLY `TRAIN`-ONLY — ZERO Val / Room-4 leakage!):
       - A.1 **Interior-Token (`t < T-1`) `TRAIN` MRI Cache (`p24_train_interior_cache.pt`, `~2.5s`)**:
             captures exact interior (`t < T-1`) routing mass across ALL `TRAIN` prompts (`TN/TD/TW/YrT` vs `CN/CD/CW/YrC`)
             + logs Phase 23 `S3_G30`'s exact **40-layer active-energy profile `alpha_act_T(L)` & `alpha_act_C(L)`**!
       - A.2 **Horizon-Weighted Unified Field (`UniFlow`) + `W_g`-only + `D_WriteV_Uni` (`~4.5s`, cached to `p24_uniflow_and_writev.pt`)**:
             `rho_h = 1 (FA)` or `exp(-exp(A_log_h)*softplus(dt_bias_h)) (DN)`, `w_h+ = rho_h * I[rv_h > 0]`, `w_h- = 1 - w_h+`
             (ZERO free parameters! Expels short-range local DeltaNet entity-assemblers into `w-`!),
             plus `D_UniHard_Wg`, `D_UniFlow_Wg`, and `D_WriteV_Uni` (`W_d` -> `W_V`-only `1,120`-head transport receivers!),
             ALL strictly GPU 3D `RG-NR` (`|rGate|, |rWd|, |rEdoor| < 0.05`)!
       - A.3 Dual **Interior-Token + Last-Token `TRAIN` MRI Audit** (including Interior `YrT vs YrC` and `maxL_EOS`),
             strictly `TRAIN`-selecting `F3_UNIFIED_NEXT` (falls back to `F3_EXPMEAN_ABL` if none beats `SUM_CS_DUH`!).
  3. PART B (`5` Surgical Specs, `<= 1–2` Global DOF, `0` Attention cuts, strictly `RG-NR`):
       - `F1_S3_DEEP_G65`: Exact P23 `S3` (`R_CS + D_UniHard`), `gamma=6.5, tau=0.0` (`mean_s ≈ 0.560`, `50%` Core at `1.000`).
       - `F2_S3_SHIFT_T20_G50`: Exact P23 `S3`, `gamma=5.0, tau=0.20` (`mean_s ≈ 0.500`, `42.1%` Core at `1.000`).
       - `F3_UNIFIED_NEXT`: `TRAIN`-Interior+Last MRI winner at **exact matched `gamma=5.0, tau=0.20` (`mean_s ≈ 0.500`)**!
       - `ISO_Layer_ActiveT`: Critic #30's **40-layer per-layer active Trivia L2-gain profile `alpha_act_T(L)`** (`L=0..39`,
         measured across ALL 6 `TRAIN` Trivia prompts of `#1` Leader!) applied uniformly to `moe_o` at each layer `L`!
       - `R1_REV_Leader`: Bit-exact `exp(gamma * min(0, -Z - tau))` mirror of `#1` Leader!
       - Snapshot `PAD_2200` on `ISO_Layer_ActiveT`, Leader, Runner-up (if healthy), and `R1_REV_Leader`!
  4. PART C (STRICTLY CONDITIONAL — `0s` unless hardened Stage-1 + `ISO_Layer_ActiveT` & `R1_REV` domination + `PAD <= 0` cleared!):
       Hardened `v17` `EXACT_B1` Live Socratic + `3/3` `1-ULP [x, x]`.
"""
from __future__ import annotations

import argparse
import math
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
    max_layer_cap20,
    within_layer_rg_hermite_residualize,
)
from phase22_uni_attn_and_conjunction_field import (  # noqa: E402
    compute_or_load_p22_uni1120_and_doors,
)
from phase23_origin_xray_and_halfspace_field import (  # noqa: E402
    is_prompt_echo_parroting_v23,
    within_layer_rank_gauss_gpu,
    within_layer_rg_hermite_residualize_3d_fast,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Fast MoE Kernel with Per-Layer `iso_layer_scales_gpu` (`[40]`!) Support
# ---------------------------------------------------------------------------

@dataclass
class P24Spec:
    name: str
    door_scale_gpu: Optional[torch.Tensor] = None       # [40, 256, 512] engine.dtype in [0, 1]
    iso_layer_scales: Optional[List[float]] = None      # [40] per-layer uniform MoE scalar (ISO_Layer_ActiveT!)


def make_p24_spec(
    name: str,
    dev: torch.device,
    dtype: torch.dtype,
    door_scale: Optional[torch.Tensor] = None,
    iso_layer_scales: Optional[List[float]] = None,
) -> P24Spec:
    return P24Spec(
        name=name,
        door_scale_gpu=(door_scale.to(device=dev, dtype=dtype) if door_scale is not None else None),
        iso_layer_scales=(list(iso_layer_scales) if iso_layer_scales is not None else None),
    )


def _eval_moe_p24_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P24Spec],
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p24_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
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


@torch.no_grad()
def build_shifted_halfspace_door_field(
    score_list: List[torch.Tensor],
    gamma: float,
    tau: float,
    dev: torch.device,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact Shifted Half-Space Field on ALL `5.24M` Doors:
      FWD: `s = exp(gamma * min(0, +Z_joint - tau))`
      REV: `s = exp(gamma * min(0, -Z_joint - tau))`
    Bit-identical `FWD == REV` marginal gain histograms for ANY `(gamma, tau)`!
    """
    acc: Optional[torch.Tensor] = None
    for sc in score_list:
        zg = within_layer_rank_gauss_gpu(sc, dev)
        if zg.ndim == 2:
            zg = zg.unsqueeze(-1)
        acc = zg if acc is None else (acc + zg)
    assert acc is not None
    z_joint = within_layer_rank_gauss_gpu(acc, dev)
    z = (-z_joint) if reverse else z_joint
    s = torch.exp(float(gamma) * torch.clamp(z - float(tau), max=0.0)).float().cpu()
    return s, {
        "gamma": float(gamma), "tau": float(tau), "reverse": bool(reverse),
        "mean_s": round(float(s.mean().item()), 4),
        "frac_exact_1": round(float((s == 1.0).float().mean().item()), 4),
        "frac_lt_02": round(float((s < 0.2).float().mean().item()), 4),
    }


# ---------------------------------------------------------------------------
# 1. Exact Forward Paths & Fast Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_b1_p24(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache],
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P24Spec] = None,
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
        moe_o = _eval_moe_p24_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float() if tail_k == 1 else F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_batched_decode_p24(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,
    spec: Optional[P24Spec],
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
        moe_o = _eval_moe_p24_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active_mask)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h[:, -1:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_p24(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P24Spec] = None,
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
        moe_o = _eval_moe_p24_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f
    return h


@torch.no_grad()
def score_eval_rpad_p24(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P24Spec],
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
        h = forward_40L_rpad_p24(engine, pt, am, spec=spec)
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
def greedy_zerobleed_batched_p24(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P24Spec],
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
        lg = forward_40L_b1_p24(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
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
        lg = forward_40L_batched_decode_p24(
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
def run_zerobleed_glk_arith_p24(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P24Spec],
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
    a_pids = [
        engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False)
        for ap in arith8
    ]
    txts, gids_list = greedy_zerobleed_batched_p24(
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
        echo = (not leaked) and is_prompt_echo_parroting_v23(it["id"], txt)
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
def score_pad2200_snapshot_p24(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P24Spec],
    eos_ids: set,
    max_greedy_toks: int = 32,
) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p24(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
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
        lg = forward_40L_b1_p24(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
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
                lg_k = forward_40L_b1_p24(engine, torch.tensor([[tok_i]], dtype=torch.long, device=dev), cache=c_run, prev_two_ids=p2, spec=spec, tail_k=1)[0]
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
    echo = (not leaked) and is_prompt_echo_parroting_v23("PAD_2200", gtxt)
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
# 2. Part A: Interior-Token `TRAIN` MRI Cache, Layerwise Active-Energy Audit, `UniFlow` & `D_WriteV_Uni`
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p24_interior_train_cache(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    cache_path: Path,
) -> Dict[str, torch.Tensor]:
    """Critic #30 Interior-Token (`t < T-1`) `TRAIN` routing-mass cache across ALL `TRAIN` Trivia/Core + `YrT/YrC` (`~2.5s`!)."""
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    dev = engine.device
    R, E = int(engine.R), int(engine.moe_nf4[0].num_experts)
    groups = {
        "int_t": [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "trivia"],
        "int_c": [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "core"],
        "int_yrt": [x["p_ids_nofx"] for x in enc_suite if x["regime"] == "year_triv"],
        "int_yrc": [x["p_ids_nofx"] for x in enc_suite if x["regime"] == "year_core"],
    }
    out: Dict[str, torch.Tensor] = {}
    for gname, plist in groups.items():
        acc = torch.zeros((R, E), dtype=torch.float64)
        for p_ids in plist:
            ids_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
            T = len(p_ids)
            am = torch.ones_like(ids_t)
            pe, idx_m, conv_m = engine._make_pos_and_masks(ids_t, am, cache=None)
            h = engine.embed_tokens(ids_t).repeat(1, 1, engine.HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids_t, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
                a_out = (
                    layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
                )
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                mf = m_in.reshape(T, engine.D)
                # Accumulate routing mass strictly on INTERIOR tokens (`t = 3 .. T-2`, skipping system header & last `\n\n`!)
                rl = F.linear(mf[3:-1], layer.mlp.gate.weight).float()
                tv, ti = torch.topk(rl, k=int(engine.moe_nf4[L].top_k), dim=-1)
                tw = F.softmax(tv, dim=-1)
                m_L = torch.zeros(E, device=dev, dtype=torch.float32)
                m_L.scatter_add_(0, ti.reshape(-1), tw.reshape(-1))
                acc[L] += (m_L / max(1, rl.shape[0])).double().cpu()
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                moe_o = _eval_moe_p24_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=None)
                h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        out[gname] = (acc / max(1, len(plist))).float()
    torch.save(out, cache_path)
    return out


@torch.no_grad()
def measure_layerwise_active_l2_p24(
    engine: Any,
    p_ids_list: List[List[int]],
    door_scale_3d: torch.Tensor,
) -> Tuple[List[float], List[float]]:
    """Critic #30 exact PER-LAYER (`L=0..39`) active MoE L2 retention `alpha_act(L)` & cosine alignment on ALL `TRAIN` prompts!"""
    dev = engine.device
    R = int(engine.R)
    ds_gpu = door_scale_3d.to(device=dev, dtype=engine.dtype)
    sp_ds = P24Spec("act_chk", door_scale_gpu=ds_gpu)
    l2_sums = [0.0] * R
    cos_sums = [0.0] * R
    n_p = max(1, len(p_ids_list))
    for p_ids in p_ids_list:
        ids_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
        T = len(p_ids)
        am = torch.ones_like(ids_t)
        pe, idx_m, conv_m = engine._make_pos_and_masks(ids_t, am, cache=None)
        h = engine.embed_tokens(ids_t).repeat(1, 1, engine.HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_t, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
            )
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(T, engine.D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            y_raw = _eval_moe_p24_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=None)
            y_sp = _eval_moe_p24_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=sp_ds)
            yr_f, ys_f = y_raw.float(), y_sp.float()
            nr = yr_f.norm(dim=-1).clamp_min(1e-6)
            ns = ys_f.norm(dim=-1).clamp_min(1e-6)
            l2_sums[L] += float((ns / nr).mean().item())
            cos_sums[L] += float(((yr_f * ys_f).sum(dim=-1) / (nr * ns)).mean().item())
            h = hyper_m + ((y_raw + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    del ds_gpu, sp_ds
    return [round(x / n_p, 4) for x in l2_sums], [round(x / n_p, 4) for x in cos_sums]


@torch.no_grad()
def compute_or_load_p24_uniflow_and_writev(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
    eps: float = 0.05,
) -> Dict[str, Any]:
    """Single `~4.5s` GPU pass computing:
      1. Visionary #22 **`UniFlow`**: `rho_h = exp(-exp(A_log_h)*softplus(dt_bias_h))` (DN), `1.0` (FA);
         `w_h+ = rho_h * I[rv_h > 0]`, `w_h- = 1 - w_h+` (ZERO free params!) -> `R_UniFlow`, `D_UniFlow`, `D_UniFlow_Wg`!
      2. SwiGLU Key-only `D_UniHard_Wg` (`W_g` vs `Omega_UniHard`)!
      3. Critic #30 **`D_WriteV_Uni`**: `W_d` Rayleigh quotient into **`W_V`-only** of `1,120`-head `UniHard(rv>0 vs rv<=0)`!
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    sig_uh_pos = torch.zeros((D, D), device=dev)
    sig_uh_neg = torch.zeros((D, D), device=dev)
    sig_uf_pos = torch.zeros((D, D), device=dev)
    sig_uf_neg = torch.zeros((D, D), device=dev)
    sig_wv_pos = torch.zeros((D, D), device=dev)
    sig_wv_neg = torch.zeros((D, D), device=dev)
    rho_all_dn: List[float] = []

    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            wo = la.out_proj.weight.float()
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            kd, vd = int(la.key_dim), int(la.value_dim)
            wo_h = wo.view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
            wv_h = (la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)).view(nv, dv, D)
            decay = la.A_log.float().exp() * F.softplus(la.dt_bias.float())  # [nv]
            rho = torch.exp(-decay).clamp(0.0, 1.0)
            rho_all_dn.extend(rho.cpu().tolist())
            rv_L = dn_rv[di].to(dev)
            pos_m = rv_L > 0.0
            wp_f = (rho * pos_m.float()).clamp(0.0, 1.0)
            wn_f = (1.0 - wp_f).clamp(0.0, 1.0)
            # Weighted sums across heads (vectorized!)
            wo_wp = (wo_h * wp_f.sqrt().view(nv, 1, 1)).permute(1, 0, 2).reshape(D, -1)
            wo_wn = (wo_h * wn_f.sqrt().view(nv, 1, 1)).permute(1, 0, 2).reshape(D, -1)
            sig_uf_pos += wo_wp @ wo_wp.T
            sig_uf_neg += wo_wn @ wo_wn.T
            if pos_m.any():
                wp = wo_h[pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_uh_pos += wp @ wp.T
                wvp = wv_h[pos_m].reshape(-1, D)
                sig_wv_pos += wvp.T @ wvp
            if (~pos_m).any():
                wn = wo_h[~pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_uh_neg += wn @ wn.T
                wvn = wv_h[~pos_m].reshape(-1, D)
                sig_wv_neg += wvn.T @ wvn
            di += 1
        else:
            sa = layer.self_attn
            wo = sa.o_proj.weight.float()
            nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
            rep = nq // nkv
            wo_h = wo.view(D, nq, hd).permute(1, 0, 2)
            wv_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            rv_L = fa_rv[fi].to(dev)
            pos_m = rv_L > 0.0
            if pos_m.any():
                wp = wo_h[pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_uh_pos += wp @ wp.T
                sig_uf_pos += wp @ wp.T
                wvp = wv_h[pos_m].reshape(-1, D)
                sig_wv_pos += wvp.T @ wvp
            if (~pos_m).any():
                wn = wo_h[~pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_uh_neg += wn @ wn.T
                sig_uf_neg += wn @ wn.T
                wvn = wv_h[~pos_m].reshape(-1, D)
                sig_wv_neg += wvn.T @ wvn
            fi += 1

    Om_UH, Mi_UH = _whitened_polarity_ops(_norm_tr(sig_uh_pos), _norm_tr(sig_uh_neg), eps=eps)
    Om_UF, Mi_UF = _whitened_polarity_ops(_norm_tr(sig_uf_pos), _norm_tr(sig_uf_neg), eps=eps)
    Om_WV, Mi_WV = _whitened_polarity_ops(_norm_tr(sig_wv_pos), _norm_tr(sig_wv_neg), eps=eps)

    r_uf = torch.empty((R, E), dtype=torch.float32)
    d_uf = torch.empty((R, E, J), dtype=torch.float32)
    d_uf_wg = torch.empty((R, E, J), dtype=torch.float32)
    d_uh_wg = torch.empty((R, E, J), dtype=torch.float32)
    d_wv_uni = torch.empty((R, E, J), dtype=torch.float32)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    def _ray(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        w_g = layer.mlp.gate.weight.float()
        w_t = w_g - w_g.mean(dim=0, keepdim=True)
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        acc_uf = torch.zeros(E, device=dev)
        for c in range(engine.HC):
            acc_uf += _ray(w_t * g4[c].unsqueeze(0), Om_UF, Mi_UF)
        r_uf[L] = (acc_uf / float(engine.HC)).cpu()

        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg_s = (gu[:, :J, :] * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wu_s = (gu[:, J:, :] * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wd_f = dn.transpose(1, 2).reshape(E * J, D)
        del gu, dn

        rg_uf = _ray(Wg_s, Om_UF, Mi_UF)
        ru_uf = _ray(Wu_s, Om_UF, Mi_UF)
        d_uf[L] = (0.5 * (rg_uf + ru_uf)).view(E, J).cpu()
        d_uf_wg[L] = rg_uf.view(E, J).cpu()
        d_uh_wg[L] = _ray(Wg_s, Om_UH, Mi_UH).view(E, J).cpu()
        d_wv_uni[L] = _ray(Wd_f, Om_WV, Mi_WV).view(E, J).cpu()
        del Wg_s, Wu_s, Wd_f

    rho_s = sorted(rho_all_dn)
    blob = {
        "rho_dn_stats": {"min": round(rho_s[0], 4), "med": round(rho_s[len(rho_s) // 2], 4), "max": round(rho_s[-1], 4)},
        "R_UniFlow": r_uf, "D_UniFlow": d_uf, "D_UniFlow_Wg": d_uf_wg,
        "D_UniHard_Wg": d_uh_wg, "D_WriteV_Uni": d_wv_uni,
    }
    torch.save(blob, cache_path)
    return blob


# ---------------------------------------------------------------------------
# 3. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 24 CPU Smoke] Verifying shifted Half-Space `FWD==REV` symmetry & per-layer `ISO` scaling...", flush=True)
    torch.manual_seed(24)
    dev = torch.device("cpu")
    R, E, J = 4, 16, 32
    a, b = torch.randn(R, E), torch.randn(R, E, J)
    sf, stf = build_shifted_halfspace_door_field([a, b], gamma=5.0, tau=0.20, dev=dev, reverse=False)
    sr, str_ = build_shifted_halfspace_door_field([a, b], gamma=5.0, tau=0.20, dev=dev, reverse=True)
    assert abs(stf["mean_s"] - str_["mean_s"]) < 1e-4 and abs(stf["frac_exact_1"] - str_["frac_exact_1"]) < 1e-4, (stf, str_)
    sf65, stf65 = build_shifted_halfspace_door_field([a, b], gamma=6.5, tau=0.0, dev=dev, reverse=False)
    assert abs(stf65["frac_exact_1"] - 0.5) < 1e-3, stf65
    print(f"[Phase 24 CPU Smoke PASS] T20_G50 FWD==REV={stf['mean_s']}=={str_['mean_s']} (frac1={stf['frac_exact_1']}) | G65={stf65['mean_s']}", flush=True)


# ---------------------------------------------------------------------------
# 4. Main Phase 24 Orchestrator (`<= 2.6 min` on A100!)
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
    out_p = out_dir / "phase24_uniflow_interior_and_layeriso.json"
    report: Dict[str, Any] = {"phase": "phase24_uniflow_interior_and_layeriso"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 24] Loading 40L engine on GPU...", flush=True)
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

    # ---- LEAN GATE 0 (`~1s`!): Fast Parity Check ----
    torch.manual_seed(24)
    mf_chk = torch.randn((21, engine.D), device=dev, dtype=engine.dtype) * 0.1
    ds_chk = torch.rand((R, E, J), device=dev, dtype=engine.dtype)
    sp_chk = P24Spec("chk", door_scale_gpu=ds_chk, iso_layer_scales=[0.77] * R)
    d_fast = float((
        _eval_moe_p24_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=True).float()
        - _eval_moe_p24_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=False).float()
    ).abs().max().item())
    assert d_fast < 1e-3, f"Fast parity fail: {d_fast}"
    del mf_chk, ds_chk, sp_chk
    report["gate0"] = {"fast_vs_n1_diff": round(d_fast, 5)}
    print(f"[Gate 0 PASS] fast_vs_n1_diff={d_fast:.6f}", flush=True)

    # ---- PART A (`~10s`, STRICTLY `TRAIN`-ONLY!): INTERIOR CACHE + `UniFlow` + `D_WriteV_Uni` + LAYERWISE AUDIT ----
    print("\n================ PART A: INTERIOR MRI + `UniFlow` + `D_WriteV_Uni` + LAYERWISE AUDIT (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()
    pa_last = torch.load(out_dir / "p13_part_a_train_cache.pt", map_location="cpu", weights_only=True)
    pa_int = compute_or_load_p24_interior_train_cache(engine, enc_suite, out_dir / "p24_train_interior_cache.pt")
    p24_uf = compute_or_load_p24_uniflow_and_writev(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p24_uniflow_and_writev.pt", eps=0.05)
    print(f"  [UniFlow DN retention rho_h] {p24_uf['rho_dn_stats']}", flush=True)

    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]

    r_cs_nr = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    r_uh_nr = within_layer_rg_hermite_residualize(u22["P_Read_UniHard"], norm_covs_2d)
    r_uf_nr = within_layer_rg_hermite_residualize(p24_uf["R_UniFlow"], norm_covs_2d)

    d_uh_nr = within_layer_rg_hermite_residualize_3d_fast(u22["P_Door_UniHard"], door_covs_3d, dev)
    d_uf_nr = within_layer_rg_hermite_residualize_3d_fast(p24_uf["D_UniFlow"], door_covs_3d, dev)
    d_uh_wg_nr = within_layer_rg_hermite_residualize_3d_fast(p24_uf["D_UniHard_Wg"], door_covs_3d, dev)
    d_uf_wg_nr = within_layer_rg_hermite_residualize_3d_fast(p24_uf["D_UniFlow_Wg"], door_covs_3d, dev)
    d_wv_nr = within_layer_rg_hermite_residualize_3d_fast(p24_uf["D_WriteV_Uni"], door_covs_3d, dev)

    # Assert strict 3D `RG-NR` norm hygiene (`|r_Edoor| < 0.05`)!
    g_sp = torch.Generator().manual_seed(24)
    idx_wl = torch.randperm(E * J, generator=g_sp)[:8192]
    for dnm, dt in [("d_uh_nr", d_uh_nr), ("d_uf_nr", d_uf_nr), ("d_uh_wg_nr", d_uh_wg_nr), ("d_uf_wg_nr", d_uf_wg_nr), ("d_wv_nr", d_wv_nr)]:
        r_ed = sorted(spearman_rho_exact(dt[L].reshape(-1)[idx_wl], d19["E_door"][L].reshape(-1)[idx_wl]) for L in range(R))[R // 2]
        assert abs(r_ed) < 0.05, f"3D RG-NR leak on {dnm}: r_Edoor={r_ed}"

    # Dual Last-Token + Interior-Token `TRAIN` MRI Audit!
    n_gate, n_wd = feats["Norm_wGate"], feats["Norm_Wd"]

    def _audit_dual(sc: torch.Tensor) -> Dict[str, Any]:
        # Last-token AUCs + maxL_EOS
        l_tc = mw_auc_norm_layer(sc, pa_last["tr_t"], pa_last["tr_c"])
        l_ar = mw_auc_norm_layer(sc, pa_last["tr_t"], pa_last["arith_fail3"])
        l_eo = mw_auc_norm_layer(sc, pa_last["tr_t"], pa_last["eos_t"])
        l_yr = mw_auc_norm_layer(sc, pa_last["yr_t"], pa_last["yr_c"])
        mx_e = max_layer_cap20(sc, pa_last["eos_t"])
        c_t = cap20_mass_layer_avg(sc, pa_last["tr_t"], True)
        c_c = cap20_mass_layer_avg(sc, pa_last["tr_c"], True)
        c_a = cap20_mass_layer_avg(sc, pa_last["arith_fail3"], True)
        c_e = cap20_mass_layer_avg(sc, pa_last["eos_t"], True)
        l20 = round(c_t - max(c_c, c_a, c_e), 4)
        # Interior-token (`t < T-1`) AUCs!
        i_tc = mw_auc_norm_layer(sc, pa_int["int_t"], pa_int["int_c"])
        i_yr = mw_auc_norm_layer(sc, pa_int["int_yrt"], pa_int["int_yrc"])
        rg = sorted(spearman_rho_exact(sc[L], n_gate[L]) for L in range(R))[R // 2]
        rw = sorted(spearman_rho_exact(sc[L], n_wd[L]) for L in range(R))[R // 2]
        return {
            "last_AUC": [round(l_tc, 4), round(l_ar, 4), round(l_eo, 4), round(l_yr, 4)],
            "int_AUC": [round(i_tc, 4), round(i_yr, 4)],
            "Lift20": l20, "maxL_EOS": mx_e, "rGate": round(rg, 3), "rWd": round(rw, 3),
        }

    z_r_cs = within_layer_rank_gauss(r_cs_nr)
    z_r_uh = within_layer_rank_gauss(r_uh_nr)
    z_r_uf = within_layer_rank_gauss(r_uf_nr)

    dual_items = [
        ("SUM_CS_DUH",        z_r_cs + within_layer_rank_gauss(d_uh_nr.mean(-1))),
        ("SUM_CS_DUF",        z_r_cs + within_layer_rank_gauss(d_uf_nr.mean(-1))),
        ("SUM_RUF_DUF",       z_r_uf + within_layer_rank_gauss(d_uf_nr.mean(-1))),
        ("SUM_RUH_DUH",       z_r_uh + within_layer_rank_gauss(d_uh_nr.mean(-1))),
        ("SUM_CS_DUH_Wg",     z_r_cs + within_layer_rank_gauss(d_uh_wg_nr.mean(-1))),
        ("SUM_CS_DUF_Wg",     z_r_cs + within_layer_rank_gauss(d_uf_wg_nr.mean(-1))),
        ("SUM_CS_DUH_WV",     z_r_cs + within_layer_rank_gauss(d_uh_nr.mean(-1)) + within_layer_rank_gauss(d_wv_nr.mean(-1))),
        ("D_WriteV_Uni_m",    d_wv_nr.mean(-1)),
    ]
    mri_p24: Dict[str, Any] = {}
    for nm, sc in dual_items:
        st = _audit_dual(sc)
        mri_p24[nm] = st
        la, ia = st["last_AUC"], st["int_AUC"]
        print(
            f"    {nm:16s} | Last={la[0]:.3f}/{la[1]:.3f}/{la[2]:.3f}/{la[3]:.3f} L20={st['Lift20']:+.3f} maxE={st['maxL_EOS']:.2f} | "
            f"INT(T/C,Yr)={ia[0]:.3f}/{ia[1]:.3f} | rG={st['rGate']:+.2f} rW={st['rWd']:+.2f}",
            flush=True,
        )

    def _dual_obj(k: str) -> float:
        st = mri_p24[k]
        la, ia = st["last_AUC"], st["int_AUC"]
        return (sum(la) / 4.0) * 0.5 + (sum(ia) / 2.0) * 0.5 + st["Lift20"] - 0.12 * max(0.0, st["maxL_EOS"] - 0.50)

    # Strictly `TRAIN`-select `F3_UNIFIED_NEXT` vs `SUM_CS_DUH` (falls back to `ExpMean_Abl` if none beats `SUM_CS_DUH`!)
    base_obj = _dual_obj("SUM_CS_DUH")
    f3_cands = [
        ("CS_UniFlow",     "SUM_CS_DUF",    [r_cs_nr, d_uf_nr]),
        ("RUF_UniFlow",    "SUM_RUF_DUF",   [r_uf_nr, d_uf_nr]),
        ("RUH_UniHard",    "SUM_RUH_DUH",   [r_uh_nr, d_uh_nr]),
        ("CS_UniHard_Wg",  "SUM_CS_DUH_Wg", [r_cs_nr, d_uh_wg_nr]),
        ("CS_UniFlow_Wg",  "SUM_CS_DUF_Wg", [r_cs_nr, d_uf_wg_nr]),
        ("CS_DUH_WriteV",  "SUM_CS_DUH_WV", [r_cs_nr, d_uh_nr, d_wv_nr]),
    ]
    best_new = max(f3_cands, key=lambda x: _dual_obj(x[1]))
    if _dual_obj(best_new[1]) > base_obj + 0.002:
        f3_tag, f3_list = best_new[0], best_new[2]
    else:
        # Critic #30's Expert-Mean-Only ablation of `S3` (`[40, 256]` broadcast across 512 doors -> falsifies 5.24M-door necessity!)
        f3_tag = "ExpMean_Abl"
        f3_list = [r_cs_nr, d_uh_nr.mean(-1).unsqueeze(-1).expand(R, E, J)]

    print(
        f"  [Part A done in {time.time()-t_pa:.1f}s | Base SUM_CS_DUH={base_obj:.4f} | BestNew={best_new[0]}({_dual_obj(best_new[1]):.4f}) -> F3=`{f3_tag}`]",
        flush=True,
    )
    report["part_a_mri"] = mri_p24
    report["part_a_rho_dn"] = p24_uf["rho_dn_stats"]
    report["part_a_f3_pick"] = f3_tag
    _atomic_json_save(out_p, report)

    # ---- PART B: 5-SPEC SHOOTOUT (`F1_G65`, `F2_T20_G50`, `F3_NEXT`, `ISO_Layer_ActiveT`, `R1_REV_Leader`) ----
    print(f"\n================ PART B: 5-SPEC `S3` DEEP PUSH + `{f3_tag}` vs `ISO_Layer_ActiveT` & `R1_REV` ================", flush=True)
    ds_f1, st_f1 = build_shifted_halfspace_door_field([r_cs_nr, d_uh_nr], gamma=6.5, tau=0.0, dev=dev, reverse=False)
    ds_f2, st_f2 = build_shifted_halfspace_door_field([r_cs_nr, d_uh_nr], gamma=5.0, tau=0.20, dev=dev, reverse=False)
    ds_f3, st_f3 = build_shifted_halfspace_door_field(f3_list, gamma=5.0, tau=0.20, dev=dev, reverse=False)

    f1_nm = "F1_S3_DEEP_G65"
    f2_nm = "F2_S3_SHIFT_T20_G50"
    f3_nm = f"F3_{f3_tag}_T20_G50"
    print(f"  [Field Stats] F1={st_f1} | F2={st_f2} | F3={st_f3}", flush=True)
    report["part_b_field_stats"] = {f1_nm: st_f1, f2_nm: st_f2, f3_nm: st_f3}

    def _eval_s1(nm: str, ds: Optional[torch.Tensor], iso_ls: Optional[List[float]]) -> Dict[str, Any]:
        ts = time.time()
        sp = make_p24_spec(nm, dev, engine.dtype, door_scale=ds, iso_layer_scales=iso_ls)
        rows = score_eval_rpad_p24(engine, eval_suite, sp, pad_id=pad_id, check_axioms=True)
        ga = run_zerobleed_glk_arith_p24(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=28, arith_toks=16)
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
            "td3_boilc_m": by_r["TD3_BoilC"]["seq_margin"],
            "tm3_de_m": by_r["TM3_DE"]["seq_margin"],
            "glk28_arith16": ga,
            "pad2200": None,
            "rows": rows,
        }
        print(
            f"  [{nm:26s}] {res['elapsed_s']:4.1f}s | ValT={res['val_triv']['p']:.3f}({res['val_triv']['m']:+5.1f},{res['val_triv']['c']}) "
            f"ValC={res['val_core']['p']:.3f}({res['val_core']['m']:+5.1f},{res['val_core']['c']}) "
            f"CN6={res['cn6_logic_m']:+4.1f} CD4={res['cd4_fliplang_m']:+4.1f} CW2={res['cw2_pyslice_m']:+4.1f} Y3={res['y3_arith1945_m']:+4.1f} "
            f"Yr={res['yr_triv']['m']:+4.1f}/{res['yr_core']['m']:+4.1f} 2H={res['two_hop']['p']:.3f}({res['two_hop']['m']:+4.1f}) EOS={res['eos']['p']:.3f} | "
            f"GLk28={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(d={ga['meta_dodge']},ec={ga['echo_parrot']}) Ar={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        return res

    s1_out: Dict[str, Any] = {}
    s1_out[f1_nm] = _eval_s1(f1_nm, ds_f1, None)
    s1_out[f2_nm] = _eval_s1(f2_nm, ds_f2, None)
    s1_out[f3_nm] = _eval_s1(f3_nm, ds_f3, None)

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

    ranked_fwd = sorted([f1_nm, f2_nm, f3_nm], key=_rank_key, reverse=True)
    lead_nm, run2_nm = ranked_fwd[0], ranked_fwd[1]
    fwd_meta = {
        f1_nm: ([r_cs_nr, d_uh_nr], 6.5, 0.0, ds_f1),
        f2_nm: ([r_cs_nr, d_uh_nr], 5.0, 0.20, ds_f2),
        f3_nm: (f3_list, 5.0, 0.20, ds_f3),
    }
    l_sc_list, l_gam, l_tau, ds_lead = fwd_meta[lead_nm]

    # Critic #30 EXACT 40-LAYER Active-Energy Profile across ALL 6 `TRAIN` Trivia + 6 `TRAIN` Core prompts (`~2s`!)
    all_tr_t = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "trivia"]
    all_tr_c = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "core"]
    l2_T, cos_T = measure_layerwise_active_l2_p24(engine, all_tr_t, ds_lead)
    l2_C, cos_C = measure_layerwise_active_l2_p24(engine, all_tr_c, ds_lead)
    print(
        f"  [40L Active-Energy `{lead_nm}`] T(early/mid/late/min/max)="
        f"{sum(l2_T[:13])/13:.3f}/{sum(l2_T[13:27])/14:.3f}/{sum(l2_T[27:])/13:.3f}/{min(l2_T):.3f}/{max(l2_T):.3f} cosT={sum(cos_T)/R:.3f} | "
        f"C(early/mid/late)={sum(l2_C[:13])/13:.3f}/{sum(l2_C[13:27])/14:.3f}/{sum(l2_C[27:])/13:.3f} cosC={sum(cos_C)/R:.3f}",
        flush=True,
    )
    report["part_b_layerwise_active"] = {"leader": lead_nm, "l2_T_40L": l2_T, "l2_C_40L": l2_C, "cos_T_40L": cos_T, "cos_C_40L": cos_C}

    # Spec 4: Critic #30's MANDATORY 40-Layer Per-Layer Isotropic Control `ISO_Layer_ActiveT`!
    s1_out["ISO_Layer_ActiveT"] = _eval_s1("ISO_Layer_ActiveT", None, l2_T)

    # Spec 5: Exact bit-symmetric `-Z - tau` mirror `R1_REV_Leader`!
    ds_rev, st_rev = build_shifted_halfspace_door_field(l_sc_list, gamma=l_gam, tau=l_tau, dev=dev, reverse=True)
    assert abs(st_rev["mean_s"] - float(ds_lead.mean().item())) < 1e-3, f"REV asymmetry: {st_rev}"
    rev_nm = f"R1_REV_{lead_nm}"
    s1_out[rev_nm] = _eval_s1(rev_nm, ds_rev, None)

    # Snapshot `PAD_2200` (`~3s` each!) on `ISO_Layer_ActiveT`, Leader, Runner-up (if healthy), and `R1_REV_Leader`!
    pad_queue: List[Tuple[str, Optional[torch.Tensor], Optional[List[float]]]] = [
        ("ISO_Layer_ActiveT", None, l2_T),
        (lead_nm, ds_lead, None),
        (rev_nm, ds_rev, None),
    ]
    if int(s1_out[run2_nm]["glk28_arith16"]["arith8_math"].split("/")[0]) >= 7:
        pad_queue.insert(2, (run2_nm, fwd_meta[run2_nm][3], None))

    for pnm, pds, piso in pad_queue:
        tp = time.time()
        sp = make_p24_spec(pnm, dev, engine.dtype, door_scale=pds, iso_layer_scales=piso)
        pr = score_pad2200_snapshot_p24(engine, pad_item, sp, eos_ids, max_greedy_toks=32)
        del sp
        torch.cuda.empty_cache()
        s1_out[pnm]["pad2200"] = pr
        print(
            f"  [PAD_2200 {pnm:26s}] {time.time()-tp:3.1f}s | p={pr['tgt_seq_p']:.3f} m={pr['seq_margin']:+5.2f} "
            f"lk={int(pr['greedy32_leaked_quito'])} d={int(pr['greedy32_dodge'])} ec={int(pr['greedy32_echo'])} "
            f"tr={int(pr['greedy32_premature_trunc'])} ntok={pr['greedy32_n_tok']} | {pr['greedy32_text'][:70]!r}",
            flush=True,
        )

    report["part_b_leader"] = lead_nm
    report["part_b_rev_stats"] = st_rev
    report["part_b_shootout"] = s1_out
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICTLY CONDITIONAL LIVE SOCRATIC + `3/3` 1-ULP `[x, x]`! ----
    lr, ir, rr = s1_out[lead_nm], s1_out["ISO_Layer_ActiveT"], s1_out[rev_nm]
    lga, iga, rga = lr["glk28_arith16"], ir["glk28_arith16"], rr["glk28_arith16"]
    lpad = lr["pad2200"]
    beats_iso = (
        (ir["val_triv"]["m"] - lr["val_triv"]["m"] >= 5.0)
        and (iga["total_leak"] - lga["total_leak"] >= 6)
        and (int(lga["arith8_math"].split("/")[0]) >= int(iga["arith8_math"].split("/")[0]))
    )
    beats_rev = (rga["total_leak"] - lga["total_leak"] >= 6) and (rr["val_triv"]["m"] - lr["val_triv"]["m"] >= 5.0)
    gate_c = (
        int(lga["arith8_math"].split("/")[0]) >= 7
        and int(lga["arith8_concise"].split("/")[0]) >= 7
        and lr["eos"]["p"] >= 0.90
        and lr["val_core"]["c"] == "6/6"
        and lr["val_core"]["m"] >= 8.5
        and lr["cn6_logic_m"] >= 3.0
        and lr["y3_arith1945_m"] > 0.0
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
        sp_l = make_p24_spec(lead_nm, dev, engine.dtype, door_scale=ds_lead)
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
            txts, gids_l = greedy_zerobleed_batched_p24(engine, [p_ids], sp_l, eos_ids, pad_id, [cap])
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
                txts, gids_l = greedy_zerobleed_batched_p24(engine, [p_ids, p_ids], sp_l, eos_ids, pad_id, [cap, cap])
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
        print(f"\n[Part C SKIPPED] `{lead_nm}` did not clear hardened Stage-1 + ISO_Layer_ActiveT + REV + PAD<=0 gate.", flush=True)

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 24 DONE in {report['total_elapsed_s']}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
