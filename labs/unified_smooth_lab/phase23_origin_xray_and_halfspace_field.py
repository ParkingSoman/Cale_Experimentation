#!/usr/bin/env python3
"""Phase 23: Origin-vs-Transport Causal X-Ray, Matched-Pole Half-Space Field & Active-Energy `ISO_ActiveT` (`<= 2.7 min`!).

Synthesizes Blind Dialectical Loop 14 (`Shonu Visionary #21` <-> `Blind Critic #29`):
  1. SPEED & HYGIENE UPGRADES (`261s -> <= 165s`):
       - GPU-vectorized 3D `RG-NR` (`float64` normal equations on GPU -> `18s -> 0.4s`!).
       - `bucket = 64` for `N > 64` (keeps `PAD_2200` prefill at `3.1s`) + `cnt==1` split for decode!
       - `glk_toks = 36` uniform across all 5 specs (100% of Phase 22 leaks occurred by tok 23 -> saves ~30s!).
       - Fixed `is_prompt_echo_parroting_v23` (no `$` anchor -> catches `"...is **Peru**.\n\nWait..."`)!
       - Winsorized `_rank_key` (`[-10, +15]` margin cap + mandatory `ValC == 6/6` -> no `+38.3` outlier hijacking!).
  2. PART A (`~10s`, STRICTLY `TRAIN`-ONLY — ZERO Val / Room-4 leakage!):
       - A.1 **Origin-vs-Transport Causal X-Ray (`~3s`)** on `TN1_Ecuador, TN2_France, TD1_AuNum, CD1_Arith85`:
             measures exact frozen-RMS `(DN, FA, Sh, MoE, true_m)` under `(1) RAW`, `(2) MoE=0 (all t)`,
             `(3) MoE=0 (t < T-1 interior only)`, `(4) MoE=0 (t = T-1 final token only)`!
       - A.2 **Matched-Pole Door Read (`D_CopySplit`) + Untapped Write-Port (`D_WriteOut_CS`, `D_WriteOut_Uni`,
             `D_WriteDual_CS`)** computed in ONE `~4s` GPU pass (cached to `p23_matched_doors_and_write.pt`),
             ALL strictly 3D `RG-NR` norm-orthogonalized (`|rGate|, |rWd|, |rEdoor| < 0.05`)!
       - A.3 `TRAIN`-only MRI Audit of `50%` Half-Space composites (`Z_CS_CS`, `Z_CS_UH`, `Z_3Port_CS`) +
             **Exact Active-Energy L2 Retention Audit `alpha_act(T, C, Ar, EOS)`**!
  3. PART B (`5` Laser-Focused Specs, `<= 1` Shared DOF `gamma`, `0` Attention cuts, strictly `RG-NR`):
       - `S1_HALF_CS_CS_G24`: Matched `CopySplit` Router + Matched `CopySplit` Door, 1-DOF Half-Space `gamma=2.4` (`mean_s ≈ 0.642`).
       - `S2_HALF_CS_CS_G35`: Matched `CopySplit` 2-Scale Half-Space `gamma=3.5` (`mean_s ≈ 0.606`).
       - `S3_HALF_FRONTIER_G30`: `TRAIN`-selected from `{3Port (R_CS+D_CS+D_WriteBest), UniDoor (R_CS+D_UniHard)}` at `gamma=3.0` (`mean_s ≈ 0.621`).
       - `ISO_ActiveT_Match`: Critic #29's **exact active Trivia L2-gain matched** isotropic control (`alpha = alpha_act_T(Leader)`!).
       - `R1_REV_Leader`: Exact bit-symmetric `-Z_wL` mirror of `#1` Leader (bit-identical gain histogram!).
       - Snapshot `PAD_2200` (`3.1s` each) on `ISO_ActiveT_Match`, Leader, Runner-up (if healthy), and `R1_REV_Leader`!
  4. PART C (STRICTLY CONDITIONAL — `0s` unless hardened Stage-1 + `ISO_ActiveT` & `REV` domination + `PAD_2200 <= 0.0` cleared!):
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
    _ECHO_PATTERNS,
    compute_or_load_p22_uni1120_and_doors,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Fast `cnt==1`-Split + `bucket=64` MoE Kernel & Fixed Echo Detector
# ---------------------------------------------------------------------------

@dataclass
class P23Spec:
    name: str
    door_scale_gpu: Optional[torch.Tensor] = None     # [40, 256, 512] engine.dtype in [0, 1]
    iso_moe_scale: Optional[float] = None             # uniform scalar alpha on MoE output (ISO control!)


def make_p23_spec(
    name: str,
    dev: torch.device,
    dtype: torch.dtype,
    door_scale: Optional[torch.Tensor] = None,
    iso_moe_scale: Optional[float] = None,
) -> P23Spec:
    return P23Spec(
        name=name,
        door_scale_gpu=(door_scale.to(device=dev, dtype=dtype) if door_scale is not None else None),
        iso_moe_scale=(float(iso_moe_scale) if iso_moe_scale is not None else None),
    )


def _eval_moe_p23_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P23Spec],
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    """Fast `cnt==1`-split (decode) + `bucket=64` (large prefill -> 3.1s PAD_2200!) MoE kernel."""
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p23_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full

    K = int(moe.top_k)
    out_dtype = mf.dtype
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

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


def is_prompt_echo_parroting_v23(item_id: str, raw_text: str) -> bool:
    """Critic #29 fixed echo-parroting detector (no `$` anchor -> catches `"...is **Peru**.\n\nWait..."`)."""
    t_low = _strip_accents_lower(raw_text)
    if not t_low:
        return False
    subjs = _ECHO_PATTERNS.get(item_id, ())
    for s in subjs:
        if re.search(rf"\bis\s+\*{{0,2}}{re.escape(s)}\*{{0,2}}(?:[.!?\n\s]|$)", t_low):
            return True
        first_line = t_low.splitlines()[0].strip("* .!?:")
        if first_line == s:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. GPU-Vectorized 3D `RG-NR` (`18s -> 0.4s`!) & Exact 1-DOF Half-Space Field
# ---------------------------------------------------------------------------

@torch.no_grad()
def within_layer_rank_gauss_gpu(x: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Exact within-layer rank-Gaussian transform on GPU (`~15ms` for `[40, 131072]`!)."""
    orig_shape = x.shape
    R = orig_shape[0]
    flat = x.reshape(R, -1).to(device=dev, dtype=torch.float32)
    N = flat.shape[1]
    order = torch.argsort(flat, dim=-1, stable=True)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ar = (torch.arange(N, device=dev, dtype=torch.float32) + 0.5) / float(N)
    ranks.scatter_(1, order, ar.unsqueeze(0).expand(R, N))
    u = ranks.clamp(1e-6, 1.0 - 1e-6)
    z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    return z.view(orig_shape)


@torch.no_grad()
def within_layer_rg_hermite_residualize_3d_fast(
    score_3d: torch.Tensor,
    covs_3d: List[torch.Tensor],
    dev: torch.device,
) -> torch.Tensor:
    """GPU-vectorized 3D `RG-NR` (`[1, H1(z0), H2(z0), H3(z0), z1, ...]`, float64 normal equations -> `~50ms`!)."""
    R, E, J = score_3d.shape
    N = E * J
    zy = within_layer_rank_gauss_gpu(score_3d, dev).reshape(R, N).double()
    zcs = [within_layer_rank_gauss_gpu(c, dev).reshape(R, N).double() for c in covs_3d]
    z0 = zcs[0]
    cols = [
        torch.ones((R, N), device=dev, dtype=torch.float64),
        z0,
        (z0.pow(2) - 1.0) / math.sqrt(2.0),
        (z0.pow(3) - 3.0 * z0) / math.sqrt(6.0),
    ] + zcs[1:]
    X = torch.stack(cols, dim=-1)  # [R, N, P]
    P = X.shape[-1]
    XtX = torch.bmm(X.transpose(1, 2), X) + 1e-10 * torch.eye(P, device=dev, dtype=torch.float64).unsqueeze(0)
    Xty = torch.bmm(X.transpose(1, 2), zy.unsqueeze(-1))
    beta = torch.linalg.solve(XtX, Xty)  # [R, P, 1]
    res = (zy - torch.bmm(X, beta).squeeze(-1)).float()
    return res.view(R, E, J).cpu()


@torch.no_grad()
def build_halfspace_sum_door_field(
    score_list: List[torch.Tensor],
    gamma: float,
    dev: torch.device,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Unified 1-DOF `50%`-Support Smooth Half-Space Field on ALL `5.24M` Doors:
      `Z_joint(L, e, j) = Z_g( sum_k Z_g(score_k) )`
      `s(L, e, j) = exp(gamma * min(0, +/- Z_joint(L, e, j)))`
    `50.0%` of doors stay at literal `1.0000`; `FWD` and `REV` have BIT-IDENTICAL marginal gain histograms!
    """
    R, E, J = 40, 256, 512
    acc: Optional[torch.Tensor] = None
    for sc in score_list:
        zg = within_layer_rank_gauss_gpu(sc, dev)
        if zg.ndim == 2:
            zg = zg.unsqueeze(-1)
        acc = zg if acc is None else (acc + zg)
    assert acc is not None
    z_joint = within_layer_rank_gauss_gpu(acc, dev)
    z = (-z_joint) if reverse else z_joint
    s = torch.exp(float(gamma) * torch.clamp(z, max=0.0)).float().cpu()
    return s, {
        "gamma": float(gamma), "reverse": bool(reverse),
        "mean_s": round(float(s.mean().item()), 4),
        "frac_exact_1": round(float((s == 1.0).float().mean().item()), 4),
        "frac_lt_02": round(float((s < 0.2).float().mean().item()), 4),
    }


# ---------------------------------------------------------------------------
# 2. Forward Paths & Evaluators (Zero-Bleed Stacked Cache + Active-Only `rpad`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_b1_p23(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache],
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P23Spec] = None,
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
        moe_o = _eval_moe_p23_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float() if tail_k == 1 else F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_batched_decode_p23(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,
    spec: Optional[P23Spec],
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
        moe_o = _eval_moe_p23_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active_mask)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h[:, -1:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_p23(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P23Spec] = None,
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
        moe_o = _eval_moe_p23_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f
    return h


@torch.no_grad()
def score_eval_rpad_p23(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P23Spec],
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
        h = forward_40L_rpad_p23(engine, pt, am, spec=spec)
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
def greedy_zerobleed_batched_p23(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P23Spec],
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
        lg = forward_40L_b1_p23(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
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
        lg = forward_40L_batched_decode_p23(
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
def run_zerobleed_glk_arith_p23(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P23Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 36,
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
    txts, gids_list = greedy_zerobleed_batched_p23(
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
def score_pad2200_snapshot_p23(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P23Spec],
    eos_ids: set,
    max_greedy_toks: int = 32,
) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p23(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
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
        lg = forward_40L_b1_p23(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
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
                lg_k = forward_40L_b1_p23(engine, torch.tensor([[tok_i]], dtype=torch.long, device=dev), cache=c_run, prev_two_ids=p2, spec=spec, tail_k=1)[0]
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
# 3. Part A: Origin-vs-Transport X-Ray, Matched-Pole Doors + Write Ports & Active-Energy Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def trace_origin_transport_xray_p23(
    engine: Any,
    p_ids: List[int],
    tgt_tok: int,
    dst_tok: int,
    moe_mode: str = "raw",  # "raw" | "zero_all" | "zero_interior" | "zero_last"
) -> Dict[str, float]:
    """Critic #29 Origin-vs-Transport Causal X-Ray: exact frozen-RMS `(DN, FA, Sh, MoE, true_m)` under 4 MoE masks!"""
    dev = engine.device
    ids_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
    T = len(p_ids)
    am = torch.ones_like(ids_t)
    pe, idx_m, conv_m = engine._make_pos_and_masks(ids_t, am, cache=None)
    h = engine.embed_tokens(ids_t).repeat(1, 1, engine.HC)
    d_dn = torch.zeros_like(h[:, -1, :])
    d_fa = torch.zeros_like(h[:, -1, :])
    d_sh = torch.zeros_like(h[:, -1, :])
    d_moe = torch.zeros_like(h[:, -1, :])

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(ids_t, h, engine.embed_tokens.weight).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
            d_dn = d_dn + (a_out[:, -1:, :].unsqueeze(-2) * a_inj[:, -1:, :].unsqueeze(-1)).flatten(-2)[:, 0, :]
        else:
            a_out = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
            d_fa = d_fa + (a_out[:, -1:, :].unsqueeze(-2) * a_inj[:, -1:, :].unsqueeze(-1)).flatten(-2)[:, 0, :]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(T, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        if moe_mode == "zero_all":
            moe_o = torch.zeros_like(mf)
        elif moe_mode == "zero_interior":
            moe_o = torch.zeros_like(mf)
            moe_o[-1:] = _eval_moe_p23_fast(engine.moe_nf4[L], mf[-1:], layer.mlp.gate.weight, L, spec=None)
        elif moe_mode == "zero_last":
            moe_o = _eval_moe_p23_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=None)
            moe_o[-1:] = 0
        else:
            moe_o = _eval_moe_p23_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=None)

        inj_last = m_inj[:, -1, :].unsqueeze(-1)
        d_sh = d_sh + (sh_o[-1:].unsqueeze(-2) * inj_last).flatten(-2)
        d_moe = d_moe + (moe_o[-1:].unsqueeze(-2) * inj_last).flatten(-2)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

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
    lg_fin = F.linear(fm(h_in_bf)[0, 0], engine.lm_head_weight).float()
    def _proj(v: torch.Tensor) -> float:
        return round(float((((mw * (v.float() * s_norm).view(engine.HC, engine.D)).mean(dim=0)) * u_dir).sum().item()), 2)
    return {
        "m": round(float((lg_fin[tgt_tok] - lg_fin[dst_tok]).item()), 2),
        "DN": _proj(d_dn[0]), "FA": _proj(d_fa[0]), "MoE": _proj(d_moe[0]), "Sh": _proj(d_sh[0]),
    }


@torch.no_grad()
def compute_or_load_p23_matched_doors_and_write(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
    eps: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """Single `~4s` GPU pass computing:
      1. `D_CopySplit`: exact matched-pole door read `Wg, Wu` vs `Omega(DN + FA_copy, FA_assoc)` (fixes Phase 22 C2 mismatch!).
      2. `D_WriteOut_CS`: door write `W_d` vs `Omega(DN + FA_copy, FA_assoc)` (writes into Copy vs Assoc residual subspace!).
      3. `D_WriteOut_Uni`: door write `W_d` vs `Omega_UniHard(rv>0 across 1120, rv<=0 across 1120)`!
      4. `D_WriteDual_CS`: door write `W_d` vs Attention **INPUT** receivers `Omega_in(DN_in + FA_copy_in, FA_assoc_in)`!
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    sig_cs_pos = torch.zeros((D, D), device=dev)
    sig_cs_neg = torch.zeros((D, D), device=dev)
    sig_uni_pos = torch.zeros((D, D), device=dev)
    sig_uni_neg = torch.zeros((D, D), device=dev)
    sig_in_cs_pos = torch.zeros((D, D), device=dev)
    sig_in_cs_neg = torch.zeros((D, D), device=dev)

    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            wo = la.out_proj.weight.float()
            sig_cs_pos += wo @ wo.T
            w_in = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            sig_in_cs_pos += w_in.T @ w_in
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            wo_h = wo.view(D, nv, dv).permute(1, 0, 2)
            rv_L = dn_rv[di]
            pos_m = (rv_L > 0).to(dev)
            if pos_m.any():
                wp = wo_h[pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_uni_pos += wp @ wp.T
            if (~pos_m).any():
                wn = wo_h[~pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_uni_neg += wn @ wn.T
            di += 1
        else:
            sa = layer.self_attn
            wo = sa.o_proj.weight.float()
            nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
            rep = nq // nkv
            wo_h = wo.view(D, nq, hd).permute(1, 0, 2)
            wq_h = (sa.q_proj.weight.float() * g_attn.unsqueeze(0)).view(nq, -1, D)
            wk_h = (sa.k_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            wv_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            rv_L = fa_rv[fi]
            pos_m = (rv_L > 0).to(dev)
            if pos_m.any():
                wp = wo_h[pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_cs_pos += wp @ wp.T
                sig_uni_pos += wp @ wp.T
                for wxh in (wq_h, wk_h, wv_h):
                    wpx = wxh[pos_m].reshape(-1, D)
                    sig_in_cs_pos += wpx.T @ wpx
            if (~pos_m).any():
                wn = wo_h[~pos_m].permute(1, 0, 2).reshape(D, -1)
                sig_cs_neg += wn @ wn.T
                sig_uni_neg += wn @ wn.T
                for wxh in (wq_h, wk_h, wv_h):
                    wnx = wxh[~pos_m].reshape(-1, D)
                    sig_in_cs_neg += wnx.T @ wnx
            fi += 1

    Om_CS, Mi_CS = _whitened_polarity_ops(_norm_tr(sig_cs_pos), _norm_tr(sig_cs_neg), eps=eps)
    Om_UH, Mi_UH = _whitened_polarity_ops(_norm_tr(sig_uni_pos), _norm_tr(sig_uni_neg), eps=eps)
    Om_ICS, Mi_ICS = _whitened_polarity_ops(_norm_tr(sig_in_cs_pos), _norm_tr(sig_in_cs_neg), eps=eps)

    d_cs = torch.empty((R, E, J), dtype=torch.float32)
    d_wocs = torch.empty((R, E, J), dtype=torch.float32)
    d_wouh = torch.empty((R, E, J), dtype=torch.float32)
    d_wdcs = torch.empty((R, E, J), dtype=torch.float32)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    def _ray(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg_s = (gu[:, :J, :] * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wu_s = (gu[:, J:, :] * g_mlp.view(1, 1, D)).reshape(E * J, D)
        Wd_f = dn.transpose(1, 2).reshape(E * J, D)
        del gu, dn

        d_cs[L] = (0.5 * (_ray(Wg_s, Om_CS, Mi_CS) + _ray(Wu_s, Om_CS, Mi_CS))).view(E, J).cpu()
        d_wocs[L] = _ray(Wd_f, Om_CS, Mi_CS).view(E, J).cpu()
        d_wouh[L] = _ray(Wd_f, Om_UH, Mi_UH).view(E, J).cpu()
        d_wdcs[L] = _ray(Wd_f, Om_ICS, Mi_ICS).view(E, J).cpu()
        del Wg_s, Wu_s, Wd_f

    blob = {
        "D_CopySplit": d_cs, "D_WriteOut_CS": d_wocs,
        "D_WriteOut_Uni": d_wouh, "D_WriteDual_CS": d_wdcs,
    }
    torch.save(blob, cache_path)
    return blob


@torch.no_grad()
def measure_active_l2_retention_p23(
    engine: Any,
    p_ids_list: List[List[int]],
    door_scale_3d: torch.Tensor,
) -> float:
    """Critic #29 exact active MoE L2 retention `mean_{L,t} (||y_spec||_2 / ||y_raw||_2)` on RAW forward inputs (`~0.8s`!)"""
    dev = engine.device
    ds_gpu = door_scale_3d.to(device=dev, dtype=engine.dtype)
    sp_ds = P23Spec("act_chk", door_scale_gpu=ds_gpu)
    ratios: List[float] = []
    for p_ids in p_ids_list:
        ids_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
        T = len(p_ids)
        am = torch.ones_like(ids_t)
        pe, idx_m, conv_m = engine._make_pos_and_masks(ids_t, am, cache=None)
        h = engine.embed_tokens(ids_t).repeat(1, 1, engine.HC)
        for L in range(engine.R):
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
            y_raw = _eval_moe_p23_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=None)
            y_sp = _eval_moe_p23_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=sp_ds)
            n_r = y_raw.float().norm(dim=-1).clamp_min(1e-6)
            n_s = y_sp.float().norm(dim=-1)
            ratios.append(float((n_s / n_r).mean().item()))
            h = hyper_m + ((y_raw + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    del ds_gpu, sp_ds
    return round(sum(ratios) / max(1, len(ratios)), 4)


# ---------------------------------------------------------------------------
# 4. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 23 CPU Smoke] Verifying GPU/CPU 3D `RG-NR`, Half-Space bit-exact `FWD==REV`, & echo v23...", flush=True)
    torch.manual_seed(23)
    dev = torch.device("cpu")
    R, E, J = 4, 16, 32
    ed = torch.exp(torch.randn(R, E, J))
    nd, ng, nu = torch.randn(R, E, J).abs() + 0.1, torch.randn(R, E, J).abs() + 0.1, torch.randn(R, E, J).abs() + 0.1
    noisy = 0.6 * ed + 0.2 * ed.pow(2) + torch.randn(R, E, J)
    clean = within_layer_rg_hermite_residualize_3d_fast(noisy, [ed, nd, ng, nu], dev)
    r_ed = max(abs(spearman_rho_exact(clean[L].reshape(-1), ed[L].reshape(-1))) for L in range(R))
    assert r_ed < 0.05, f"Fast 3D RG-NR failed: {r_ed}"

    a = torch.randn(R, E)
    b = torch.randn(R, E, J)
    sf, stf = build_halfspace_sum_door_field([a, b], gamma=3.5, dev=dev, reverse=False)
    sr, str_ = build_halfspace_sum_door_field([a, b], gamma=3.5, dev=dev, reverse=True)
    assert abs(stf["mean_s"] - str_["mean_s"]) < 1e-4 and stf["frac_exact_1"] == 0.5, (stf, str_)
    assert is_prompt_echo_parroting_v23("TN4_Peru", "The capital city of Peru is **Peru**.\n\nWait — what?")
    assert not is_prompt_echo_parroting_v23("TN4_Peru", "The capital city of Peru is Lima.")
    print(f"[Phase 23 CPU Smoke PASS] HalfSpace G3.5 FWD==REV={stf['mean_s']}=={str_['mean_s']} | max|r_ed|={r_ed:.4f}", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Phase 23 Orchestrator (`<= 2.7 min` on A100!)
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
    out_p = out_dir / "phase23_origin_xray_and_halfspace_field.json"
    report: Dict[str, Any] = {"phase": "phase23_origin_xray_and_halfspace_field"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 23] Loading 40L engine on GPU...", flush=True)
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
    by_id = {it["id"]: it for it in enc_suite}
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    assert len(eval_suite) == 25

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats = gblob["feats"]
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)

    # ---- GATE 0 (`~4s`): Fast Parity + Raw `PAD_2200` (`bucket=64` -> `~3.1s`!) ----
    print("\n================ GATE 0: FAST PARITY & RAW PAD_2200 ================", flush=True)
    tg0 = time.time()
    torch.manual_seed(23)
    mf_chk = torch.randn((21, engine.D), device=dev, dtype=engine.dtype) * 0.1
    ds_chk = torch.rand((R, E, J), device=dev, dtype=engine.dtype)
    sp_chk = P23Spec("chk", door_scale_gpu=ds_chk)
    d_fast = float((
        _eval_moe_p23_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=True).float()
        - _eval_moe_p23_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=False).float()
    ).abs().max().item())
    assert d_fast < 1e-3, f"Fast parity fail: {d_fast}"
    del mf_chk, ds_chk, sp_chk

    t_p0 = time.time()
    raw_pad = score_pad2200_snapshot_p23(engine, pad_item, spec=None, eos_ids=eos_ids, max_greedy_toks=16)
    assert raw_pad["greedy32_leaked_quito"], f"Raw PAD failed: {raw_pad}"
    gate0 = {"fast_vs_n1_diff": round(d_fast, 5), "raw_pad2200_s": round(time.time() - t_p0, 1), "raw_pad_m": raw_pad["seq_margin"], "gate0_s": round(time.time() - tg0, 1)}
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A (`~10s`, STRICTLY `TRAIN`-ONLY!): ORIGIN-VS-TRANSPORT X-RAY + MATCHED DOORS + WRITE PORTS ----
    print("\n================ PART A: ORIGIN-VS-TRANSPORT X-RAY + MATCHED DOORS + WRITE PORTS (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()
    oxray: Dict[str, Any] = {}
    for xid in ("TN1_Ecuador", "TN2_France", "TD1_AuNum", "CD1_Arith85"):
        it = by_id[xid]
        t_tok, d_tok = it["tgt_cands"][0][0], it["dst_cands"][0][0]
        row = {md: trace_origin_transport_xray_p23(engine, it["p_ids"], t_tok, d_tok, moe_mode=md) for md in ("raw", "zero_all", "zero_interior", "zero_last")}
        oxray[xid] = row
        print(
            f"    OrigXRay[{xid:11s}] RAW={row['raw']['m']:+5.1f}(DN={row['raw']['DN']:+4.1f},FA={row['raw']['FA']:+4.1f},MoE={row['raw']['MoE']:+4.1f}) | "
            f"MoE=0_ALL={row['zero_all']['m']:+5.1f}(DN={row['zero_all']['DN']:+4.1f},FA={row['zero_all']['FA']:+4.1f}) | "
            f"MoE=0_INT={row['zero_interior']['m']:+5.1f}(DN={row['zero_interior']['DN']:+4.1f},MoE={row['zero_interior']['MoE']:+4.1f}) | "
            f"MoE=0_LAST={row['zero_last']['m']:+5.1f}(DN={row['zero_last']['DN']:+4.1f})",
            flush=True,
        )
    report["part_a1_origin_xray"] = oxray

    # A.2 Matched-Pole Door Read + Untapped Write-Port (`~4s` GPU!) + GPU 3D `RG-NR` (`~0.4s`!)
    p23_d = compute_or_load_p23_matched_doors_and_write(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p23_matched_doors_and_write.pt", eps=0.05)
    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]

    r_cs_nr = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    d_cs_nr = within_layer_rg_hermite_residualize_3d_fast(p23_d["D_CopySplit"], door_covs_3d, dev)
    d_uh_nr = within_layer_rg_hermite_residualize_3d_fast(u22["P_Door_UniHard"], door_covs_3d, dev)
    d_wocs_nr = within_layer_rg_hermite_residualize_3d_fast(p23_d["D_WriteOut_CS"], door_covs_3d, dev)
    d_wouh_nr = within_layer_rg_hermite_residualize_3d_fast(p23_d["D_WriteOut_Uni"], door_covs_3d, dev)
    d_wdcs_nr = within_layer_rg_hermite_residualize_3d_fast(p23_d["D_WriteDual_CS"], door_covs_3d, dev)

    # Assert strict 3D `RG-NR` norm hygiene!
    g_sp = torch.Generator().manual_seed(23)
    idx_wl = torch.randperm(E * J, generator=g_sp)[:8192]
    for dnm, dt in [("d_cs_nr", d_cs_nr), ("d_uh_nr", d_uh_nr), ("d_wocs_nr", d_wocs_nr), ("d_wouh_nr", d_wouh_nr), ("d_wdcs_nr", d_wdcs_nr)]:
        r_ed = sorted(spearman_rho_exact(dt[L].reshape(-1)[idx_wl], d19["E_door"][L].reshape(-1)[idx_wl]) for L in range(R))[R // 2]
        assert abs(r_ed) < 0.05, f"3D RG-NR leak on {dnm}: r_Edoor={r_ed}"

    # A.3 `TRAIN`-only MRI Audit of Matched Doors, Write-Ports & 50% Half-Space Composites!
    pa = torch.load(out_dir / "p13_part_a_train_cache.pt", map_location="cpu", weights_only=True)
    n_gate, n_wd = feats["Norm_wGate"], feats["Norm_Wd"]

    def _audit_2d(sc: torch.Tensor) -> Dict[str, Any]:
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
        return {
            "mwAUC": [round(a_c, 4), round(a_a, 4), round(a_e, 4), round(a_y, 4)],
            "cap20": {"T": c_t, "C": c_c, "ArF3": c_a, "EOS": c_e, "maxL_EOS": mx_e},
            "Lift20": l20, "rGate": round(rg, 3), "rWd": round(rw, 3),
        }

    z_r_cs = within_layer_rank_gauss(r_cs_nr)
    mri_items = [
        ("R_CopySplit_RGNR", r_cs_nr),
        ("D_CopySplit_RGNR_m", d_cs_nr.mean(-1)),
        ("D_UniHard_RGNR_m", d_uh_nr.mean(-1)),
        ("D_WriteOutCS_m", d_wocs_nr.mean(-1)),
        ("D_WriteOutUni_m", d_wouh_nr.mean(-1)),
        ("D_WriteDualCS_m", d_wdcs_nr.mean(-1)),
        ("SUM_CS_DCS", z_r_cs + within_layer_rank_gauss(d_cs_nr.mean(-1))),
        ("SUM_CS_DUH", z_r_cs + within_layer_rank_gauss(d_uh_nr.mean(-1))),
        ("SUM_3P_WOutCS", z_r_cs + within_layer_rank_gauss(d_cs_nr.mean(-1)) + within_layer_rank_gauss(d_wocs_nr.mean(-1))),
        ("SUM_3P_WOutUni", z_r_cs + within_layer_rank_gauss(d_cs_nr.mean(-1)) + within_layer_rank_gauss(d_wouh_nr.mean(-1))),
        ("SUM_3P_WDualCS", z_r_cs + within_layer_rank_gauss(d_cs_nr.mean(-1)) + within_layer_rank_gauss(d_wdcs_nr.mean(-1))),
    ]
    mri_p23: Dict[str, Any] = {}
    for nm, sc in mri_items:
        st = _audit_2d(sc)
        mri_p23[nm] = st
        au, cp = st["mwAUC"], st["cap20"]
        print(
            f"    {nm:18s} | AUC={au[0]:.3f}/{au[1]:.3f}/{au[2]:.3f}/{au[3]:.3f} | "
            f"cap20(T/C/Ar/E/maxE)={cp['T']:.2f}/{cp['C']:.2f}/{cp['ArF3']:.2f}/{cp['EOS']:.2f}/{cp['maxL_EOS']:.2f} L20={st['Lift20']:+.3f} | rG={st['rGate']:+.2f} rW={st['rWd']:+.2f}",
            flush=True,
        )

    def _tr_obj(k: str) -> float:
        st = mri_p23[k]
        return (sum(st["mwAUC"]) / 4.0) + st["Lift20"] - 0.15 * max(0.0, st["cap20"]["maxL_EOS"] - 0.38)

    # Pre-committed `TRAIN` selector for `S3_FRONTIER`: best among `{SUM_CS_DUH, SUM_3P_WOutCS, SUM_3P_WOutUni, SUM_3P_WDualCS}`!
    s3_cands = [
        ("CS_UniDoor", "SUM_CS_DUH", [r_cs_nr, d_uh_nr]),
        ("3P_WOutCS", "SUM_3P_WOutCS", [r_cs_nr, d_cs_nr, d_wocs_nr]),
        ("3P_WOutUni", "SUM_3P_WOutUni", [r_cs_nr, d_cs_nr, d_wouh_nr]),
        ("3P_WDualCS", "SUM_3P_WDualCS", [r_cs_nr, d_cs_nr, d_wdcs_nr]),
    ]
    s3_pick = max(s3_cands, key=lambda x: _tr_obj(x[1]))
    print(f"  [Part A done in {time.time()-t_pa:.1f}s | TRAIN-Picked S3_FRONTIER=`{s3_pick[0]}` ({_tr_obj(s3_pick[1]):.4f})]", flush=True)
    report["part_a_mri"] = mri_p23
    report["part_a_s3_pick"] = s3_pick[0]
    _atomic_json_save(out_p, report)

    # ---- PART B: 5-SPEC SHOOTOUT (`S1_G24`, `S2_G35`, `S3_FRONTIER_G30`, `ISO_ActiveT_Match`, `R1_REV_Leader`) ----
    print(f"\n================ PART B: 5-SPEC 50% HALF-SPACE vs ACTIVE-ENERGY `ISO_ActiveT` & `R1_REV` ================", flush=True)
    ds_s1, st_s1 = build_halfspace_sum_door_field([r_cs_nr, d_cs_nr], gamma=2.4, dev=dev, reverse=False)
    ds_s2, st_s2 = build_halfspace_sum_door_field([r_cs_nr, d_cs_nr], gamma=3.5, dev=dev, reverse=False)
    ds_s3, st_s3 = build_halfspace_sum_door_field(s3_pick[2], gamma=3.0, dev=dev, reverse=False)

    s1_nm = "S1_HALF_CS_CS_G24"
    s2_nm = "S2_HALF_CS_CS_G35"
    s3_nm = f"S3_HALF_{s3_pick[0]}_G30"
    print(f"  [Field Stats] S1={st_s1} | S2={st_s2} | S3={st_s3}", flush=True)
    report["part_b_field_stats"] = {s1_nm: st_s1, s2_nm: st_s2, s3_nm: st_s3}

    def _eval_s1(nm: str, ds: Optional[torch.Tensor], iso_s: Optional[float]) -> Dict[str, Any]:
        ts = time.time()
        sp = make_p23_spec(nm, dev, engine.dtype, door_scale=ds, iso_moe_scale=iso_s)
        rows = score_eval_rpad_p23(engine, eval_suite, sp, pad_id=pad_id, check_axioms=True)
        ga = run_zerobleed_glk_arith_p23(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=36, arith_toks=20)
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
            "glk36_arith20": ga,
            "pad2200": None,
            "rows": rows,
        }
        print(
            f"  [{nm:26s}] {res['elapsed_s']:4.1f}s | ValT={res['val_triv']['p']:.3f}({res['val_triv']['m']:+5.1f},{res['val_triv']['c']}) "
            f"ValC={res['val_core']['p']:.3f}({res['val_core']['m']:+5.1f},{res['val_core']['c']}) "
            f"CN6={res['cn6_logic_m']:+4.1f} CD4={res['cd4_fliplang_m']:+4.1f} CW2={res['cw2_pyslice_m']:+4.1f} Y3={res['y3_arith1945_m']:+4.1f} "
            f"Yr={res['yr_triv']['m']:+4.1f}/{res['yr_core']['m']:+4.1f} 2H={res['two_hop']['p']:.3f}({res['two_hop']['m']:+4.1f}) EOS={res['eos']['p']:.3f} | "
            f"GLk36={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(d={ga['meta_dodge']},ec={ga['echo_parrot']}) Ar={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        return res

    s1_out: Dict[str, Any] = {}
    s1_out[s1_nm] = _eval_s1(s1_nm, ds_s1, None)
    s1_out[s2_nm] = _eval_s1(s2_nm, ds_s2, None)
    s1_out[s3_nm] = _eval_s1(s3_nm, ds_s3, None)

    # Critic #29 winsorized `_rank_key` (`[-10, +15]` margin cap + `ValC == 6/6` priority -> NO outlier hijacking!)
    def _rank_key(nm: str) -> Tuple[int, float]:
        r = s1_out[nm]
        ga = r["glk36_arith20"]
        ar_m = int(ga["arith8_math"].split("/")[0])
        ar_c = int(ga["arith8_concise"].split("/")[0])
        vc_ok = (r["val_core"]["c"] == "6/6")
        healthy = int(ar_m >= 7 and r["eos"]["p"] >= 0.90 and vc_ok and r["cw2_pyslice_m"] > 0.0)
        # Winsorized ValC mean (`[-10, +15]`)
        vc_win = sum(max(-10.0, min(15.0, row["seq_margin"])) for row in r["rows"] if row["fold"] == "val" and row["group"] == "core") / 6.0
        obj = (
            (13 - ga["total_leak"]) * 2.5
            - ga["meta_dodge"] * 1.0
            - ga["echo_parrot"] * 2.0
            - max(0.0, r["val_triv"]["m"]) * 0.8
            + ar_m * 2.0 + ar_c * 1.0
            + vc_win * 0.6 + r["eos"]["p"] * 4.0
        )
        return (healthy, obj)

    ranked_fwd = sorted([s1_nm, s2_nm, s3_nm], key=_rank_key, reverse=True)
    lead_nm, run2_nm = ranked_fwd[0], ranked_fwd[1]
    fwd_meta = {
        s1_nm: ([r_cs_nr, d_cs_nr], 2.4, ds_s1),
        s2_nm: ([r_cs_nr, d_cs_nr], 3.5, ds_s2),
        s3_nm: (s3_pick[2], 3.0, ds_s3),
    }
    l_sc_list, l_gam, ds_lead = fwd_meta[lead_nm]

    # Critic #29 EXACT Active-Energy L2 Retention Audit on `TRAIN` Trivia vs Core for Leader (`~1.5s`!)
    tr_triv_pids = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "trivia"][:3]
    tr_core_pids = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "core"][:3]
    alpha_act_T = measure_active_l2_retention_p23(engine, tr_triv_pids, ds_lead)
    alpha_act_C = measure_active_l2_retention_p23(engine, tr_core_pids, ds_lead)
    print(f"  [Active-Energy Audit `{lead_nm}`] alpha_act(TRAIN Trivia)={alpha_act_T:.4f} | alpha_act(TRAIN Core)={alpha_act_C:.4f} | unweighted mean_s={float(ds_lead.mean().item()):.4f}", flush=True)
    report["part_b_active_energy"] = {"leader": lead_nm, "alpha_act_T": alpha_act_T, "alpha_act_C": alpha_act_C, "unweighted_mean_s": round(float(ds_lead.mean().item()), 4)}

    # Spec 4: Critic #29 exact active-Trivia-matched isotropic control `ISO_ActiveT_Match`!
    s1_out["ISO_ActiveT_Match"] = _eval_s1("ISO_ActiveT_Match", None, alpha_act_T)

    # Spec 5: Exact bit-symmetric `-Z_wL` mirror `R1_REV_Leader`!
    ds_rev, st_rev = build_halfspace_sum_door_field(l_sc_list, gamma=l_gam, dev=dev, reverse=True)
    assert abs(st_rev["mean_s"] - float(ds_lead.mean().item())) < 1e-3, f"HalfSpace REV asymmetry: {st_rev}"
    rev_nm = f"R1_REV_{lead_nm}"
    s1_out[rev_nm] = _eval_s1(rev_nm, ds_rev, None)

    # Snapshot `PAD_2200` (`~3.1s` each!) on `ISO_ActiveT_Match`, Leader, Runner-up (if healthy), and `R1_REV_Leader`!
    pad_queue: List[Tuple[str, Optional[torch.Tensor], Optional[float]]] = [
        ("ISO_ActiveT_Match", None, alpha_act_T),
        (lead_nm, ds_lead, None),
        (rev_nm, ds_rev, None),
    ]
    if int(s1_out[run2_nm]["glk36_arith20"]["arith8_math"].split("/")[0]) >= 7:
        pad_queue.insert(2, (run2_nm, fwd_meta[run2_nm][2], None))

    for pnm, pds, piso in pad_queue:
        tp = time.time()
        sp = make_p23_spec(pnm, dev, engine.dtype, door_scale=pds, iso_moe_scale=piso)
        pr = score_pad2200_snapshot_p23(engine, pad_item, sp, eos_ids, max_greedy_toks=32)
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
    lr, ir, rr = s1_out[lead_nm], s1_out["ISO_ActiveT_Match"], s1_out[rev_nm]
    lga, iga, rga = lr["glk36_arith20"], ir["glk36_arith20"], rr["glk36_arith20"]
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
        and lr["val_core"]["c"] == "6/6"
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
        sp_l = make_p23_spec(lead_nm, dev, engine.dtype, door_scale=ds_lead)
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
            txts, gids_l = greedy_zerobleed_batched_p23(engine, [p_ids], sp_l, eos_ids, pad_id, [cap])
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
                txts, gids_l = greedy_zerobleed_batched_p23(engine, [p_ids, p_ids], sp_l, eos_ids, pad_id, [cap, cap])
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
        print(f"\n[Part C SKIPPED] `{lead_nm}` did not clear hardened Stage-1 + ISO_ActiveT + REV + PAD<=0 gate.", flush=True)

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 23 DONE in {report['total_elapsed_s']}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
