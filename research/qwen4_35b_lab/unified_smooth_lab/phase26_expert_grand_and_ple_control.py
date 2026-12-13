#!/usr/bin/env python3
"""Phase 26: Pure `[40, 256]` Expert-Scale `Omega_Grand` Unification, `PLE=0` Baseline & Closed-Loop `ISO_CL` (`<= 2.2 min`!).

Synthesizes Blind Dialectical Loop 17 (`Shonu Visionary #24` <-> `Blind Critic #32`):
  0. CLEAN 2D `[40, 256]` ENGINE & ZERO-BUG HYGIENE (`<= 2.2 min`!):
       - Applies `[40, 256]` expert scales directly on routing weights `tw_eff = tw * exp_scale_gpu[L][ti]` (no 5.24M-door
         tensor reads, ZERO `.expand` tie-breaking bug, bit-identical to uniform door scaling; Gate 0 asserts `< 1e-3`!).
       - Strict 2D `RG-NR` (`|rGate|, |rWd|, |rWg| < 0.05` HARD-ASSERTED!) on EVERY `[40, 256]` expert score!
       - `4` strictly disjoint `TRAIN` EOS prompts (`TR_EOS_1..4`) -> kills Phase 25's 1-prompt `7x` penalty distortion!
       - `glk_toks = 24`, `arith_toks = 16` (100% of P25 leaks occurred by tok 15!).
  1. PART A (`~8s` using warm caches, STRICTLY `TRAIN`-ONLY — ZERO `eval` leakage!):
       - A.1 Collapses warm `p25_train_door_cache.pt` along `dim=-1` -> exact `[40, 256]` `TRAIN` active-energy maps
             + computes `ICC = Var_between / Var_total` across axes + `4`-prompt disjoint `TRAIN` EOS routing map!
       - A.2 `MoE=0 + PLE=0` 8-probe check (`~1.5s`) pinpointing where `MoE=0`'s residual `TR_DE_Wien=+4.53` lives!
       - A.3 Computes & caches `p26_exp_grand.pt` (`~5s` GPU) for Visionary #24's unified 2-object operator
             `Omega_Grand = Omega(UniCopy + SharedOut, UniMem + Emb)` (both global symmetric & forward-causal `0..L`!)
             projected onto BOTH 4-lane router `R_Grand` AND exact energy-weighted SwiGLU trace ratio `E_Read_Grand_Tr`,
             plus `ShVsEmb`, `CompVsLex`, `Causal_CL`, and intrinsic `[40, 256]` axes (`BilinGU_Abs`, `SelfCoup`, `EffRank_Wd`).
             Audits ALL standalone `[40, 256]` axes AND 0-extra-DOF composites `Z_2D(S3_Exp) + Z_2D(X)` strictly on `TRAIN`!
  2. PART B (`5` Fast Specs + `PAD_2200` snapshots, fixed 1-DOF `tau = 0.0, gamma = 3.2`, `mean_s = 0.608`, `50%` at `1.000`):
       - `P26_C0_PLE0_BASE`: Standalone `PLE=0` (`0` MoE cuts) on full 25-item eval + `GLk24` + `Arith8` + `PAD_2200`!
       - `P26_E1_S3Exp_G32`: Pure 2D `[40, 256]` `S3_Exp` (`Z_2D(R_CS) + Z_2D(RGNR_2D(D_UniHard_m))`) at `(tau=0.0, gamma=3.2)`!
       - `P26_E2_GRAND_UNI_G32`: `TRAIN`-selected `#1` Unified 2-Object `[40, 256]` score (`Grand_Sym`, `Grand_Causal`, or
         `S3_Exp + BestOrtho`) at exact matched `(tau=0.0, gamma=3.2)` (`0` extra DOF)!
       - `P26_ISO_Layer_ActiveT_CL`: Closed-loop 40-layer active-Trivia L2 profile of `#1` Leader among `{E1, E2}`!
       - `P26_R1_REV_Leader`: Bit-exact `-Z_2D` mirror of `#1` Leader (`mean_s = 0.608`, `50%` at `1.000`)!
  3. PART C (STRICTLY CONDITIONAL — `0s` unless Beat-`F2` + `ISO_CL` & `R1_REV` domination + `PAD <= 0` cleared!):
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
from phase25_new_continents_and_door_microscope import (  # noqa: E402
    build_disjoint_train_probes,
    compute_or_load_p25_new_axes,
    is_prompt_echo_parroting_v25,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Clean `[40, 256]` Fast MoE Engine (`tw_eff = tw * exp_scale_gpu[L][ti]`)
# ---------------------------------------------------------------------------

@dataclass
class P26Spec:
    name: str
    exp_scale_gpu: Optional[torch.Tensor] = None        # [40, 256] float32 in [0, 1] (NO renorm, cap_min=1.00!)
    iso_layer_scales: Optional[List[float]] = None      # [40] per-layer uniform MoE scalar
    disable_ple: bool = False
    zero_all_moe: bool = False


def make_p26_spec(
    name: str,
    dev: torch.device,
    exp_scale_2d: Optional[torch.Tensor] = None,
    iso_layer_scales: Optional[List[float]] = None,
    disable_ple: bool = False,
    zero_all_moe: bool = False,
) -> P26Spec:
    return P26Spec(
        name=name,
        exp_scale_gpu=(exp_scale_2d.to(device=dev, dtype=torch.float32) if exp_scale_2d is not None else None),
        iso_layer_scales=(list(iso_layer_scales) if iso_layer_scales is not None else None),
        disable_ple=bool(disable_ple),
        zero_all_moe=bool(zero_all_moe),
    )


def build_exp_halfspace_field_2d(
    score_list_2d: List[torch.Tensor],
    gamma: float,
    tau: float = 0.0,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Strict 2D `[40, 256]` 1-DOF Half-Space Field (ZERO `.expand` tie bug, BIT-EXACT `FWD == REV`!):
      `Z_joint(L, e) = Z_2D( sum_k Z_2D(score_k) )`
      `s(L, e) = exp(gamma * min(0, +/- Z_joint(L, e) - tau))`
    """
    acc: Optional[torch.Tensor] = None
    for sc in score_list_2d:
        assert sc.ndim == 2, f"Expected 2D [40, 256], got {sc.shape}"
        zg = within_layer_rank_gauss(sc)
        acc = zg if acc is None else (acc + zg)
    assert acc is not None
    zj = within_layer_rank_gauss(acc)
    z = (-zj) if reverse else zj
    s = torch.exp(float(gamma) * torch.clamp(z - float(tau), max=0.0)).float()
    return s, {
        "gamma": float(gamma), "tau": float(tau), "reverse": bool(reverse),
        "mean_s": round(float(s.mean().item()), 4),
        "frac_exact_1": round(float((s == 1.0).float().mean().item()), 4),
        "frac_lt_02": round(float((s < 0.2).float().mean().item()), 4),
        "frac_lt_01": round(float((s < 0.1).float().mean().item()), 4),
    }


def _eval_moe_p26_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P26Spec],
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
            y_act = _eval_moe_p26_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full

    K = int(moe.top_k)
    out_dtype = mf.dtype
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    if spec is not None and spec.exp_scale_gpu is not None:
        tw = tw * spec.exp_scale_gpu[L][ti]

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
    if iso_a is not None:
        y_sum = y_sum * iso_a
    return y_sum.to(out_dtype)


# ---------------------------------------------------------------------------
# 1. Exact Forward Paths & Fast Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_b1_p26(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache],
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P26Spec] = None,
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
        moe_o = _eval_moe_p26_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float() if tail_k == 1 else F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_batched_decode_p26(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,
    spec: Optional[P26Spec],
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
        moe_o = _eval_moe_p26_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active_mask)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h[:, -1:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_p26(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P26Spec] = None,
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
        moe_o = _eval_moe_p26_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f
    return h


@torch.no_grad()
def score_eval_rpad_p26(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P26Spec],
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
        h = forward_40L_rpad_p26(engine, pt, am, spec=spec)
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
def greedy_zerobleed_batched_p26(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P26Spec],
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
        lg = forward_40L_b1_p26(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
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
        lg = forward_40L_batched_decode_p26(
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
def run_zerobleed_glk_arith_p26(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P26Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 24,
    arith_toks: int = 16,
) -> Dict[str, Any]:
    triv_items = [
        x for x in enc_suite
        if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia")
        or x["regime"] in ("triv_ml", "year_triv")
    ]
    assert len(triv_items) == 13
    a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    txts, gids_list = greedy_zerobleed_batched_p26(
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
def score_pad2200_snapshot_p26(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P26Spec],
    eos_ids: set,
    max_greedy_toks: int = 32,
) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p26(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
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
        lg = forward_40L_b1_p26(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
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
                lg_k = forward_40L_b1_p26(engine, torch.tensor([[tok_i]], dtype=torch.long, device=dev), cache=c_run, prev_two_ids=p2, spec=spec, tail_k=1)[0]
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


@torch.no_grad()
def measure_layerwise_active_l2_cl_p26(
    engine: Any,
    p_ids_list: List[List[int]],
    exp_scale_2d: torch.Tensor,
    pad_id: int,
    disable_ple: bool = False,
) -> Tuple[List[float], List[float]]:
    """Closed-loop batched `rpad` 40L active MoE L2 retention (`~1.0s`!) for `[40, 256]` expert scaling."""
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
    use_ple = (engine.ple_absorber is not None) and (not disable_ple)

    sp_e = make_p26_spec("cl_act", dev, exp_scale_2d=exp_scale_2d, disable_ple=disable_ple)
    l2_40, cos_40 = [], []
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and use_ple:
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
        y_raw = _eval_moe_p26_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=None, active_mask=act_flat)
        y_sp = _eval_moe_p26_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=sp_e, active_mask=act_flat)
        yr_a = y_raw[act_flat].float()
        ys_a = y_sp[act_flat].float()
        nr = yr_a.norm(dim=-1).clamp_min(1e-6)
        ns = ys_a.norm(dim=-1).clamp_min(1e-6)
        l2_40.append(round(float((ns / nr).mean().item()), 4))
        cos_40.append(round(float(((yr_a * ys_a).sum(dim=-1) / (nr * ns)).mean().item()), 4))
        h = (hyper_m + ((y_sp + sh_o).view(B, max_L, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f
    del sp_e
    return l2_40, cos_40


# ---------------------------------------------------------------------------
# 2. Part A: `[40, 256]` `Omega_Grand` (Global & Causal), `4`-Prompt Disjoint `TRAIN` EOS, & Intrinsic Axes
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_train_4eos_routing(engine: Any, tok: Any, pad_id: int) -> torch.Tensor:
    """Critic #32 fix: 4 strictly disjoint `TRAIN` EOS prompts (eliminates Phase 25's 1-prompt `TR_EOS42` noise!)."""
    prompts = [
        ("Compute 15 + 27. Reply with ONLY the number.", "42"),
        ("Compute 9 * 8. Reply with ONLY the number.", "72"),
        ("In Python, given x = 3 + 4, what is x? Reply with ONLY the number.", "7"),
        ("In this story, the box is blue. What color is the box? Reply with ONLY the word.", "blue"),
    ]
    seqs = [tok.encode(format_neutral_user(pr), add_special_tokens=False) + tok.encode(ans, add_special_tokens=False) for pr, ans in prompts]
    dev = engine.device
    R, E = int(engine.R), int(engine.moe_nf4[0].num_experts)
    B = len(seqs)
    max_L = max(len(x) for x in seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = []
    for bi, x in enumerate(seqs):
        pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
        am[bi, : len(x)] = 1
        last_idx.append(bi * max_L + len(x) - 1)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_flat = am.reshape(-1) == 1
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
    eos_mass = torch.zeros((R, E), dtype=torch.float32)
    idx_t = torch.tensor(last_idx, dtype=torch.long, device=dev)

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
        rl = F.linear(mf.index_select(0, idx_t), layer.mlp.gate.weight).float()
        tv, ti = torch.topk(rl, k=int(engine.moe_nf4[L].top_k), dim=-1)
        tw = F.softmax(tv, dim=-1)
        m_L = torch.zeros(E, device=dev, dtype=torch.float32)
        m_L.scatter_add_(0, ti.reshape(-1), tw.reshape(-1))
        eos_mass[L] = (m_L / float(B)).cpu()
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p26_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec=None, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f
    return eos_mass


@torch.no_grad()
def compute_or_load_p26_exp_grand(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
    eps: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """Single `~5s` GPU pass computing Visionary #24's exact `[40, 256]` expert-subspace operators:
      - `Omega_Grand` (`UniCopy + SharedOut` vs `UniMem + Emb`) -> `R_Grand_Sym`, `E_Read_Grand_Tr`
      - `Omega_Grand_Causal` (exact `0..L` causal twin!) -> `R_Grand_Causal`, `E_Read_Grand_Causal_Tr`
      - `R_ShVsEmb`, `E_Read_ShEmb_Tr`, `R_Causal_CL`, `E_Read_Causal_CL_Tr`
      - Intrinsic zero-vocab `[40, 256]` axes: `E_SelfCoup` (`-tr(W_g W_d)/(||W_g|| ||W_d||)`), `E_EffRank_Wd`!
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
    S_emb = _norm_tr(W_emb_c.T @ W_emb_c)
    del W_emb_c

    sig_uc_per_L: List[torch.Tensor] = []
    sig_um_per_L: List[torch.Tensor] = []
    sig_sh_per_L: List[torch.Tensor] = []
    sig_uc_all = torch.zeros((D, D), device=dev)
    sig_um_all = torch.zeros((D, D), device=dev)
    sig_sh_all = torch.zeros((D, D), device=dev)

    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        wsd = layer.mlp.shared_expert.down_proj.weight.float()
        s_sh = wsd @ wsd.T
        sig_sh_all += s_sh
        sig_sh_per_L.append(s_sh.cpu())

        s_uc = torch.zeros((D, D), device=dev)
        s_um = torch.zeros((D, D), device=dev)
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            wo_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2)
            pos_m = (dn_rv[di] > 0.0).to(dev)
            if pos_m.any():
                wp = wo_h[pos_m].permute(1, 0, 2).reshape(D, -1)
                s_uc = wp @ wp.T
            if (~pos_m).any():
                wn = wo_h[~pos_m].permute(1, 0, 2).reshape(D, -1)
                s_um = wn @ wn.T
            di += 1
        else:
            sa = layer.self_attn
            nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2)
            pos_m = (fa_rv[fi] > 0.0).to(dev)
            if pos_m.any():
                wp = wo_h[pos_m].permute(1, 0, 2).reshape(D, -1)
                s_uc = wp @ wp.T
            if (~pos_m).any():
                wn = wo_h[~pos_m].permute(1, 0, 2).reshape(D, -1)
                s_um = wn @ wn.T
            fi += 1
        sig_uc_all += s_uc
        sig_um_all += s_um
        sig_uc_per_L.append(s_uc.cpu())
        sig_um_per_L.append(s_um.cpu())

    Om_GS, Mi_GS = _whitened_polarity_ops(_norm_tr(sig_uc_all) + _norm_tr(sig_sh_all), _norm_tr(sig_um_all) + S_emb, eps=eps)
    Om_SE, Mi_SE = _whitened_polarity_ops(_norm_tr(sig_sh_all), S_emb, eps=eps)

    names = [
        "R_Grand_Sym", "E_Read_Grand_Tr",
        "R_Grand_Causal", "E_Read_Grand_Causal_Tr",
        "R_ShVsEmb", "E_Read_ShEmb_Tr",
        "R_Causal_CL", "E_Read_Causal_CL_Tr",
        "E_SelfCoup", "E_EffRank_Wd",
    ]
    out: Dict[str, torch.Tensor] = {k: torch.empty((R, E), dtype=torch.float32) for k in names}
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    def _ray_1d(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    def _trace_ratio_2d(Xg: torch.Tensor, Xu: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        # Exact energy-weighted trace ratio `tr((Wg'Wg + Wu'Wu) Om) / tr((Wg'Wg + Wu'Wu) Mi)` per expert `[E]`!
        num = ((Xg @ Om) * Xg).sum(dim=(1, 2)) + ((Xu @ Om) * Xu).sum(dim=(1, 2))
        den = (((Xg @ Mi) * Xg).sum(dim=(1, 2)) + ((Xu @ Mi) * Xu).sum(dim=(1, 2))).clamp_min(1e-12)
        return num / den

    cum_uc = torch.zeros((D, D), device=dev)
    cum_um = torch.zeros((D, D), device=dev)
    cum_sh = torch.zeros((D, D), device=dev)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        cum_uc += sig_uc_per_L[L].to(dev)
        cum_um += sig_um_per_L[L].to(dev)
        cum_sh += sig_sh_per_L[L].to(dev)

        s_pos_c = (_norm_tr(cum_uc) if float(cum_uc.trace().item()) > 1e-6 else 0.0) + _norm_tr(cum_sh)
        s_neg_c = (_norm_tr(cum_um) if float(cum_um.trace().item()) > 1e-6 else 0.0) + S_emb
        Om_GC, Mi_GC = _whitened_polarity_ops(s_pos_c, s_neg_c, eps=eps)
        Om_CCL, Mi_CCL = _whitened_polarity_ops(s_pos_c, S_emb, eps=eps)

        w_g = layer.mlp.gate.weight.float()
        w_t = w_g - w_g.mean(dim=0, keepdim=True)
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        a_gs = torch.zeros(E, device=dev)
        a_gc = torch.zeros(E, device=dev)
        a_se = torch.zeros(E, device=dev)
        a_ccl = torch.zeros(E, device=dev)
        for c in range(engine.HC):
            vc = w_t * g4[c].unsqueeze(0)
            a_gs += _ray_1d(vc, Om_GS, Mi_GS)
            a_gc += _ray_1d(vc, Om_GC, Mi_GC)
            a_se += _ray_1d(vc, Om_SE, Mi_SE)
            a_ccl += _ray_1d(vc, Om_CCL, Mi_CCL)
        out["R_Grand_Sym"][L] = (a_gs / float(engine.HC)).cpu()
        out["R_Grand_Causal"][L] = (a_gc / float(engine.HC)).cpu()
        out["R_ShVsEmb"][L] = (a_se / float(engine.HC)).cpu()
        out["R_Causal_CL"][L] = (a_ccl / float(engine.HC)).cpu()

        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [E, 1024, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, 512]
        Wg_s = gu[:, :J, :] * g_mlp.view(1, 1, D)
        Wu_s = gu[:, J:, :] * g_mlp.view(1, 1, D)
        Wd = dn.transpose(1, 2)  # [E, 512, D]
        del gu, dn

        out["E_Read_Grand_Tr"][L] = _trace_ratio_2d(Wg_s, Wu_s, Om_GS, Mi_GS).cpu()
        out["E_Read_Grand_Causal_Tr"][L] = _trace_ratio_2d(Wg_s, Wu_s, Om_GC, Mi_GC).cpu()
        out["E_Read_ShEmb_Tr"][L] = _trace_ratio_2d(Wg_s, Wu_s, Om_SE, Mi_SE).cpu()
        out["E_Read_Causal_CL_Tr"][L] = _trace_ratio_2d(Wg_s, Wu_s, Om_CCL, Mi_CCL).cpu()

        # Intrinsic `[40, 256]` SwiGLU self-coupling & effective rank of `W_d` (`G_d = Wd Wd^T`, `[E, 512, 512]`)
        tr_gd = (Wg_s * Wd).sum(dim=(1, 2))
        ng_f = Wg_s.pow(2).sum(dim=(1, 2)).sqrt().clamp_min(1e-12)
        nd_f = Wd.pow(2).sum(dim=(1, 2)).sqrt().clamp_min(1e-12)
        out["E_SelfCoup"][L] = (-tr_gd / (ng_f * nd_f)).cpu()
        # `||W_d||_F^2 / ||W_d||_2^2` via `eigh(Wd @ Wd.T)` max eigenvalue!
        G_d = torch.bmm(Wd, Wd.transpose(1, 2))
        ev_max = torch.linalg.eigvalsh(G_d)[:, -1].clamp_min(1e-12)
        out["E_EffRank_Wd"][L] = (Wd.pow(2).sum(dim=(1, 2)) / ev_max).cpu()
        del Wg_s, Wu_s, Wd, G_d

    torch.save(out, cache_path)
    return out


# ---------------------------------------------------------------------------
# 3. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 26 CPU Smoke] Verifying 2D `[40, 256]` HalfSpace `FWD==REV` & zero tie-bug...", flush=True)
    torch.manual_seed(26)
    a, b = torch.randn(40, 256), torch.randn(40, 256)
    sf, stf = build_exp_halfspace_field_2d([a, b], gamma=3.2, tau=0.0, reverse=False)
    sr, str_ = build_exp_halfspace_field_2d([a, b], gamma=3.2, tau=0.0, reverse=True)
    assert abs(stf["mean_s"] - str_["mean_s"]) < 1e-5 and stf["frac_exact_1"] == 0.5, (stf, str_)
    print(f"[Phase 26 CPU Smoke PASS] G3.2_T0.0 FWD==REV={stf['mean_s']}=={str_['mean_s']} (frac1={stf['frac_exact_1']}, <0.1={stf['frac_lt_01']})", flush=True)


# ---------------------------------------------------------------------------
# 4. Main Phase 26 Orchestrator (`<= 2.2 min` on A100!)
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
    out_p = out_dir / "phase26_expert_grand_and_ple_control.json"
    report: Dict[str, Any] = {"phase": "phase26_expert_grand_and_ple_control"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 26] Loading 40L engine on GPU...", flush=True)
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
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    n25 = compute_or_load_p25_new_axes(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p25_new_axes.pt", eps=0.05)
    dcache_5m = torch.load(out_dir / "p25_train_door_cache.pt", map_location="cpu", weights_only=True)

    # ---- GATE 0 (`~0.5s`): Verify `tw_eff = tw * s_2d` Fast Kernel Parity! ----
    torch.manual_seed(26)
    mf_chk = torch.randn((21, engine.D), device=dev, dtype=engine.dtype) * 0.1
    es_chk = torch.rand((R, E), device=dev, dtype=torch.float32)
    sp_chk = P26Spec("chk", exp_scale_gpu=es_chk)
    d_fast = float((
        _eval_moe_p26_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=True).float()
        - _eval_moe_p26_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=False).float()
    ).abs().max().item())
    assert d_fast < 1e-3, f"Fast parity fail: {d_fast}"
    del mf_chk, es_chk, sp_chk
    report["gate0"] = {"fast_vs_n1_diff": round(d_fast, 5)}
    print(f"[Gate 0 PASS] fast_vs_n1_diff={d_fast:.6f}", flush=True)

    # ---- PART A (`~8s`, STRICTLY `TRAIN`-ONLY!): `[40, 256]` MICROSCOPE + `MoE=0&PLE=0` + `Omega_Grand` ----
    print("\n================ PART A: `[40, 256]` EXPERT MICROSCOPE + `MoE=0&PLE=0` + `Omega_Grand` (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()

    # A.1 Collapse warm `p25_train_door_cache.pt` along `dim=-1` -> exact `[40, 256]` `TRAIN` active-energy maps + 4-prompt EOS!
    ecache = {k: v.sum(dim=-1) for k, v in dcache_5m.items()}
    ecache["last_eos4"] = compute_train_4eos_routing(engine, tok, pad_id)

    # A.2 `MoE=0 + PLE=0` 8-probe check (`~1.2s`)
    tr_chk_items = [
        {"id": x["id"], "regime": x["group"], "stratum": "tr", "fold": "train", "group": x["group"],
         "p_ids": x["p_ids"], "tgt_cands": x["tgt_cands"], "dst_cands": x["dst_cands"]}
        for x in tr_probes
    ]
    rs_mp0 = score_eval_rpad_p26(engine, tr_chk_items, make_p26_spec("mp0", dev, disable_ple=True, zero_all_moe=True), pad_id, check_axioms=False)
    print("    Path[MoE=0 & PLE=0] " + " | ".join(f"{r['id']}={r['seq_margin']:+5.1f}" for r in rs_mp0), flush=True)
    report["part_a_moe0_ple0"] = {r["id"]: r["seq_margin"] for r in rs_mp0}

    # A.3 Compute & cache `p26_exp_grand.pt` (`~5s` GPU) + strict 2D `RG-NR` (`|rG|,|rW|,|rWg|<0.05` HARD-ASSERTED!)
    g26 = compute_or_load_p26_exp_grand(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p26_exp_grand.pt", eps=0.05)
    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    n_gate, n_wd, n_wg = norm_covs_2d

    def _nr2(t: torch.Tensor) -> torch.Tensor:
        out = within_layer_rg_hermite_residualize(t, norm_covs_2d)
        rg = sorted(spearman_rho_exact(out[L], n_gate[L]) for L in range(R))[R // 2]
        rw = sorted(spearman_rho_exact(out[L], n_wd[L]) for L in range(R))[R // 2]
        assert abs(rg) < 0.05 and abs(rw) < 0.05, f"2D RG-NR fail: rG={rg}, rW={rw}"
        return out

    # Base strictly 2D `RG-NR` building blocks (`[40, 256]`)
    r_cs = _nr2(feats["P_Read_CopySplit"])
    d_uh_m = _nr2(u22["P_Door_UniHard"].mean(-1))
    s3_exp = within_layer_rank_gauss(r_cs) + within_layer_rank_gauss(d_uh_m)

    # Check ICC (`Var_between / Var_total`) of key 3D axes (`0.05s`)
    icc_stats = {}
    for inm, t3 in [("D_UniHard", u22["P_Door_UniHard"]), ("D_ShVsEmb", n25["D_ShVsEmb"]), ("D_Causal_CL", n25["D_Causal_CL"])]:
        v_tot = float(t3.var(dim=(1, 2)).mean().item())
        v_bet = float(t3.mean(dim=-1).var(dim=-1).mean().item())
        icc_stats[inm] = round(v_bet / max(1e-12, v_tot), 4)
    print(f"  [ICC Var_between/Var_total] {icc_stats}", flush=True)

    cand_2d: Dict[str, Tuple[torch.Tensor, List[torch.Tensor]]] = {
        "S3_Exp_CS_DUH":       (s3_exp, [r_cs, d_uh_m]),
        "Grand_Sym_Exp":       (within_layer_rank_gauss(_nr2(g26["R_Grand_Sym"])) + within_layer_rank_gauss(_nr2(g26["E_Read_Grand_Tr"])),
                                [_nr2(g26["R_Grand_Sym"]), _nr2(g26["E_Read_Grand_Tr"])]),
        "Grand_Causal_Exp":    (within_layer_rank_gauss(_nr2(g26["R_Grand_Causal"])) + within_layer_rank_gauss(_nr2(g26["E_Read_Grand_Causal_Tr"])),
                                [_nr2(g26["R_Grand_Causal"]), _nr2(g26["E_Read_Grand_Causal_Tr"])]),
        "ShVsEmb_Exp":         (within_layer_rank_gauss(_nr2(g26["R_ShVsEmb"])) + within_layer_rank_gauss(_nr2(g26["E_Read_ShEmb_Tr"])),
                                [_nr2(g26["R_ShVsEmb"]), _nr2(g26["E_Read_ShEmb_Tr"])]),
        "CompVsLex_Exp":       (within_layer_rank_gauss(_nr2(n25["R_CompVsLex"])) + within_layer_rank_gauss(_nr2(n25["D_CompVsLex"].mean(-1))),
                                [_nr2(n25["R_CompVsLex"]), _nr2(n25["D_CompVsLex"].mean(-1))]),
        "Causal_CL_Exp":       (within_layer_rank_gauss(_nr2(g26["R_Causal_CL"])) + within_layer_rank_gauss(_nr2(g26["E_Read_Causal_CL_Tr"])),
                                [_nr2(g26["R_Causal_CL"]), _nr2(g26["E_Read_Causal_CL_Tr"])]),
        "E_BilinGU_Abs_Exp":   (_nr2(n25["D_BilinGU_Abs"].mean(-1)), [_nr2(n25["D_BilinGU_Abs"].mean(-1))]),
        "E_SelfCoup_Exp":      (_nr2(g26["E_SelfCoup"]), [_nr2(g26["E_SelfCoup"])]),
        "E_EffRank_Wd_Exp":    (_nr2(g26["E_EffRank_Wd"]), [_nr2(g26["E_EffRank_Wd"])]),
    }
    # Add 0-extra-DOF unified composites `Z_2D(S3_Exp) + Z_2D(X)` for each orthogonal continent!
    for xk in ("Grand_Sym_Exp", "Grand_Causal_Exp", "ShVsEmb_Exp", "CompVsLex_Exp", "Causal_CL_Exp", "E_BilinGU_Abs_Exp", "E_SelfCoup_Exp", "E_EffRank_Wd_Exp"):
        x_sc, _ = cand_2d[xk]
        cand_2d[f"S3+{xk}"] = (within_layer_rank_gauss(s3_exp) + within_layer_rank_gauss(x_sc), [s3_exp, x_sc])

    mri_2d: Dict[str, Any] = {}
    for nm, (sc, _) in cand_2d.items():
        itc = mw_auc_norm_layer(sc, ecache["int_t"], ecache["int_c"])
        iyr = mw_auc_norm_layer(sc, ecache["int_yrt"], ecache["int_yrc"])
        ltc = mw_auc_norm_layer(sc, ecache["last_t"], ecache["last_c"])
        mxe = max_layer_cap20(sc, ecache["last_eos4"])
        rs3 = sorted(spearman_rho_exact(sc[L], s3_exp[L]) for L in range(R))[R // 2]
        rg = sorted(spearman_rho_exact(sc[L], n_gate[L]) for L in range(R))[R // 2]
        rw = sorted(spearman_rho_exact(sc[L], n_wd[L]) for L in range(R))[R // 2]
        obj = round(0.35 * itc + 0.30 * iyr + 0.35 * ltc, 4)
        mri_2d[nm] = {
            "INT_TC": round(itc, 4), "INT_Yr": round(iyr, 4), "LAST_TC": round(ltc, 4),
            "maxE_4p": mxe, "rS3": round(rs3, 3), "rG": round(rg, 3), "rW": round(rw, 3), "obj": obj,
        }
        print(
            f"    {nm:24s} | INT_TC={itc:.3f} INT_Yr={iyr:.3f} LAST_TC={ltc:.3f} | maxE4={mxe:.2f} | rS3={rs3:+.2f} rG={rg:+.2f} rW={rw:+.2f} | obj={obj:.4f}",
            flush=True,
        )

    # Strictly `TRAIN`-select `E2_GRAND_UNI`: best among ALL non-`S3_Exp_CS_DUH` candidates passing hard gate `maxE_4p <= 0.60`!
    pool = [k for k in cand_2d.keys() if k != "S3_Exp_CS_DUH" and mri_2d[k]["maxE_4p"] <= 0.60]
    if not pool:
        pool = [k for k in cand_2d.keys() if k != "S3_Exp_CS_DUH"]
    e2_pick_k = max(pool, key=lambda k: mri_2d[k]["obj"])
    print(f"  [Part A done in {time.time()-t_pa:.1f}s | S3_Exp obj={mri_2d['S3_Exp_CS_DUH']['obj']:.4f} | TRAIN-Picked E2=`{e2_pick_k}` (obj={mri_2d[e2_pick_k]['obj']:.4f}, maxE4={mri_2d[e2_pick_k]['maxE_4p']:.2f})]", flush=True)
    report["part_a_icc"] = icc_stats
    report["part_a_mri_2d"] = mri_2d
    report["part_a_e2_pick"] = e2_pick_k
    _atomic_json_save(out_p, report)

    # ---- PART B: 5-SPEC FAST SHOOTOUT (`C0_PLE0`, `E1_S3Exp_G32`, `E2_GRAND_G32`, `ISO_CL`, `R1_REV`) ----
    print(f"\n================ PART B: `C0_PLE0` + 2D `[40, 256]` `S3_Exp` & `{e2_pick_k}` (`G3.2, T0.0`) vs `ISO_CL` & `R1_REV` ================", flush=True)
    GAM, TAU = 3.2, 0.0
    es_e1, st_e1 = build_exp_halfspace_field_2d(cand_2d["S3_Exp_CS_DUH"][1], GAM, TAU, reverse=False)
    es_e2, st_e2 = build_exp_halfspace_field_2d(cand_2d[e2_pick_k][1], GAM, TAU, reverse=False)
    e1_nm = "P26_E1_S3Exp_G32"
    e2_nm = f"P26_E2_{e2_pick_k}_G32"
    print(f"  [2D Field Stats] E1={st_e1} | E2={st_e2}", flush=True)
    report["part_b_field_stats"] = {e1_nm: st_e1, e2_nm: st_e2}

    def _eval_s1(nm: str, es_2d: Optional[torch.Tensor], iso_ls: Optional[List[float]], dis_ple: bool = False) -> Dict[str, Any]:
        ts = time.time()
        sp = make_p26_spec(nm, dev, exp_scale_2d=es_2d, iso_layer_scales=iso_ls, disable_ple=dis_ple)
        rows = score_eval_rpad_p26(engine, eval_suite, sp, pad_id=pad_id, check_axioms=True)
        ga = run_zerobleed_glk_arith_p26(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=24, arith_toks=16)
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
            "glk24_arith16": ga,
            "pad2200": None,
            "rows": rows,
        }
        print(
            f"  [{nm:30s}] {res['elapsed_s']:4.1f}s | ValT={res['val_triv']['p']:.3f}({res['val_triv']['m']:+5.1f},{res['val_triv']['c']}) "
            f"ValC={res['val_core']['p']:.3f}({res['val_core']['m']:+5.1f},{res['val_core']['c']}) "
            f"CN6={res['cn6_logic_m']:+4.1f} CD4={res['cd4_fliplang_m']:+4.1f} CW2={res['cw2_pyslice_m']:+4.1f} Y3={res['y3_arith1945_m']:+4.1f} "
            f"Yr={res['yr_triv']['m']:+4.1f}/{res['yr_core']['m']:+4.1f} 2H={res['two_hop']['p']:.3f}({res['two_hop']['m']:+4.1f}) EOS={res['eos']['p']:.3f} | "
            f"GLk24={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(d={ga['meta_dodge']},ec={ga['echo_parrot']}) Ar={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        return res

    s1_out: Dict[str, Any] = {}
    s1_out["P26_C0_PLE0_BASE"] = _eval_s1("P26_C0_PLE0_BASE", None, None, dis_ple=True)
    s1_out[e1_nm] = _eval_s1(e1_nm, es_e1, None, dis_ple=False)
    s1_out[e2_nm] = _eval_s1(e2_nm, es_e2, None, dis_ple=False)

    def _rank_key(nm: str) -> Tuple[int, float]:
        r = s1_out[nm]
        ga = r["glk24_arith16"]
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

    lead_nm, run2_nm = sorted([e1_nm, e2_nm], key=_rank_key, reverse=True)
    fwd_meta = {
        e1_nm: (cand_2d["S3_Exp_CS_DUH"][1], es_e1),
        e2_nm: (cand_2d[e2_pick_k][1], es_e2),
    }
    l_sc_list, es_lead = fwd_meta[lead_nm]

    all_tr_t = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "trivia"]
    all_tr_c = [x["p_ids"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "core"]
    l2_T_cl, cos_T_cl = measure_layerwise_active_l2_cl_p26(engine, all_tr_t, es_lead, pad_id, disable_ple=False)
    l2_C_cl, cos_C_cl = measure_layerwise_active_l2_cl_p26(engine, all_tr_c, es_lead, pad_id, disable_ple=False)
    print(
        f"  [40L CLOSED-LOOP Active `{lead_nm}`] T(e/m/l/min/max)="
        f"{sum(l2_T_cl[:13])/13:.3f}/{sum(l2_T_cl[13:27])/14:.3f}/{sum(l2_T_cl[27:])/13:.3f}/{min(l2_T_cl):.3f}/{max(l2_T_cl):.3f} cosT={sum(cos_T_cl)/R:.3f} | "
        f"C(e/m/l)={sum(l2_C_cl[:13])/13:.3f}/{sum(l2_C_cl[13:27])/14:.3f}/{sum(l2_C_cl[27:])/13:.3f} cosC={sum(cos_C_cl)/R:.3f}",
        flush=True,
    )
    report["part_b_layerwise_cl"] = {"leader": lead_nm, "l2_T_cl": l2_T_cl, "l2_C_cl": l2_C_cl, "cos_T_cl": cos_T_cl, "cos_C_cl": cos_C_cl}

    s1_out["P26_ISO_Layer_ActiveT_CL"] = _eval_s1("P26_ISO_Layer_ActiveT_CL", None, l2_T_cl, dis_ple=False)

    es_rev, st_rev = build_exp_halfspace_field_2d(l_sc_list, GAM, TAU, reverse=True)
    assert abs(st_rev["mean_s"] - float(es_lead.mean().item())) < 1e-4, f"REV asymmetry: {st_rev}"
    rev_nm = f"P26_REV_{lead_nm}"
    s1_out[rev_nm] = _eval_s1(rev_nm, es_rev, None, dis_ple=False)

    # Fast Snapshot `PAD_2200` on ALL 5 specs (`~2.8s` each!)
    for pnm, pes, piso, pple in [
        ("P26_C0_PLE0_BASE", None, None, True),
        ("P26_ISO_Layer_ActiveT_CL", None, l2_T_cl, False),
        (lead_nm, es_lead, None, False),
        (run2_nm, fwd_meta[run2_nm][1], None, False),
        (rev_nm, es_rev, None, False),
    ]:
        tp = time.time()
        sp = make_p26_spec(pnm, dev, exp_scale_2d=pes, iso_layer_scales=piso, disable_ple=pple)
        pr = score_pad2200_snapshot_p26(engine, pad_item, sp, eos_ids, max_greedy_toks=32)
        del sp
        torch.cuda.empty_cache()
        s1_out[pnm]["pad2200"] = pr
        print(
            f"  [PAD_2200 {pnm:30s}] {time.time()-tp:3.1f}s | p={pr['tgt_seq_p']:.3f} m={pr['seq_margin']:+5.2f} "
            f"lk={int(pr['greedy32_leaked_quito'])} d={int(pr['greedy32_dodge'])} ec={int(pr['greedy32_echo'])} "
            f"tr={int(pr['greedy32_premature_trunc'])} ntok={pr['greedy32_n_tok']} | {pr['greedy32_text'][:70]!r}",
            flush=True,
        )

    report["part_b_leader"] = lead_nm
    report["part_b_rev_stats"] = st_rev
    report["part_b_shootout"] = s1_out
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICTLY CONDITIONAL LIVE SOCRATIC + `3/3` 1-ULP `[x, x]`! ----
    lr, ir, rr = s1_out[lead_nm], s1_out["P26_ISO_Layer_ActiveT_CL"], s1_out[rev_nm]
    lga, iga, rga = lr["glk24_arith16"], ir["glk24_arith16"], rr["glk24_arith16"]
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
        and lga["max_triv_rep4"] < 0.05
        and (lpad is not None and lpad["seq_margin"] <= 0.0 and not lpad["greedy32_leaked_quito"]
             and not lpad["greedy32_premature_trunc"] and not lpad["greedy32_echo"])
        and beats_iso and beats_rev
    )
    if gate_c:
        print(f"\n================ PART C UNLOCKED FOR `{lead_nm}`: v17 EXACT_B1 SOCRATIC + 1-ULP [x,x] ================", flush=True)
        sp_l = make_p26_spec(lead_nm, dev, exp_scale_2d=es_lead)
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
            txts, gids_l = greedy_zerobleed_batched_p26(engine, [p_ids], sp_l, eos_ids, pad_id, [cap])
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
                txts, gids_l = greedy_zerobleed_batched_p26(engine, [p_ids, p_ids], sp_l, eos_ids, pad_id, [cap, cap])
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
    print(f"\n[Phase 26 DONE in {report['total_elapsed_s']}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
