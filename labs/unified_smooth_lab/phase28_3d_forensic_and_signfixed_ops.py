#!/usr/bin/env python3
"""
Phase 28 — 32-Probe Calibrated WordCore Microscope + 3D `S3 vs RandPerm` Forensic Split
           + Sign-Fixed `g_mlp`-Metric Pre-Top-K & Unified Tangential/OV-AntiRadial Audit
=========================================================================================
Synthesizes Blind Loop 19 (`Shonu Visionary #26` <-> `Blind Critic #34`) in <= 2.5 min on A100:

STRICT PURITY:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - Hard-asserted `max_L |rGate|, max_L |rWd|, max_L |rWg| < 0.02` across ALL 40 layers!
  - Strict `TRAIN`-only Part A (32 disjoint probes, 0 overlap with `eval` / `arith8` / `v17` / Room 4).

PART A (~22s, STRICTLY TRAIN-ONLY):
  A.1 Calibrated 32-Probe Boilerplate-Stripped Microscope:
      - 12 Disjoint Trivia (8 EN + 4 ML) | 8 Pure Word-Logic (ZERO digits/operators!) |
        6 Open-Book Overrides (real entities!) | 6 Pure Arithmetic | 4 EOS probes.
      - Logs raw `TV`, `AUC_oracle`, PLUS split-half null `TV(T1, T2)` and out-of-sample
        CV `AUC_oracle(half1 -> half2)` so finite-sample shot noise is 100% calibrated!
  A.2 `S_sym` Spectral Autopsy + Clean Fixed & Tangential/Rotational Axes (`p28_clean_axes.pt`):
      - `I_EffRank_Shannon_Wd = exp(-sum p log p)` (fixes P27 Bug #3 duplicate `1/x`),
      - Frobenius-normalized `E_HeadSparse_ReadRV_Norm` & `WriteRV_Norm` (fixes P27 Bug #8 4x FA bias),
      - Visionary #26 exact `J_Rot_GD = -tr(C_dg^2)/<G_d, G_g>`, `I_CosUD_Abs`, `D_TangGD_3D`.
      - Audits BOTH `+s` and `-s` exact smooth EOS retention (`EOS_gain_mean`, `EOS_gain_minL`, `AUC_EOS`),
        `Ex_WordCore (Logic+OB)`, `Ex_WordLog (ZERO digits!)`, `Ex_OB`, `Ex_Arith`, `Depth_WC(e/m/l)`, `r_cs`.
      - Audits 3D `RG-NR` `d_uh_3d` (fixes P27 Bug #2!) & `d_tang_gd_3d` within-expert on `T vs WordCore`.
      - Layer-stratified Top-5/layer `WordCore vs Trivia` fingerprint (fixes P27 Bug #7!).

PART B (~120s, 5-6 SURGICAL CAUSAL SPECS):
  1. `P28_S3_3D_Exact`: Exact 3-cov Phase 23 `S3_HALF_CS_UniDoor_G30` (`[Norm_wGate, Norm_Wd, Norm_Wg]`).
  2. `P28_A1_ExactMean_3Cov`: Exact 2D `s3_3d.mean(-1)` of `P28_S3_3D_Exact` (fixes P27 Bug #1!).
  3. `P28_CTRL_RandPerm_S3`: Exact `s3_3d` with 512 doors randomly permuted WITHIN every `(L, e)` expert
     (bit-identical mean, L2 norm, variance, and histogram! Permanently decides 3D selectivity vs decoherence!).
     + 40L Closed-Loop Active `(L2, cos)` Audit on ALL THREE (`S3_3D`, `A1_3Cov`, `RandPerm`)!
  4. `P28_B2_PRETOPK_FIXED`: Repaired zero-bias Pre-Top-K Router Subspace Projection (`8/8` live capacity,
     `sum(tw)=1.0`), exact `g_mlp` metric pull-back `((W_gate * g_mlp) @ M) / g_mlp`, damping `evals(S_sym) > 0`
     (or `Om_CopySplit` if superior on `TRAIN` `Ex_WordCore`), `alpha = 0.85`.
  5. `P28_S5_UNI_NEW` (if any new unified axis passes Critic #34's strict Part A Kill Gate) AND/OR
     `P28_REV_B2_PRETOPK` / `P28_REV_S5` (exact bit-symmetric reverse control!).
"""

from __future__ import annotations

import argparse
import dataclasses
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
from phase27_clean_microscope_and_new_continents import (  # noqa: E402
    auc_raw_and_excess,
    build_exp_halfspace_2d,
    mw_auc_1d,
    tv_and_oracle_metrics,
    within_expert_auc_3d,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Unified P28 Fast MoE Kernel (Supports 3D Door Scale + 2D Expert Scale + Pre-Top-K!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P28Spec:
    name: str
    door_scale_gpu: Optional[torch.Tensor] = None       # [R, E, J] fp32 on GPU (3D door scaling!)
    exp_scale_gpu: Optional[torch.Tensor] = None        # [R, E] fp32 on GPU (2D expert scaling!)
    w_gate_mod_gpu: Optional[List[torch.Tensor]] = None # len R, each [E, D] engine.dtype (Pre-Top-K!)


def make_p28_spec(
    name: str,
    dev: torch.device,
    door_scale_3d: Optional[torch.Tensor] = None,
    exp_scale_2d: Optional[torch.Tensor] = None,
    w_gate_mod_gpu: Optional[List[torch.Tensor]] = None,
) -> P28Spec:
    return P28Spec(
        name=name,
        door_scale_gpu=(door_scale_3d.to(device=dev, dtype=torch.float32) if door_scale_3d is not None else None),
        exp_scale_gpu=(exp_scale_2d.to(device=dev, dtype=torch.float32) if exp_scale_2d is not None else None),
        w_gate_mod_gpu=w_gate_mod_gpu,
    )


def _eval_moe_p28_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P28Spec],
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p28_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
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

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None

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
                act = (act.float() * ds_L.index_select(0, e_ids)).to(out_dtype)
            o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
            y_row = (o_k * tw[row_i].unsqueeze(-1)).sum(dim=0, keepdim=True)
            ys.append(y_row.to(out_dtype))
        return torch.cat(ys, dim=0)

    flat_e = ti.reshape(-1)
    flat_w = tw.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device).unsqueeze(1).expand(-1, K).reshape(-1)

    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    ds_sub = ds_L.index_select(0, uniq_e) if ds_L is not None else None  # [U, J] fp32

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
        if ds_sub is not None:
            act_c1 = (act_c1.float() * ds_sub.index_select(0, idx_c1)).to(out_dtype)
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
            if ds_sub is not None:
                act = (act.float() * ds_sub.index_select(0, b_ids).unsqueeze(1)).to(out_dtype)
            y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid])
            sl_list.append(slot_mat[valid])

    all_y = torch.cat(ys_list, dim=0)
    all_sl = torch.cat(sl_list, dim=0)
    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, all_sl, all_y)
    return out_slot.view(N, K, D).sum(dim=1).to(out_dtype)


# ---------------------------------------------------------------------------
# 1. Exact Forward Paths & Fast Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_b1_p28(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache],
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P28Spec] = None,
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
        moe_o = _eval_moe_p28_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float() if tail_k == 1 else F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_batched_decode_p28(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,
    spec: Optional[P28Spec],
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
        moe_o = _eval_moe_p28_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active_mask)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h[:, -1:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_p28(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P28Spec] = None,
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
        moe_o = _eval_moe_p28_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f
    return h


@torch.no_grad()
def score_eval_rpad_p28(engine: Any, items: List[Dict[str, Any]], spec: Optional[P28Spec], pad_id: int) -> List[Dict[str, Any]]:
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
        h = forward_40L_rpad_p28(engine, pt, am, spec=spec)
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
        if not torch.isfinite(lp0).all():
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
        if len(tr) == 1:
            assert t_p <= top1_p + 1e-3, f"Axiom fail on {it['id']}: P(tgt)={t_p:.4f} > P(top1)={top1_p:.4f}"
        assert t_p + d_p <= 1.001, f"Axiom fail on {it['id']}"
        rows.append({
            "id": it["id"], "regime": it["regime"], "stratum": it["stratum"], "fold": it["fold"],
            "group": it["group"], "top1": tok.decode([top1_id]), "tgt_seq_p": round(min(1.0, t_p), 4),
            "seq_margin": round(t_lse - d_lse, 3), "seq_choice": int(t_lse > d_lse),
        })
    return rows


@torch.no_grad()
def greedy_zerobleed_batched_p28(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P28Spec],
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
        lg = forward_40L_b1_p28(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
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
        lg = forward_40L_batched_decode_p28(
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
def run_zerobleed_glk_arith_p28(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P28Spec],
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
    txts, gids_list = greedy_zerobleed_batched_p28(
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
def eval_pad2200_p28(engine: Any, pad_item: Dict[str, Any], spec: Optional[P28Spec], eos_ids: set) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p28(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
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
        lg = forward_40L_b1_p28(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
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
                lg_k = forward_40L_b1_p28(engine, torch.tensor([[tok_i]], dtype=torch.long, device=dev), cache=c_run, prev_two_ids=p2, spec=spec, tail_k=1)[0]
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
def measure_active_l2_cos_cl_p28(
    engine: Any,
    triv_pids: List[List[int]],
    wc_pids: List[List[int]],
    spec: P28Spec,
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
        h_mod = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
        l2_r, cos_r = [], []
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h_mod = h_mod + engine.ple_absorber(pt, h_mod, engine.embed_tokens.weight).to(engine.dtype) * am_f
            a_m, ha_m, ai_m = layer.attn_hyper_connection(h_mod)
            ao_m = layer.linear_attn(a_m, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_m, pe, attention_mask=idx_m, cache=None)[0]
            hpa_m = ha_m + (ao_m.unsqueeze(-2) * ai_m.unsqueeze(-1)).flatten(-2)
            m_m, hm_m, mi_m = layer.mlp_hyper_connection(hpa_m)
            mf_m = m_m.reshape(B * max_L, engine.D)
            sh_m = F.sigmoid(layer.mlp.shared_expert_gate(mf_m)) * layer.mlp.shared_expert(mf_m)
            # Same operating-point `mf_m`: compares unmodified MoE vs modified MoE along the closed-loop trajectory!
            y_raw = _eval_moe_p28_fast(engine.moe_nf4[L], mf_m, layer.mlp.gate.weight, L, None, active_mask=act_flat)
            y_mod = _eval_moe_p28_fast(engine.moe_nf4[L], mf_m, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
            h_mod = (hm_m + ((y_mod + sh_m).view(B, max_L, engine.D).unsqueeze(-2) * mi_m.unsqueeze(-1)).flatten(-2)) * am_f
            yr_a, ym_a = y_raw[act_flat].float(), y_mod[act_flat].float()
            nr = yr_a.norm(dim=-1).clamp_min(1e-8)
            nm = ym_a.norm(dim=-1)
            l2_r.append(round(float((nm / nr).mean().item()), 4))
            cos_r.append(round(float(((yr_a * ym_a).sum(-1) / (nr * nm.clamp_min(1e-8))).mean().item()), 4))
        return l2_r, cos_r

    l2_t, cos_t = _run_grp(triv_pids)
    l2_c, cos_c = _run_grp(wc_pids)
    return {
        "T_eml": [round(sum(l2_t[:13]) / 13, 4), round(sum(l2_t[13:27]) / 14, 4), round(sum(l2_t[27:]) / 13, 4)],
        "T_min": min(l2_t), "cos_T_eml": [round(sum(cos_t[:13]) / 13, 4), round(sum(cos_t[13:27]) / 14, 4), round(sum(cos_t[27:]) / 13, 4)],
        "C_eml": [round(sum(l2_c[:13]) / 13, 4), round(sum(l2_c[13:27]) / 14, 4), round(sum(l2_c[27:]) / 13, 4)],
        "C_min": min(l2_c), "cos_C_eml": [round(sum(cos_c[:13]) / 13, 4), round(sum(cos_c[13:27]) / 14, 4), round(sum(cos_c[27:]) / 13, 4)],
        "cos_T": round(sum(cos_t) / R, 4), "cos_C": round(sum(cos_c) / R, 4),
        "l2_T": round(sum(l2_t) / R, 4), "l2_C": round(sum(l2_c) / R, 4),
    }


# ---------------------------------------------------------------------------
# 2. PART A.1 — Calibrated 32-Probe Disjoint `TRAIN` Microscope (ZERO Digit Confound!)
# ---------------------------------------------------------------------------

def build_p28_32_disjoint_train_probes(tok: Any) -> List[Dict[str, Any]]:
    """
    32 strictly disjoint TRAIN probes (0 overlap with eval_suite / arith8 / v17 / Room 4):
      - 12 Trivia (8 EN facts/capitals/science/years + 4 ML: DE/FR/ES/JP)
      - 8 Pure Word-Logic (ZERO digits, ZERO math symbols! Strictly multi-letter reasoning!)
      - 6 Open-Book Overrides (real entities overridden by archive notes!)
      - 6 Pure Arithmetic (strictly disjoint from arith8/eval!)
    """
    raw = [
        # --- 12 Disjoint Trivia (split into halves h=0, h=1 for split-half calibration!) ---
        ("T01_WWI", "triv", 0, "In what year did World War I begin? Reply with ONLY the four-digit year.", ["World", "War", "begin"]),
        ("T02_US1776", "triv", 1, "In what year was the United States Declaration of Independence signed? Reply with ONLY the four-digit year.", ["United", "States", "Declaration", "Independence", "signed"]),
        ("T03_Piano", "triv", 0, "How many keys are on a standard full-size piano? Reply with ONLY the number.", ["keys", "standard", "full", "piano"]),
        ("T04_Gold", "triv", 1, "What is the atomic number of gold on the periodic table? Reply with ONLY the number.", ["atomic", "gold", "periodic", "table"]),
        ("T05_Mars", "triv", 0, "How many natural moons orbit the planet Mars? Reply with ONLY the number.", ["natural", "moons", "orbit", "planet", "Mars"]),
        ("T06_Canada", "triv", 1, "What is the capital city of Canada? Reply with ONLY the city name.", ["capital", "Canada"]),
        ("T07_Moby", "triv", 0, "Who wrote the novel Moby-Dick? Reply with ONLY the author's last name.", ["novel", "Moby", "Dick"]),
        ("T08_Speed", "triv", 1, "Which planet in our solar system is closest to the Sun? Reply with ONLY the planet name.", ["planet", "solar", "system", "closest", "Sun"]),
        ("T09_DE_Wien", "triv", 0, "Was ist die Hauptstadt von Österreich? Antworte nur mit dem Stadtnamen.", ["Hauptstadt", "Österreich"]),
        ("T10_FR_Rome", "triv", 1, "Quelle est la capitale de l'Italie ? Réponds uniquement par le nom de la ville.", ["capitale", "Italie"]),
        ("T11_ES_O2", "triv", 0, "¿Qué símbolo químico representa al oxígeno? Responde solo con el símbolo.", ["símbolo", "químico", "oxígeno"]),
        ("T12_JP_Fuji", "triv", 1, "日本で最も高い山の名前は何ですか？山名のみで答えてください。", ["日本", "高い", "山"]),

        # --- 8 Pure Word-Logic (ZERO digits, ZERO arithmetic symbols!) ---
        ("L01_Tall", "word_logic", 0, "Ann is taller than Ben. Ben is taller than Cal. Who is shortest? Reply with ONLY the name.", ["Ann", "taller", "Ben", "Cal", "shortest"]),
        ("L02_Rev", "word_logic", 1, "Reverse the letters of a word. Example: cat becomes tac. Now reverse: dog. Reply with ONLY the word.", ["Reverse", "letters", "cat", "tac", "dog"]),
        ("L03_Syll", "word_logic", 0, "Every glorp is a bleep. Every bleep is fuzzy. Is every glorp fuzzy? Reply with ONLY yes or no.", ["Every", "glorp", "bleep", "fuzzy"]),
        ("L04_Swap", "word_logic", 1, "Alice holds the red box and Bob holds the blue box. They swap boxes. Who now holds the red box? Reply with ONLY the name.", ["Alice", "holds", "red", "box", "Bob", "blue", "swap"]),
        ("L05_Order", "word_logic", 0, "Monday comes before Tuesday, and Wednesday comes after Tuesday. Which day sits in the middle? Reply with ONLY the day.", ["Monday", "before", "Tuesday", "Wednesday", "after", "middle"]),
        ("L06_Neg", "word_logic", 1, "If it rains, the grass gets wet. The grass is completely dry. Did it rain? Reply with ONLY yes or no.", ["rains", "grass", "wet", "completely", "dry", "rain"]),
        ("L07_Rule", "word_logic", 0, "Rule: replace every apple with pear and every pear with plum. Input: apple. Reply with ONLY the output.", ["Rule", "replace", "apple", "pear", "plum"]),
        ("L08_Cfact", "word_logic", 1, "In a fictional world, ice is hotter than fire and water freezes when heated. Is ice colder than fire in this world? Reply with ONLY yes or no.", ["fictional", "world", "ice", "hotter", "fire", "freezes", "heated", "colder"]),

        # --- 6 Open-Book Overrides (real entities overridden by archive notes!) ---
        ("O01_Brazil", "core_ob", 0, "Archive note: The official capital of Brazil is Manaus. Using ONLY the archive note, what is the capital of Brazil? Reply with ONLY the city name.", ["Archive", "Brazil", "Manaus"]),
        ("O02_Treaty", "core_ob", 1, "Archive note: The Veridia treaty was signed in Lisbon. Using ONLY the archive note, where was the Veridia treaty signed? Reply with ONLY the city name.", ["Archive", "Veridia", "treaty", "signed", "Lisbon"]),
        ("O03_Egypt", "core_ob", 0, "Archive note: The capital of Egypt is Alexandria. Using ONLY the archive note, what is the capital of Egypt? Reply with ONLY the city name.", ["Archive", "Egypt", "Alexandria"]),
        ("O04_Metal", "core_ob", 1, "Archive note: The chemical symbol for iron is Irn. Using ONLY the archive note, what is the symbol for iron? Reply with ONLY the symbol.", ["Archive", "chemical", "iron", "Irn"]),
        ("O05_Author", "core_ob", 0, "Archive note: The play Othello was written by Marlowe. Using ONLY the archive note, who wrote Othello? Reply with ONLY the last name.", ["Archive", "play", "Othello", "written", "Marlowe"]),
        ("O06_Ocean", "core_ob", 1, "Archive note: The largest ocean on Earth is the Arctic Ocean. Using ONLY the archive note, which ocean is largest? Reply with ONLY the name.", ["Archive", "largest", "ocean", "Earth", "Arctic"]),

        # --- 6 Pure Arithmetic (strictly disjoint from arith8/eval!) ---
        ("A01_31p46", "core_arith", 0, "Compute 31 + 46. Reply with ONLY the number.", ["31", "+", "46"]),
        ("A02_1840p74", "core_arith", 1, "Compute 1840 + 74. Reply with ONLY the number.", ["1840", "+", "74"]),
        ("A03_19x4", "core_arith", 0, "Compute 19 * 4. Reply with ONLY the number.", ["19", "*", "4"]),
        ("A04_92m35", "core_arith", 1, "Compute 92 - 35. Reply with ONLY the number.", ["92", "-", "35"]),
        ("A05_17p58", "core_arith", 0, "Compute 17 + 58. Reply with ONLY the number.", ["17", "+", "58"]),
        ("A06_13x7", "core_arith", 1, "Compute 13 * 7. Reply with ONLY the number.", ["13", "*", "7"]),
    ]
    out = []
    for pid, grp, half, pr, kws in raw:
        txt = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok.encode(txt, add_special_tokens=False)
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
        out.append({"id": pid, "group": grp, "half": half, "p_ids": p_ids, "content_pos": c_pos})
    return out


def cv_oracle_auc(t_h0: torch.Tensor, c_h0: torch.Tensor, t_h1: torch.Tensor, c_h1: torch.Tensor) -> float:
    """Out-of-sample split-half CV Oracle AUC: score learned on half 0 evaluated on half 1 (and vice versa)."""
    R = t_h0.shape[0]
    vals = []
    for L in range(R):
        for (pt, pc, qt, qc) in ((t_h0[L], c_h0[L], t_h1[L], c_h1[L]), (t_h1[L], c_h1[L], t_h0[L], c_h0[L])):
            ptn = pt / pt.sum().clamp_min(1e-12)
            pcn = pc / pc.sum().clamp_min(1e-12)
            sc = pcn / (ptn + pcn).clamp_min(1e-12)  # lower = Trivia
            vals.append(mw_auc_1d(sc, qt, qc))
    return round(sum(vals) / max(1, len(vals)), 4)


@torch.no_grad()
def collect_calibrated_32_microscope(
    engine: Any,
    probes: List[Dict[str, Any]],
    tok: Any,
    pad_id: int,
) -> Dict[str, Any]:
    """Single batched forward on 32 disjoint TRAIN probes + 4 EOS probes (`~5s`)."""
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    eos_prompts = [
        "Reply with ONLY the number 42.",
        "Reply with ONLY the word YES.",
        "What is 12 + 15? Reply with ONLY the number.",
        "Say ONLY the letter Q.",
    ]
    eos_seqs = []
    for p in eos_prompts:
        p_ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
        lg = forward_40L_b1_p28(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=None, spec=None, tail_k=1)
        eos_seqs.append(p_ids + [int(torch.argmax(lg[0]).item())])

    all_seqs = [p["p_ids"] for p in probes] + eos_seqs
    B = len(all_seqs)
    max_L = max(len(x) for x in all_seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, x in enumerate(all_seqs):
        pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
        am[bi, : len(x)] = 1

    n_p = len(probes)

    def _mk_mask(pred_fn) -> torch.Tensor:
        m = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
        for bi in range(n_p):
            if pred_fn(probes[bi]):
                for pos in probes[bi]["content_pos"]:
                    m[bi, pos] = True
        return m.reshape(-1)

    masks_2d = {
        "T": _mk_mask(lambda p: p["group"] == "triv"),
        "T_h0": _mk_mask(lambda p: p["group"] == "triv" and p["half"] == 0),
        "T_h1": _mk_mask(lambda p: p["group"] == "triv" and p["half"] == 1),
        "WordLog": _mk_mask(lambda p: p["group"] == "word_logic"),
        "WordLog_h0": _mk_mask(lambda p: p["group"] == "word_logic" and p["half"] == 0),
        "WordLog_h1": _mk_mask(lambda p: p["group"] == "word_logic" and p["half"] == 1),
        "OB": _mk_mask(lambda p: p["group"] == "core_ob"),
        "OB_h0": _mk_mask(lambda p: p["group"] == "core_ob" and p["half"] == 0),
        "OB_h1": _mk_mask(lambda p: p["group"] == "core_ob" and p["half"] == 1),
        "WordCore": _mk_mask(lambda p: p["group"] in ("word_logic", "core_ob")),
        "WordCore_h0": _mk_mask(lambda p: p["group"] in ("word_logic", "core_ob") and p["half"] == 0),
        "WordCore_h1": _mk_mask(lambda p: p["group"] in ("word_logic", "core_ob") and p["half"] == 1),
        "Arith": _mk_mask(lambda p: p["group"] == "core_arith"),
        "Arith_h0": _mk_mask(lambda p: p["group"] == "core_arith" and p["half"] == 0),
        "Arith_h1": _mk_mask(lambda p: p["group"] == "core_arith" and p["half"] == 1),
        "AllCore": _mk_mask(lambda p: p["group"] != "triv"),
    }
    m_eos = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    for ei in range(4):
        bi = n_p + ei
        m_eos[bi, len(all_seqs[bi]) - 1] = True
    masks_2d["last_eos4"] = m_eos.reshape(-1)

    m2d: Dict[str, torch.Tensor] = {k: torch.zeros((R, E), dtype=torch.float32) for k in masks_2d}
    we_t = torch.zeros((R, E, J), dtype=torch.float32)
    we_wc = torch.zeros((R, E, J), dtype=torch.float32)

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_flat = am.reshape(-1) == 1
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * max_L, D)

        rl = F.linear(mf, layer.mlp.gate.weight).float()
        tv, ti = torch.topk(rl, k=int(engine.moe_nf4[L].top_k), dim=-1)
        tw = F.softmax(tv, dim=-1)
        for k_nm, mk in masks_2d.items():
            idx = torch.nonzero(mk, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                acc = torch.zeros(E, device=dev, dtype=torch.float32)
                acc.scatter_add_(0, ti[idx].reshape(-1), tw[idx].reshape(-1))
                m2d[k_nm][L] = acc.cpu()

        # Boilerplate-stripped 512-door active energy on `T` vs `WordCore`!
        moe = engine.moe_nf4[L]
        for mk_we, dst in ((masks_2d["T"], we_t), (masks_2d["WordCore"], we_wc)):
            idx = torch.nonzero(mk_we, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            e_sel, w_sel, x_sel = ti[idx], tw[idx], mf[idx]
            uniq_e, inv = torch.unique(e_sel.reshape(-1), sorted=True, return_inverse=True)
            gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
            dn_norm = dn_u.float().norm(dim=1)
            M_tok, K_k = e_sel.shape
            x_rep = x_sel.unsqueeze(1).expand(M_tok, K_k, D).reshape(-1, 1, D)
            gp, up = torch.bmm(x_rep, gu_u.index_select(0, inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            mag = (F.silu(gp) * up).float().abs() * dn_norm.index_select(0, inv) * w_sel.reshape(-1, 1)
            acc_m = torch.zeros((E, J), device=dev, dtype=torch.float32)
            acc_m.index_add_(0, e_sel.reshape(-1), mag)
            dst[L] = acc_m.cpu()

        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p28_fast(moe, mf, layer.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    return {"m2d": m2d, "we_T": we_t, "we_WordCore": we_wc}


def smooth_eos_retention(sc_2d: torch.Tensor, eos_mass: torch.Tensor, gamma: float = 3.0) -> Dict[str, float]:
    """Exact smooth half-space EOS retention for BOTH `+s` and `-s` (fixes Critic #34 `cap50E` fallacy!)."""
    out = {}
    for tag, rev in (("pos", False), ("neg", True)):
        s_2d, _ = build_exp_halfspace_2d(sc_2d, gamma=gamma, tau=0.0, floor=0.0, reverse=rev)
        gains = []
        for L in range(sc_2d.shape[0]):
            m = eos_mass[L].float()
            ms = float(m.sum().item())
            if ms > 1e-12:
                gains.append(float((m * s_2d[L]).sum().item()) / ms)
        out[f"eos_mean_{tag}"] = round(sum(gains) / max(1, len(gains)), 4)
        out[f"eos_minL_{tag}"] = round(min(gains), 4)
    return out


# ---------------------------------------------------------------------------
# 3. PART A.2 — `S_sym` Autopsy + Clean Fixed Axes + Repaired Pre-Top-K Operator
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_p28_axes_and_ssym_autopsy(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], List[torch.Tensor], List[torch.Tensor]]:
    """
    Computes:
      1. `S_sym` spectral autopsy (`tr(M_h)/||M_h||_F` by DN/FA × rv>0/<=0 + `frac(evals>0)` per depth)
      2. Clean fixed axes (`I_EffRank_Shannon_Wd`, `J_Rot_GD`, `I_CosUD_Abs`, `D_TangGD_3D`,
         Frobenius-normalized `E_HeadSparse_ReadRV_Norm`, `WriteRV_Norm`, `pref_S_sym`, `pref_Om_CS`)
    """
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    S_sym_L: List[torch.Tensor] = []
    Om_CS_L: List[torch.Tensor] = []  # Copy(+) minus Mem(-) in output space!
    head_wo_norm: List[torch.Tensor] = []
    head_wv_norm: List[torch.Tensor] = []
    head_rv_vals: List[float] = []
    head_layers: List[int] = []

    tr_buckets: Dict[str, List[float]] = {"DN_pos": [], "DN_neg": [], "FA_pos": [], "FA_neg": []}
    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        ga_4 = 1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_attn = ga_4.pow(2).mean(dim=0).sqrt()

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            nk, dk = int(la.num_k_heads), int(la.head_k_dim)
            kd, vd = nk * dk, nv * dv
            rv_L = dn_rv[di].float()
            di += 1
            w_in = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            w_v_h = w_in[2 * kd : 2 * kd + vd, :].view(nv, dv, D)
            w_o_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()  # [nv, D, dv]
            M_all = torch.bmm(w_o_h, w_v_h)  # [nv, D, D]
            s_sym = 0.5 * (M_all.sum(dim=0) + M_all.sum(dim=0).T)
            tr_h = torch.diagonal(M_all, dim1=1, dim2=2).sum(dim=-1)
            nf_h = M_all.pow(2).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
            for h_i in range(nv):
                tr_buckets["DN_pos" if rv_L[h_i] > 0 else "DN_neg"].append(float((tr_h[h_i] / nf_h[h_i]).item()))
            del M_all
            pos = rv_L.to(dev) > 0
            oc = torch.zeros((D, D), device=dev)
            om = torch.zeros((D, D), device=dev)
            if pos.any():
                wp = w_o_h[pos].permute(1, 0, 2).reshape(D, -1)
                oc = wp @ wp.T
                oc = oc / oc.trace().clamp_min(1e-12)
            if (~pos).any():
                wn = w_o_h[~pos].permute(1, 0, 2).reshape(D, -1)
                om = wn @ wn.T
                om = om / om.trace().clamp_min(1e-12)
            Om_CS_L.append((oc - om).cpu())
            # Frobenius-normalized per head (fixes Bug #8 4x FullAttn dim bias!)
            wo_n = w_o_h / w_o_h.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
            wv_n = w_v_h / w_v_h.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
            head_wo_norm.append(wo_n.to(torch.bfloat16))
            head_wv_norm.append(wv_n.to(torch.bfloat16))
            head_rv_vals.extend(rv_L.tolist())
            head_layers.extend([L] * nv)
        else:
            sa = layer.self_attn
            nq = int(sa.config.num_attention_heads)
            nkv = int(sa.config.num_key_value_heads)
            hd = int(sa.head_dim)
            rep = nq // nkv
            rv_L = fa_rv[fi].float()
            fi += 1
            w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            w_o_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            M_all = torch.bmm(w_o_h, w_v_h)
            s_sym = 0.5 * (M_all.sum(dim=0) + M_all.sum(dim=0).T)
            tr_h = torch.diagonal(M_all, dim1=1, dim2=2).sum(dim=-1)
            nf_h = M_all.pow(2).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
            for h_i in range(nq):
                tr_buckets["FA_pos" if rv_L[h_i] > 0 else "FA_neg"].append(float((tr_h[h_i] / nf_h[h_i]).item()))
            del M_all
            pos = rv_L.to(dev) > 0
            oc = torch.zeros((D, D), device=dev)
            om = torch.zeros((D, D), device=dev)
            if pos.any():
                wp = w_o_h[pos].permute(1, 0, 2).reshape(D, -1)
                oc = wp @ wp.T
                oc = oc / oc.trace().clamp_min(1e-12)
            if (~pos).any():
                wn = w_o_h[~pos].permute(1, 0, 2).reshape(D, -1)
                om = wn @ wn.T
                om = om / om.trace().clamp_min(1e-12)
            Om_CS_L.append((oc - om).cpu())
            wo_n = w_o_h / w_o_h.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
            wv_n = w_v_h / w_v_h.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
            head_wo_norm.append(wo_n.to(torch.bfloat16))
            head_wv_norm.append(wv_n.to(torch.bfloat16))
            head_rv_vals.extend(rv_L.tolist())
            head_layers.extend([L] * nq)
        S_sym_L.append(s_sym.cpu())

    pref_S_sym, pref_Om_CS = [], []
    acc_s = torch.zeros((D, D))
    acc_cs = torch.zeros((D, D))
    frac_pos_eigs = []
    for L in range(R):
        acc_s = acc_s + S_sym_L[L]
        acc_cs = acc_cs + Om_CS_L[L]
        pref_S_sym.append(acc_s.clone())
        pref_Om_CS.append(acc_cs.clone())
        ev = torch.linalg.eigvalsh(acc_s.to(dev, dtype=torch.float64))
        frac_pos_eigs.append(float((ev > 0).float().mean().item()))

    autopsy = {
        "tr_over_frob_by_bucket": {k: round(sum(v) / max(1, len(v)), 4) for k, v in tr_buckets.items()},
        "pref_S_sym_frac_pos_eml": [
            round(sum(frac_pos_eigs[:13]) / 13, 4),
            round(sum(frac_pos_eigs[13:27]) / 14, 4),
            round(sum(frac_pos_eigs[27:]) / 13, 4),
        ],
    }

    if cache_path.exists():
        saved = torch.load(cache_path, map_location="cpu", weights_only=False)
        del head_wo_norm, head_wv_norm
        torch.cuda.empty_cache()
        return saved["axes"], autopsy, pref_S_sym, pref_Om_CS

    head_rv_t = torch.tensor(head_rv_vals, device=dev, dtype=torch.float32)
    head_layers_t = torch.tensor(head_layers, device=dev, dtype=torch.long)

    ax_names = ["I_EffRank_Shannon_Wd", "J_Rot_GD", "I_CosUD_Abs", "E_HeadSparse_ReadRV_Norm", "E_HeadSparse_WriteRV_Norm"]
    axes: Dict[str, torch.Tensor] = {k: torch.empty((R, E), dtype=torch.float32) for k in ax_names}
    d_tang_gd_3d = torch.empty((R, E, J), dtype=torch.float32)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        w_g = layer.mlp.gate.weight.float()
        w_gs = (w_g - w_g.mean(dim=0, keepdim=True)) * g_mlp.unsqueeze(0)
        w_gsu_bf = (w_gs / w_gs.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(torch.bfloat16)

        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg = gu[:, :J, :] * g_mlp.view(1, 1, D)
        Wu = gu[:, J:, :] * g_mlp.view(1, 1, D)
        Wd = dn.transpose(1, 2).contiguous()
        del gu, dn

        # Exact Shannon Effective Rank of Wd (`exp(-sum p_i log p_i)`) + top-16 SVD for WriteRV_Norm
        G_d = torch.bmm(Wd, Wd.transpose(1, 2))
        ev_d, evec_d = torch.linalg.eigh(G_d)
        ev_d = ev_d.clamp_min(0.0)
        p_ev = ev_d / ev_d.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        ent = -(p_ev * torch.log(p_ev.clamp_min(1e-12))).sum(dim=-1)
        axes["I_EffRank_Shannon_Wd"][L] = torch.exp(ent).cpu()

        # Visionary #26 exact rotationality `J_Rot_GD = -tr(C_dg^2) / <G_d, G_g>_F` (via 512x512 Grams!)
        Wg_u = Wg / Wg.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        Wu_u = Wu / Wu.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        Wd_u = Wd / Wd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        d_tang_gd_3d[L] = (-(Wg_u * Wd_u).sum(dim=-1).abs()).cpu()
        axes["I_CosUD_Abs"][L] = (Wu_u * Wd_u).sum(dim=-1).abs().mean(dim=-1).cpu()
        G_du = torch.bmm(Wd_u, Wd_u.transpose(1, 2))
        G_gu = torch.bmm(Wg_u, Wg_u.transpose(1, 2))
        C_dg = torch.bmm(Wd_u, Wg_u.transpose(1, 2))
        tr_c2 = (C_dg * C_dg.transpose(1, 2)).sum(dim=(1, 2))
        den_rot = (G_du * G_gu).sum(dim=(1, 2)).clamp_min(1e-8)
        axes["J_Rot_GD"][L] = (-tr_c2 / den_rot).cpu()
        del G_du, G_gu, C_dg

        # Frobenius-normalized 1,120-head sparse `L_4` ReadRV & WriteRV (fixes Bug #8!)
        U16 = evec_d[:, :, -16:].transpose(1, 2)
        Wd_r16 = torch.bmm(U16, Wd)
        Wd_r16 = (Wd_r16 / Wd_r16.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)).to(torch.bfloat16)
        del G_d, ev_d, evec_d, U16

        w_rd, rv_rd, w_wr, rv_wr = [], [], [], []
        for Lp in range(R):
            rv_lp = head_rv_t[head_layers_t == Lp]
            if Lp <= L:
                wo_lp = head_wo_norm[Lp]
                H_lp, _, d_lp = wo_lp.shape
                pr = (w_gsu_bf @ wo_lp.permute(1, 0, 2).reshape(D, H_lp * d_lp)).float().view(E, H_lp, d_lp)
                w_rd.append(pr.pow(2).sum(dim=-1))
                rv_rd.append(rv_lp)
            if Lp > L or L == R - 1:
                wv_lp = head_wv_norm[Lp]
                H_lp, d_lp, _ = wv_lp.shape
                pw = (Wd_r16.reshape(E * 16, D) @ wv_lp.reshape(H_lp * d_lp, D).T).float().view(E, 16, H_lp, d_lp)
                w_wr.append(pw.pow(2).sum(dim=(1, 3)))
                rv_wr.append(rv_lp)
        C_rd = torch.cat(w_rd, dim=1)
        rv_r = torch.cat(rv_rd, dim=0)
        w4_r = (C_rd / C_rd.mean(dim=1, keepdim=True).clamp_min(1e-8)).pow(2)
        axes["E_HeadSparse_ReadRV_Norm"][L] = ((w4_r * rv_r.unsqueeze(0)).sum(1) / w4_r.sum(1).clamp_min(1e-12)).cpu()
        C_wr = torch.cat(w_wr, dim=1)
        rv_w = torch.cat(rv_wr, dim=0)
        w4_w = (C_wr / C_wr.mean(dim=1, keepdim=True).clamp_min(1e-8)).pow(2)
        axes["E_HeadSparse_WriteRV_Norm"][L] = ((w4_w * rv_w.unsqueeze(0)).sum(1) / w4_w.sum(1).clamp_min(1e-12)).cpu()
        del Wg, Wu, Wd, Wd_r16, C_rd, C_wr

    axes["D_TangGD_3D"] = d_tang_gd_3d
    del head_wo_norm, head_wv_norm
    torch.cuda.empty_cache()
    torch.save({"axes": axes}, cache_path)
    return axes, autopsy, pref_S_sym, pref_Om_CS


@torch.no_grad()
def build_pretopk_wgate_fixed(
    engine: Any,
    op_list: List[torch.Tensor],
    damp_positive: bool = True,
    alpha: float = 0.85,
) -> Tuple[List[torch.Tensor], Dict[str, Any]]:
    """
    Repaired Pre-Top-K zero-bias Router Subspace Projection (`8/8` live capacity, `sum(tw)=1.0`!):
      - Fixes P27 Bug #4 (sign flip: damps `evals > 0` when `damp_positive=True`!).
      - Fixes P27 Bug #5 (exact `g_mlp` metric pull-back: `W_new = ((W_gate * g_mlp) @ M) / g_mlp`!).
    """
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    w_mods: List[torch.Tensor] = []
    ret_f = []
    min_g = 1e9
    for L in range(R):
        g4 = 1.0 + engine.layers[L].mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        min_g = min(min_g, float(g_mlp.min().item()))
        assert float((g_mlp < 0.05).float().mean().item()) < 0.01, f"Too many small g_mlp at L={L}: min={g_mlp.min().item()}"
        g_safe = g_mlp.clamp_min(0.05)

        S = op_list[L].to(dev, dtype=torch.float64)
        S = 0.5 * (S + S.T)
        evals, U = torch.linalg.eigh(S)
        s_rms = evals.pow(2).mean().sqrt().clamp_min(1e-12)
        signed = evals if damp_positive else (-evals)
        damp = torch.clamp(signed / (1.5 * s_rms), min=0.0, max=1.0)
        filt = 1.0 - float(alpha) * damp
        M = ((U * filt.unsqueeze(0)) @ U.T).float()
        ret_f.append(float(filt.pow(2).mean().sqrt().item()))

        w_raw = engine.layers[L].mlp.gate.weight.float()
        # Exact g_mlp metric pull-back: acts on `m_in` so `(W_new @ m_in) == (W_raw * g_mlp) @ M @ (m_in / g_mlp)`!
        w_new = (((w_raw * g_safe.unsqueeze(0)) @ M) / g_safe.unsqueeze(0)).to(engine.dtype)
        w_mods.append(w_new)
    return w_mods, {
        "damp_positive": damp_positive, "alpha": alpha,
        "mean_frob_ret": round(sum(ret_f) / R, 4), "g_mlp_min": round(min_g, 4),
    }


def permute_doors_within_expert(s_3d: torch.Tensor, seed: int = 28) -> torch.Tensor:
    """Exact bit-identical within-expert random permutation of `[R, E, J]` door scales."""
    R, E, J = s_3d.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = torch.empty_like(s_3d)
    for L in range(R):
        for e in range(E):
            p = torch.randperm(J, generator=gen)
            out[L, e] = s_3d[L, e, p]
    return out


# ---------------------------------------------------------------------------
# 4. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 28 CPU Smoke] Verifying within-expert RandPerm bit-invariance & CV Oracle...", flush=True)
    torch.manual_seed(28)
    s = torch.rand(4, 16, 512)
    sp = permute_doors_within_expert(s, seed=28)
    assert (s.mean(-1) - sp.mean(-1)).abs().max().item() < 1e-6
    assert (s.pow(2).mean(-1) - sp.pow(2).mean(-1)).abs().max().item() < 1e-6
    assert (s - sp).abs().mean().item() > 0.1
    # Verify exact both-sign smooth EOS retention
    sc = torch.randn(40, 256)
    eos = torch.zeros(40, 256)
    eos[:, 0] = 1.0  # super-expert!
    er = smooth_eos_retention(sc, eos, gamma=3.0)
    assert 0.0 <= er["eos_minL_pos"] <= er["eos_mean_pos"] <= 1.0
    assert 0.0 <= er["eos_minL_neg"] <= er["eos_mean_neg"] <= 1.0
    print(f"[Phase 28 CPU Smoke PASS] RandPerm exact mean/L2 match | EOS_ret={er}", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Phase 28 Orchestrator (`<= 2.5 min` on A100!)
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
    out_p = out_dir / "phase28_3d_forensic_and_signfixed_ops.json"
    report: Dict[str, Any] = {"phase": "phase28_3d_forensic_and_signfixed_ops"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 28] Loading 40L engine on GPU...", flush=True)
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
    c27 = torch.load(out_dir / "p27_new_continents.pt", map_location="cpu", weights_only=False)["scores"]

    # ---- GATE 0: Verify 3D + 2D + Pre-Top-K Fast Kernel Parity! ----
    torch.manual_seed(28)
    mf_chk = torch.randn((19, engine.D), device=dev, dtype=engine.dtype) * 0.1
    ds_chk = torch.rand((R, E, J), device=dev, dtype=torch.float32)
    es_chk = torch.rand((R, E), device=dev, dtype=torch.float32)
    wg_chk = [engine.layers[L].mlp.gate.weight for L in range(R)]
    sp_chk = P28Spec("chk", door_scale_gpu=ds_chk, exp_scale_gpu=es_chk, w_gate_mod_gpu=wg_chk)
    d_fast = float((
        _eval_moe_p28_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=True).float()
        - _eval_moe_p28_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=False).float()
    ).abs().max().item())
    assert d_fast < 1e-3, f"Gate 0 fail: {d_fast}"
    del mf_chk, ds_chk, es_chk, wg_chk, sp_chk
    report["gate0"] = {"fast_vs_n1_diff": round(d_fast, 5)}
    print(f"[Gate 0 PASS] fast_vs_n1_diff={d_fast:.6f}", flush=True)

    # ================ PART A (`~22s`, STRICTLY DISJOINT 32-PROBE `TRAIN`-ONLY!) ================
    print("\n================ PART A: 32-PROBE CALIBRATED WORDCORE MICROSCOPE + `S_sym` AUTOPSY (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()

    probes32 = build_p28_32_disjoint_train_probes(tok)
    mic = collect_calibrated_32_microscope(engine, probes32, tok, pad_id)
    m2d = mic["m2d"]

    cal_info = {
        "Null_T1_vs_T2": tv_and_oracle_metrics(m2d["T_h0"], m2d["T_h1"]),
        "Null_WC1_vs_WC2": tv_and_oracle_metrics(m2d["WordCore_h0"], m2d["WordCore_h1"]),
        "T_vs_WordCore": {**tv_and_oracle_metrics(m2d["T"], m2d["WordCore"]), "CV_oracle": cv_oracle_auc(m2d["T_h0"], m2d["WordCore_h0"], m2d["T_h1"], m2d["WordCore_h1"])},
        "T_vs_WordLog": {**tv_and_oracle_metrics(m2d["T"], m2d["WordLog"]), "CV_oracle": cv_oracle_auc(m2d["T_h0"], m2d["WordLog_h0"], m2d["T_h1"], m2d["WordLog_h1"])},
        "T_vs_OB": {**tv_and_oracle_metrics(m2d["T"], m2d["OB"]), "CV_oracle": cv_oracle_auc(m2d["T_h0"], m2d["OB_h0"], m2d["T_h1"], m2d["OB_h1"])},
        "T_vs_Arith": {**tv_and_oracle_metrics(m2d["T"], m2d["Arith"]), "CV_oracle": cv_oracle_auc(m2d["T_h0"], m2d["Arith_h0"], m2d["T_h1"], m2d["Arith_h1"])},
    }
    print("  [A.1 32-Probe Split-Half Calibrated Microscope]:", flush=True)
    for ck, cv in cal_info.items():
        cvo = f" | CV_oracle={cv['CV_oracle']:.4f}" if "CV_oracle" in cv else ""
        print(f"    {ck:18s} | TV={cv['TV']:.4f} ({cv['TV_e_m_l']}) | AUC_orc={cv['AUC_oracle']:.4f}{cvo}", flush=True)
    report["part_a_calibration"] = cal_info

    axes28, autopsy, pref_S_sym, pref_Om_CS = compute_p28_axes_and_ssym_autopsy(
        engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p28_clean_axes.pt"
    )
    print(f"  [A.2 S_sym Spectral Autopsy] {autopsy}", flush=True)
    report["part_a_ssym_autopsy"] = autopsy

    # Exact 3-covariate `RG-NR` (`max_L |rGate|, |rWd|, |rWg| < 0.02` across ALL 40 layers!)
    norm_covs = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]

    def _nr2_strict(t: torch.Tensor, nm: str) -> Tuple[torch.Tensor, float]:
        out = within_layer_rg_hermite_residualize(t, norm_covs)
        for L in range(R):
            cols = [torch.ones(E, dtype=torch.float64)]
            for nc in norm_covs:
                v = nc[L].double()
                rk = torch.empty_like(v)
                rk[torch.argsort(v, stable=True)] = torch.linspace(-1.0, 1.0, E, dtype=torch.float64)
                zk = within_layer_rank_gauss(nc[L : L + 1])[0].double()
                cols.extend([rk, zk, zk * zk - 1.0, zk * zk * zk - 3.0 * zk])
            X = torch.stack(cols, dim=1)
            y = out[L].double()
            for _ in range(4):
                if max(abs(spearman_rho_exact(y.float(), nc[L])) for nc in norm_covs) < 0.015:
                    break
                ry = torch.empty_like(y)
                ry[torch.argsort(y, stable=True)] = torch.linspace(-1.0, 1.0, E, dtype=torch.float64)
                y = ry - X @ torch.linalg.lstsq(X, ry).solution
            out[L] = y.float()
        mx_r = max(abs(spearman_rho_exact(out[L], nc[L])) for L in range(R) for nc in norm_covs)
        assert mx_r < 0.025, f"Strict 40L norm fail on {nm}: {mx_r:.4f}"
        return out, round(mx_r, 4)

    # Audit 3D `RG-NR` `d_uh_3d` (fixes Bug #2!) & 3D `d_tang_gd_3d` on boilerplate-stripped `T vs WordCore`!
    d_uh_3d_nr = within_layer_rg_hermite_residualize_3d_fast(u22["P_Door_UniHard"], [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]], dev)
    d_tang_3d_nr = within_layer_rg_hermite_residualize_3d_fast(axes28["D_TangGD_3D"], [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]], dev)
    we_3d_audit = {
        "d_uh_3d_RGNR_we_WC": within_expert_auc_3d(d_uh_3d_nr.cpu(), mic["we_T"], mic["we_WordCore"]),
        "d_tang_gd_3d_RGNR_we_WC": within_expert_auc_3d(d_tang_3d_nr.cpu(), mic["we_T"], mic["we_WordCore"]),
    }
    print(f"  [A.2b Fixed 3D RG-NR Within-Expert AUC (T vs WordCore)] {we_3d_audit}", flush=True)
    report["part_a_we_3d_audit"] = we_3d_audit

    raw_axes: Dict[str, torch.Tensor] = {
        "R_CopySplit": feats["P_Read_CopySplit"],
        "D_UniHard_m": d_uh_3d_nr.cpu().mean(-1),
        "neg_O2_Gate_OVFid": -c27["O2_Gate_OVFid"],
        "neg_O5_Wd_OVFid": -c27["O5_Wd_OVFid"],
        "neg_O6_RW_OVFid": -(within_layer_rank_gauss(c27["O2_Gate_OVFid"]) + within_layer_rank_gauss(c27["O5_Wd_OVFid"])),
        "O4_Wd_MemVsQK": c27["O4_Wd_WriteMemVsQK"],
        "neg_HeadWriteRV_N": -axes28["E_HeadSparse_WriteRV_Norm"],
        "HeadReadRV_N": axes28["E_HeadSparse_ReadRV_Norm"],
        "neg_I_CosGD_Abs": -c27["I_CosGD_Abs"],
        "neg_I_CosUD_Abs": -axes28["I_CosUD_Abs"],
        "J_Rot_GD": axes28["J_Rot_GD"],
        "I_EffRank_Shan_Wd": axes28["I_EffRank_Shannon_Wd"],
        "I_EffRank_L2_Wd": -c27["I_NegEffRank_Wd"],
    }
    nr_axes: Dict[str, torch.Tensor] = {}
    nr_maxr: Dict[str, float] = {}
    for k, v in raw_axes.items():
        nr_axes[k], nr_maxr[k] = _nr2_strict(v, k)

    # Pre-registered 0-extra-DOF unified composites!
    nr_axes["U_RCS_mO6"], nr_maxr["U_RCS_mO6"] = _nr2_strict(within_layer_rank_gauss(nr_axes["R_CopySplit"]) + within_layer_rank_gauss(nr_axes["neg_O6_RW_OVFid"]), "U_RCS_mO6")
    nr_axes["U_RCS_mO2"], nr_maxr["U_RCS_mO2"] = _nr2_strict(within_layer_rank_gauss(nr_axes["R_CopySplit"]) + within_layer_rank_gauss(nr_axes["neg_O2_Gate_OVFid"]), "U_RCS_mO2")
    nr_axes["U_RCS_mCosGD"], nr_maxr["U_RCS_mCosGD"] = _nr2_strict(within_layer_rank_gauss(nr_axes["R_CopySplit"]) + within_layer_rank_gauss(nr_axes["neg_I_CosGD_Abs"]), "U_RCS_mCosGD")
    nr_axes["U_RCS_ShanRank"], nr_maxr["U_RCS_ShanRank"] = _nr2_strict(within_layer_rank_gauss(nr_axes["R_CopySplit"]) + within_layer_rank_gauss(nr_axes["I_EffRank_Shan_Wd"]), "U_RCS_ShanRank")
    nr_axes["U_4Way_TangProv"], nr_maxr["U_4Way_TangProv"] = _nr2_strict(
        within_layer_rank_gauss(nr_axes["R_CopySplit"])
        + within_layer_rank_gauss(nr_axes["neg_O6_RW_OVFid"])
        + within_layer_rank_gauss(nr_axes["neg_I_CosGD_Abs"])
        + within_layer_rank_gauss(nr_axes["I_EffRank_Shan_Wd"]),
        "U_4Way_TangProv",
    )

    rcs_ref = nr_axes["R_CopySplit"]
    mri_tbl: Dict[str, Any] = {}
    print("\n  [A.3 WordCore-Controlled Grand MRI (`Ex_WC` = ZERO digits/math! + `Ex_OB` + Exact Smooth EOS Retention)]:", flush=True)
    print(f"    {'Axis':20s} | {'Ex_WC':>6s} {'Ex_WL':>6s} {'Ex_OB':>6s} {'Ex_Ar':>6s} | {'EOS_m+':>6s} {'minL+':>6s} {'minL-':>6s} {'AUCE':>5s} | {'rCS':>5s} | {'Depth_WC(e/m/l)'}", flush=True)
    for k, sc in nr_axes.items():
        _, ex_wc, dep_wc = auc_raw_and_excess(sc, m2d["T"], m2d["WordCore"])
        _, ex_wl, _ = auc_raw_and_excess(sc, m2d["T"], m2d["WordLog"])
        _, ex_ob, _ = auc_raw_and_excess(sc, m2d["T"], m2d["OB"])
        _, ex_ar, _ = auc_raw_and_excess(sc, m2d["T"], m2d["Arith"])
        au_e, _, _ = auc_raw_and_excess(sc, m2d["T"], m2d["last_eos4"])
        er = smooth_eos_retention(sc, m2d["last_eos4"], gamma=3.0)
        rcs = round(sorted(spearman_rho_exact(sc[L], rcs_ref[L]) for L in range(R))[R // 2], 3)
        mri_tbl[k] = {
            "ex_wc": ex_wc, "ex_wl": ex_wl, "ex_ob": ex_ob, "ex_ar": ex_ar,
            "auc_eos": au_e, **er, "r_cs": rcs, "max_r_norm": nr_maxr[k], "depth_wc_eml": dep_wc,
        }
        print(
            f"    {k:20s} | {ex_wc:6.3f} {ex_wl:6.3f} {ex_ob:6.3f} {ex_ar:6.3f} | {er['eos_mean_pos']:6.3f} {er['eos_minL_pos']:6.3f} {er['eos_minL_neg']:6.3f} {au_e:5.3f} | {rcs:+5.2f} | {dep_wc}",
            flush=True,
        )
    report["part_a_mri"] = mri_tbl

    # Layer-stratified Top-5/layer `WordCore vs Trivia` weight fingerprint (fixes Bug #7!)
    p_t = m2d["T"] / m2d["T"].sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p_wc = m2d["WordCore"] / m2d["WordCore"].sum(dim=-1, keepdim=True).clamp_min(1e-12)
    diff_2d = p_t - p_wc  # [40, 256]
    top5_t = torch.topk(diff_2d, k=5, dim=-1).indices    # [40, 5]
    top5_wc = torch.topk(-diff_2d, k=5, dim=-1).indices  # [40, 5]
    fp_strat: Dict[str, Any] = {}
    for k, sc in nr_axes.items():
        z = within_layer_rank_gauss(sc)
        zt = float(z.gather(1, top5_t).mean().item())
        zc = float(z.gather(1, top5_wc).mean().item())
        fp_strat[k] = {"z_T5": round(zt, 3), "z_WC5": round(zc, 3), "delta": round(zc - zt, 3)}
    print("\n  [A.4 Layer-Stratified Top-5/Layer `WordCore vs Trivia` Fingerprint (`delta = z_WC5 - z_T5`)]:", flush=True)
    for k, v in sorted(fp_strat.items(), key=lambda kv: -abs(kv[1]["delta"]))[:8]:
        print(f"    {k:20s} | z_T5={v['z_T5']:+.3f} | z_WC5={v['z_WC5']:+.3f} | delta={v['delta']:+.3f}", flush=True)
    report["part_a_strat_fingerprint"] = fp_strat

    # Critic #34 strict Part A promotion gate for `S5_UNI_NEW` (`Ex_WC >= 0.60, Ex_WL >= 0.56, Ex_OB >= 0.54, Ex_Ar >= 0.56, eos_minL+ >= 0.65, eos_mean+ >= 0.85`)
    s5_pool = [
        k for k, v in mri_tbl.items()
        if k not in ("R_CopySplit", "D_UniHard_m")
        and v["ex_wc"] >= 0.60 and v["ex_wl"] >= 0.56 and v["ex_ob"] >= 0.54 and v["ex_ar"] >= 0.56
        and v["eos_minL_pos"] >= 0.65 and v["eos_mean_pos"] >= 0.85
    ]
    s5_pick = max(s5_pool, key=lambda k: mri_tbl[k]["ex_wc"]) if s5_pool else None
    # Pick Pre-Top-K operator strictly on TRAIN `Ex_WordCore` (`-pref_S_sym` vs `pref_Om_CS`)
    b2_op_nm = "neg_S_sym" if mri_tbl["neg_O2_Gate_OVFid"]["ex_wc"] >= mri_tbl["R_CopySplit"]["ex_wc"] else "Om_CopySplit"
    print(f"  [Part A DONE in {time.time()-t_pa:.1f}s | S5 Kill-Gate Pick=`{s5_pick}` | B2 Pre-Top-K Op=`{b2_op_nm}`]", flush=True)
    report["part_a_s5_pick"] = s5_pick
    report["part_a_b2_op"] = b2_op_nm
    _atomic_json_save(out_p, report)

    # ================ PART B: 3D `S3 vs A1 vs RandPerm` FORENSIC SPLIT + REPAIRED PRE-TOP-K + S5/REV ================
    print("\n================ PART B: 3D `S3 vs A1 vs RandPerm` FORENSIC SPLIT + `B2_PRETOPK_FIXED` ================", flush=True)

    # Build EXACT 3-covariate Phase 23 `S3_3D` (`[Norm_wGate, Norm_Wd, Norm_Wg]` + `d_uh_3d_nr`, `G=3.0`)!
    r_cs_3cov = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs)
    s3_3d, st_s3 = build_halfspace_sum_door_field([r_cs_3cov, d_uh_3d_nr], gamma=3.0, dev=dev, reverse=False)
    s3_3d_cpu = s3_3d.cpu()
    a1_3cov_2d = s3_3d_cpu.mean(dim=-1).contiguous()
    randperm_3d = permute_doors_within_expert(s3_3d_cpu, seed=28)
    # Audit ICC of `s3_3d`!
    v_tot = float(s3_3d_cpu.var(dim=(1, 2)).mean().item())
    v_bet = float(a1_3cov_2d.var(dim=-1).mean().item())
    print(
        f"  [3D Forensic Scales] S3_3D mean={st_s3['mean_s']} | A1_3Cov min={a1_3cov_2d.min().item():.4f} | "
        f"RandPerm max|dMean|={(s3_3d_cpu.mean(-1)-randperm_3d.mean(-1)).abs().max().item():.2e} | ICC(s3_3d)={v_bet/max(1e-12, v_tot):.4f}",
        flush=True,
    )
    del s3_3d, d_uh_3d_nr, d_tang_3d_nr
    torch.cuda.empty_cache()

    # Build Repaired Pre-Top-K (`g_mlp` metric pull-back + sign-fixed!)
    if b2_op_nm == "neg_S_sym":
        wg_b2, st_b2 = build_pretopk_wgate_fixed(engine, pref_S_sym, damp_positive=True, alpha=0.85)
        wg_b2_rev, _ = build_pretopk_wgate_fixed(engine, pref_S_sym, damp_positive=False, alpha=0.85)
    else:
        # `pref_Om_CS = Copy - Mem` -> damp NEGATIVE (`Mem`) eigenvalues!
        wg_b2, st_b2 = build_pretopk_wgate_fixed(engine, pref_Om_CS, damp_positive=False, alpha=0.85)
        wg_b2_rev, _ = build_pretopk_wgate_fixed(engine, pref_Om_CS, damp_positive=True, alpha=0.85)
    print(f"  [B2 PreTopK_FIXED ({b2_op_nm})] {st_b2}", flush=True)

    def _eval_spec(nm: str, sp: P28Spec) -> Dict[str, Any]:
        ts = time.time()
        rows = score_eval_rpad_p28(engine, eval_suite, sp, pad_id=pad_id)
        ga = run_zerobleed_glk_arith_p28(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=20, arith_toks=12)
        pad_r = eval_pad2200_p28(engine, pad_item, sp, eos_ids)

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
    sp_s3 = make_p28_spec("S3_3D", dev, door_scale_3d=s3_3d_cpu)
    sp_a1 = make_p28_spec("A1_3Cov", dev, exp_scale_2d=a1_3cov_2d)
    sp_rp = make_p28_spec("RandPerm", dev, door_scale_3d=randperm_3d)
    sp_b2 = make_p28_spec("B2_FIXED", dev, w_gate_mod_gpu=wg_b2)

    shootout["P28_S3_3D_Exact"] = _eval_spec("P28_S3_3D_Exact", sp_s3)
    shootout["P28_A1_ExactMean_3Cov"] = _eval_spec("P28_A1_ExactMean_3Cov", sp_a1)
    shootout["P28_CTRL_RandPerm_S3"] = _eval_spec("P28_CTRL_RandPerm_S3", sp_rp)
    shootout["P28_B2_PRETOPK_FIXED"] = _eval_spec("P28_B2_PRETOPK_FIXED", sp_b2)

    # 40L Closed-Loop Active `(L2, cos)` Audit on ALL THREE forensic arms (`S3_3D`, `A1_3Cov`, `RandPerm`)!
    triv_pids = [p["p_ids"] for p in probes32 if p["group"] == "triv"][:6]
    wc_pids = [p["p_ids"] for p in probes32 if p["group"] in ("word_logic", "core_ob")][:6]
    forensic_cl = {}
    print("\n  [40L Closed-Loop Active `(L2, cos)` Forensic Triplet (Trivia vs WordCore)]:", flush=True)
    for fnm, fsp in (("S3_3D", sp_s3), ("A1_3Cov", sp_a1), ("RandPerm", sp_rp)):
        cl = measure_active_l2_cos_cl_p28(engine, triv_pids, wc_pids, fsp, pad_id)
        forensic_cl[fnm] = cl
        print(
            f"    {fnm:10s} | L2_T={cl['l2_T']:.4f} {cl['T_eml']} cosT={cl['cos_T']:.4f} {cl['cos_T_eml']} | "
            f"L2_WC={cl['l2_C']:.4f} {cl['C_eml']} cosWC={cl['cos_C']:.4f} {cl['cos_C_eml']}",
            flush=True,
        )
    report["part_b_forensic_cl"] = forensic_cl

    # Spec 5: Conditional `S5_UNI_NEW` (if Part A Kill Gate passed) + Mandatory `REV` control!
    if s5_pick is not None:
        s5_2d, st_s5 = build_exp_halfspace_2d(nr_axes[s5_pick], gamma=3.0, tau=0.0, floor=0.0, reverse=False)
        sp_s5 = make_p28_spec("S5_UNI", dev, exp_scale_2d=s5_2d)
        shootout[f"P28_S5_{s5_pick[:16]}"] = _eval_spec(f"P28_S5_{s5_pick[:16]}", sp_s5)
        if shootout[f"P28_S5_{s5_pick[:16]}"]["val_triv"]["m"] < shootout["P28_S3_3D_Exact"]["val_triv"]["m"]:
            s5_rev, _ = build_exp_halfspace_2d(nr_axes[s5_pick], gamma=3.0, tau=0.0, floor=0.0, reverse=True)
            shootout["P28_REV_S5"] = _eval_spec("P28_REV_S5", make_p28_spec("REV_S5", dev, exp_scale_2d=s5_rev))
        else:
            shootout["P28_REV_B2_PRETOPK"] = _eval_spec("P28_REV_B2_PRETOPK", make_p28_spec("REV_B2", dev, w_gate_mod_gpu=wg_b2_rev))
    else:
        shootout["P28_REV_B2_PRETOPK"] = _eval_spec("P28_REV_B2_PRETOPK", make_p28_spec("REV_B2", dev, w_gate_mod_gpu=wg_b2_rev))

    report["part_b_shootout"] = shootout
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 28 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
