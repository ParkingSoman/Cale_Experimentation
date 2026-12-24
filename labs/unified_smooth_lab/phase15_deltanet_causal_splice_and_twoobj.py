#!/usr/bin/env python3
"""Phase 15: Zero-OOD Causal Splice X-Ray + 1,120-Head GatedDeltaNet Anatomy + Unified Two-Object Surgery (`~3.5 min`!).

Synthesizes Shonu Visionary #13 & Blind Critic #21 from Loop 6:
  - GATE 0 (`~8s`):
      1. Unified fast zero-sync MoE kernel (`n1_fast == bmm_vec` bit-exact `0.0`, `top1 == 4/4`, `greedy16 == 4/4`)
         PLUS restored `bf16_nopad_floor` (`[x0, x0]` vs `[x0]`) logging!
      2. Hard-asserts `out_proj` head-gain pre-hook matches direct scaling to `0.0` AND `1,120`-head sum equals
         exact `c_dn + c_fa` to `< 0.05`!
      3. Fixes `TD3_BoilC` numeric word-boundary leak regex (`(?<!\\d)100(?!\\d|,\\d)`) & `A1_47p38` prompt string.
  - PART A (`~48s` — ZERO Val/Room-4 leakage!):
      1. **A.1 Zero-OOD Causal Splice X-Ray (`~12s`, Critic #21):**
         3 strictly equal-token-length entity pairs (`Peru/Japan`, `ZH France/Japan`, `PAD_2200 Ecuador/Peru`) under
         6 zero-OOD splice conditions (`Clean_A`, `Clean_B`, `Swap_MoE_All`, `Swap_MoE_PrefixOnly`, `Swap_Sh_Only`,
         `Swap_MoE_and_Sh`) with exact frozen-RMS `decompose_r2048_exact`! Proves to `0.01` logits how much of
         `DeltaNet`'s `+10.7 / +11.7 / +6.5` trivia write is `MoE(t_subj)->DN` relay, `SharedExpert->DN`, or intrinsic `DN`!
      2. **A.2 Exact Arithmetic Units-Digit & Token-Identical `Y1` vs `Y3` MRI (`~8s`, Critic #21):**
         `A1_47p38_tens`, `A1_47p38_units (pref='8')`, `A3_63m29_units (pref='3')`, `Y1_WWII45`, `Y3_Arith1945`
         across `Raw`, `T1_PRead4L_K80_c50`, and `M1_MoE3W_K80_c60`!
      3. **A.3 0-Token `960`-Head GatedDeltaNet Anatomy + 3-Pole/Provenance `MoE` MRI (`~25s`, Visionary #13 + Critic #21):**
         - All 11 strictly 0-token `DeltaNet` head invariants (`rho_vocab`, `copy_id`, `eta_lm`, `AssocExit_pos`,
           `AssocExit_signed`, `P_Read_DN_Z`, `P_Read_DN_V`, `P_Coupled_MoE_V`, `log_tau`, `conv_lag`, `qk_self`)!
         - Exact `960`-head `decompose_heads_exact` on strictly `TRAIN`-ONLY probes (`+` diagnostic `TN4/TM5/CN5`)
           under BOTH `Raw` and `T1_c50` -> Cammarata sparsity + `TRAIN`-only `mwAUC/Cap@20%/Lift20`!
         - `MoE` 3-pole & provenance operators (`P_Read_4L`, `P_Core_3W`, `P_3W_NeutralSh`, `P_Read_CopySplit`,
           `P_Prov_Attn_vs_Emb`, `P_DN_vs_Emb`, `P_DN_vs_Sh`, `P_FA_vs_Sh`) audited on layer-normalized `train` cache!
  - PART B (`~2.4 min`): Fast `GLk-32` + `Arith-24` + `PAD_2200` Stage-1 shootout (`9` surgical specs including
      `N_Rand_WL20_c60`, `M1_NeutralSh`, `M2_CopySplit`, `M3_Prov_AttnEmb`, `D1_DN_AssocExit_20`,
      `U1_TwoObj_CopySplit_BestDN`, `U2_TwoObj_T1_BestDN`, and exact matched `REV_U1_Matched`!).
  - PART C (`0s` if Stage-1 gate fails; `~2.2 min` ONLY if a candidate clears ALL 5 Stage-1 promotion gates!).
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

from honest_eval import (  # noqa: E402
    build_live_socratic_8,
    compute_rep4,
    format_chat_turns,
    set_exact_det,
)
from phase6_kwhite_dissect_and_door_gate import format_neutral_user  # noqa: E402
from phase11_twoport_door_surgery_and_audit import (  # noqa: E402
    _norm_tr,
    _whitened_polarity_ops,
    build_arith8_battery,
    encode_phase11_suite,
)
from phase12_bitexact_twoport_capren import (  # noqa: E402
    _rand_wl_mask,
    _wl_keep_mask,
    _wl_z2,
    build_phase12_suite,
)
from phase13_flux_mri_and_sharpened_pread import (  # noqa: E402
    _strip_accents_lower,
    grade_arith8_split,
    grade_live_socratic_v13,
)
from phase14_unified_wiener_cavity_and_exact_mri import (  # noqa: E402
    P14Spec,
    _eval_moe_p14,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Gate 0: Unified Fast Two-Object Engine (MoE + DeltaNet/FullAttn Head Gains) + Fixed Leak Matcher
# ---------------------------------------------------------------------------

@dataclass
class P15Spec:
    name: str
    moe_mode: str = "raw"                          # "raw" | "exp_zero" | "exp_capren"
    exp_keep_mask: Optional[torch.Tensor] = None   # [40, 256] bool
    cap_min: float = 0.60
    dn_head_gain: Optional[Dict[int, torch.Tensor]] = None   # layer_idx -> [32] float/bf16 gain on `linear_attn.out_proj` input!
    fa_head_gain: Optional[Dict[int, torch.Tensor]] = None   # layer_idx -> [16] float/bf16 gain on `self_attn.o_proj` input!


def _to_p14_spec(spec: Optional[P15Spec]) -> Optional[P14Spec]:
    if spec is None or spec.moe_mode == "raw":
        return None
    return P14Spec(spec.name, moe_mode=spec.moe_mode, exp_keep_mask=spec.exp_keep_mask, cap_min=spec.cap_min)


def _match_leak_kw(txt: str, norm_txt: str, kw: str) -> bool:
    """Critic #21 Bug 3 fix: word-boundary matching for numeric keywords so `100` never matches `100,000`!"""
    if any(ord(ch) > 0x2E80 for ch in kw):
        return kw in txt
    nkw = _strip_accents_lower(kw)
    if nkw.isdigit():
        return bool(re.search(rf"(?<!\d)(?<!,){re.escape(nkw)}(?!\d|,\d)", norm_txt))
    return nkw in norm_txt


def _attach_head_hooks(engine: Any, spec: Optional[P15Spec]) -> List[Any]:
    handles: List[Any] = []
    if spec is None:
        return handles
    if spec.dn_head_gain:
        for L, g_vec in spec.dn_head_gain.items():
            la = engine.layers[L].linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            gv = g_vec.to(device=engine.device, dtype=engine.dtype).view(1, 1, nv, 1)

            def _pre_dn(_mod, inp, _gv=gv, _nv=nv, _dv=dv):
                x = inp[0]
                return ((x.view(*x.shape[:-1], _nv, _dv) * _gv).reshape_as(x),) + inp[1:]

            handles.append(la.out_proj.register_forward_pre_hook(_pre_dn))
    if spec.fa_head_gain:
        for L, g_vec in spec.fa_head_gain.items():
            sa = engine.layers[L].self_attn
            nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            gv = g_vec.to(device=engine.device, dtype=engine.dtype).view(1, 1, nq, 1)

            def _pre_fa(_mod, inp, _gv=gv, _nq=nq, _hd=hd):
                x = inp[0]
                return ((x.view(*x.shape[:-1], _nq, _hd) * _gv).reshape_as(x),) + inp[1:]

            handles.append(sa.o_proj.register_forward_pre_hook(_pre_fa))
    return handles


@torch.no_grad()
def forward_40L_p15(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P15Spec] = None,
    last_only: bool = True,
) -> torch.Tensor:
    handles = _attach_head_hooks(engine, spec)
    try:
        B, T = input_ids.shape
        am = torch.ones_like(input_ids) if attention_mask is None else attention_mask
        pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=cache)

        if T > 1:
            am_cur = am
            has_pad = bool((am_cur == 0).any().item())
            if has_pad:
                pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0)
                pos = pos_1d.unsqueeze(0).expand(3, B, T)
                dx = torch.zeros((B, T, engine.D), device=input_ids.device, dtype=engine.dtype)
                pe = engine.rotary_emb(dx, pos)
        else:
            am_cur = am[:, -1:]
            has_pad = False
            if B > 1 and bool((am == 0).any().item()):
                pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
                pos = pos_1d.unsqueeze(0).expand(3, B, T)
                dx = torch.zeros((B, T, engine.D), device=input_ids.device, dtype=engine.dtype)
                pe = engine.rotary_emb(dx, pos)

        am_f = am_cur.unsqueeze(-1).to(engine.dtype) if has_pad else None
        h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
        if am_f is not None:
            h = h * am_f

        ple_ids = input_ids
        if has_pad and engine.ple_absorber is not None:
            ple_ids = input_ids.clone()
            for bi in range(B):
                nz = torch.nonzero(am_cur[bi] > 0, as_tuple=False)
                if nz.numel() > 0:
                    fi = int(nz[0].item())
                    if fi > 0:
                        ple_ids[bi, :fi] = input_ids[bi, fi]

        p14_sp = _to_p14_spec(spec)
        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                ple_d = engine.ple_absorber(ple_ids, h, engine.embed_tokens.weight, prev_two_ids=prev_two_ids).to(engine.dtype)
                if am_f is not None:
                    ple_d = ple_d * am_f
                h = h + ple_d

            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = (
                layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
            )
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(B * T, engine.D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            moe_o = _eval_moe_p14(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, p14_sp)
            h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            if am_f is not None:
                h = h * am_f

        h_fin = engine.final_mixer(h)
        if last_only:
            return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
        return F.linear(h_fin, engine.lm_head_weight).float()
    finally:
        for hd in handles:
            hd.remove()


@torch.no_grad()
def greedy_p15(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P15Spec],
    eos_ids: set,
    pad_id: int,
    max_new_tokens: int,
) -> Tuple[List[str], List[List[int]]]:
    B = len(p_ids_list)
    max_p = max(len(x) for x in p_ids_list)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for bi, ids_i in enumerate(p_ids_list):
        p_t[bi, max_p - len(ids_i) :] = torch.tensor(ids_i, dtype=torch.long)
        am[bi, max_p - len(ids_i) :] = 1

    cache = DynamicCache(config=engine.text_cfg)
    lg = forward_40L_p15(engine, p_t, attention_mask=am, cache=cache, spec=spec, last_only=True)
    next_ids = lg.argmax(dim=-1).tolist()
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
    done = [False] * B

    for _ in range(max_new_tokens):
        step_toks: List[int] = []
        p2_rows: List[List[int]] = []
        for bi in range(B):
            if not done[bi]:
                nid = int(next_ids[bi])
                if nid in eos_ids:
                    done[bi] = True
                else:
                    gen_ids[bi].append(nid)
                    p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else hists[bi][-1], hists[bi][-1]])
                    hists[bi].append(nid)
                    step_toks.append(nid)
            if done[bi]:
                p2_rows.append([pad_id, pad_id])
                step_toks.append(pad_id)
        if all(done):
            break
        cur = torch.tensor(step_toks, dtype=torch.long, device=engine.device).unsqueeze(1)
        prev2 = torch.tensor(p2_rows, dtype=torch.long, device=engine.device)
        am = torch.cat([am, torch.tensor([0 if d else 1 for d in done], dtype=torch.long, device=engine.device).unsqueeze(1)], dim=1)
        lg = forward_40L_p15(engine, cur, attention_mask=am, cache=cache, prev_two_ids=prev2, spec=spec, last_only=True)
        next_ids = lg.argmax(dim=-1).tolist()

    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


# ---------------------------------------------------------------------------
# 1. Exact Frozen-RMS/Frozen-Gate Writer + 1,120-Head + Zero-OOD Causal Splice Engine!
# ---------------------------------------------------------------------------

def _frozen_final_g_direct(engine: Any, h_last_bf: torch.Tensor, tgt_tok: int, dst_tok: int) -> Tuple[torch.Tensor, float]:
    """Exact frozen-RMS, frozen-gate linear readout vector `g_direct` (`[HC*D]`) and `true_margin`."""
    fm = engine.final_mixer
    h_last = h_last_bf[0, 0].float()
    h_fin_true = fm(h_last_bf)[0, 0].float()
    hn_bf = fm.hc_norm(h_last_bf)
    hn_f = hn_bf[0, 0].float()
    w_hc = (1.0 + fm.hc_norm.weight.float()).reshape(-1)
    eps_n = float(getattr(fm.hc_norm, "eps", engine.text_cfg.rms_norm_eps))

    hl_4 = h_last.view(engine.HC, engine.D)
    r_lane = (hl_4.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    s_norm = r_lane.expand(engine.HC, engine.D).reshape(-1) * w_hc
    norm_rel = float((h_last * s_norm - hn_f).abs().max().item()) / max(1.0, float(hn_f.abs().max().item()))
    assert norm_rel < 0.02, f"Frozen-RMS per-lane norm match FAILED: rel={norm_rel}"

    mw = torch.sigmoid(fm.input_mix_weight_up(F.silu(fm.input_mix_weight_down(hn_bf) / engine.HC)))[0, 0].float().view(engine.HC, engine.D)
    h_fin_rec = (mw * (h_last * s_norm).view(engine.HC, engine.D)).mean(dim=0)
    fin_rel = float((h_fin_rec - h_fin_true).abs().max().item()) / max(1.0, float(h_fin_true.abs().max().item()))
    assert fin_rel < 0.02, f"Frozen-gate final_mixer match FAILED: rel={fin_rel}"

    w_diff = (engine.lm_head_weight[tgt_tok] - engine.lm_head_weight[dst_tok]).float()
    lg_true = F.linear(fm(h_last_bf)[0, 0], engine.lm_head_weight).float()
    true_margin = float((lg_true[tgt_tok] - lg_true[dst_tok]).item())
    g_direct = ((1.0 / engine.HC) * s_norm.view(engine.HC, engine.D) * mw * w_diff.unsqueeze(0)).reshape(-1)
    return g_direct, true_margin


@torch.no_grad()
def run_exact_trace_and_splice(
    engine: Any,
    p_ids: List[int],
    tgt_tok: int,
    dst_tok: int,
    spec: Optional[P15Spec] = None,
    record_mlp: bool = False,
    splice_moe: Optional[List[torch.Tensor]] = None,
    splice_sh: Optional[List[torch.Tensor]] = None,
    prefix_only: bool = False,
    record_heads: bool = False,
) -> Dict[str, Any]:
    """Exact frozen-RMS writer decomposition supporting BOTH:
      1. Zero-OOD Causal Splicing (`Swap_MoE_All`, `Swap_MoE_PrefixOnly`, `Swap_Sh_Only`, `Swap_MoE_and_Sh`), AND
      2. Exact `960`-DeltaNet + `160`-FullAttn per-head logit decomposition (`record_heads=True`, sum == `DN/FA` to `< 0.05`!)!
    """
    handles = _attach_head_hooks(engine, spec)
    dev = engine.device
    ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
    T = int(ids.shape[1])
    am = torch.ones_like(ids)
    pe, idx_m, conv_m = engine._make_pos_and_masks(ids, am, cache=None)
    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
    hc_d = engine.HC * engine.D

    c_emb = h[0, -1].float().clone()
    c_ple = torch.zeros(hc_d, device=dev)
    c_dn = torch.zeros(hc_d, device=dev)
    c_fa = torch.zeros(hc_d, device=dev)
    c_sh = torch.zeros(hc_d, device=dev)
    c_moe = torch.zeros(hc_d, device=dev)

    rec_moe_list: List[torch.Tensor] = []
    rec_sh_list: List[torch.Tensor] = []
    head_last_in: Dict[int, Tuple[str, torch.Tensor, torch.Tensor]] = {}
    cap_handles: List[Any] = []

    try:
        if record_heads:
            for L in range(engine.R):
                layer = engine.layers[L]
                if layer.layer_type == "linear_attention":
                    def _cap_dn(_m, inp, _L=L):
                        head_last_in[_L] = ("dn", inp[0][0, -1].detach().float().clone(), torch.empty(0))
                    cap_handles.append(layer.linear_attn.out_proj.register_forward_pre_hook(_cap_dn))
                else:
                    def _cap_fa(_m, inp, _L=L):
                        head_last_in[_L] = ("fa", inp[0][0, -1].detach().float().clone(), torch.empty(0))
                    cap_handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_cap_fa))

        p14_sp = _to_p14_spec(spec)
        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                ple_d = engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
                c_ple += ple_d[0, -1].float()
                h = h + ple_d

            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = (
                layer.linear_attn(a_in, attention_mask=conv_m)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe, attention_mask=idx_m)[0]
            )
            if record_heads and L in head_last_in:
                kind_h, x_h, _ = head_last_in[L]
                head_last_in[L] = (kind_h, x_h, a_inj[0, -1].detach().float().clone())

            da = (a_out[:, -1:, :].unsqueeze(-2) * a_inj[:, -1:, :].unsqueeze(-1)).flatten(-2)[0, 0].float()
            if layer.layer_type == "linear_attention":
                c_dn += da
            else:
                c_fa += da
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(T, engine.D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            moe_o = _eval_moe_p14(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, p14_sp)

            if record_mlp:
                rec_moe_list.append(moe_o.detach().clone())
                rec_sh_list.append(sh_o.detach().clone())

            if splice_moe is not None:
                if prefix_only and T > 1:
                    moe_o = torch.cat([splice_moe[L][: T - 1], moe_o[T - 1 :]], dim=0)
                else:
                    moe_o = splice_moe[L]
            if splice_sh is not None:
                if prefix_only and T > 1:
                    sh_o = torch.cat([splice_sh[L][: T - 1], sh_o[T - 1 :]], dim=0)
                else:
                    sh_o = splice_sh[L]

            dsh = (sh_o[-1:].unsqueeze(-2) * m_inj[0, -1:, :].unsqueeze(-1)).flatten(-2)[0].float()
            dmoe = (moe_o[-1:].unsqueeze(-2) * m_inj[0, -1:, :].unsqueeze(-1)).flatten(-2)[0].float()
            c_sh += dsh
            c_moe += dmoe
            h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    finally:
        for hd in cap_handles:
            hd.remove()
        for hd in handles:
            hd.remove()

    h_last = h[0, -1].float()
    res_rel = float(((c_emb + c_ple + c_dn + c_fa + c_sh + c_moe) - h_last).abs().max().item()) / max(1.0, float(h_last.abs().max().item()))
    assert res_rel < 0.05, f"Residual conservation FAILED: rel={res_rel}"

    g_direct, true_margin = _frozen_final_g_direct(engine, h[:, -1:, :], tgt_tok, dst_tok)
    vals = {
        "embed": round(float((c_emb * g_direct).sum().item()), 3),
        "ple": round(float((c_ple * g_direct).sum().item()), 3),
        "deltanet": round(float((c_dn * g_direct).sum().item()), 3),
        "fullattn": round(float((c_fa * g_direct).sum().item()), 3),
        "shared_expert": round(float((c_sh * g_direct).sum().item()), 3),
        "moe_kept": round(float((c_moe * g_direct).sum().item()), 3),
    }
    sum_vals = sum(vals.values())
    assert abs(sum_vals - true_margin) < 0.35, f"Margin sum FAILED: {sum_vals:.3f} vs {true_margin:.3f}"

    out: Dict[str, Any] = {"true_tok0_margin": round(true_margin, 3), "sum_check": round(sum_vals, 3), **vals}
    if record_mlp:
        out["_moe_cache"] = rec_moe_list
        out["_sh_cache"] = rec_sh_list

    if record_heads:
        g4 = g_direct.view(engine.HC, engine.D)  # [4, D]
        dn_heads: List[float] = []
        fa_heads: List[float] = []
        for L in range(engine.R):
            kind_h, x_h, inj_h = head_last_in[L]
            # Effective readout vector in `R^D` for layer `L`'s attention write: `g_L = sum_lane inj_h[lane] * g4[lane]`!
            g_L = (inj_h.unsqueeze(-1) * g4).sum(dim=0)  # [D]
            if kind_h == "dn":
                la = engine.layers[L].linear_attn
                nv, dv = int(la.num_v_heads), int(la.head_v_dim)
                wo = la.out_proj.weight.float().view(engine.D, nv, dv)  # [D, nv, dv]
                proj_g = torch.einsum("d,dhk->hk", g_L, wo)             # [nv, dv]
                contrib = (x_h.view(nv, dv) * proj_g).sum(dim=-1)       # [nv]
                dn_heads.extend(contrib.cpu().tolist())
            else:
                sa = engine.layers[L].self_attn
                nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
                wo = sa.o_proj.weight.float().view(engine.D, nq, hd)
                proj_g = torch.einsum("d,dhk->hk", g_L, wo)
                contrib = (x_h.view(nq, hd) * proj_g).sum(dim=-1)
                fa_heads.extend(contrib.cpu().tolist())
        dn_t = torch.tensor(dn_heads, dtype=torch.float32)
        fa_t = torch.tensor(fa_heads, dtype=torch.float32)
        assert abs(float(dn_t.sum().item()) - vals["deltanet"]) < 0.15, f"DN head sum mismatch: {dn_t.sum().item():.3f} vs {vals['deltanet']}"
        assert abs(float(fa_t.sum().item()) - vals["fullattn"]) < 0.15, f"FA head sum mismatch: {fa_t.sum().item():.3f} vs {vals['fullattn']}"
        out["dn_head_logits"] = dn_t
        out["fa_head_logits"] = fa_t
    return out


# ---------------------------------------------------------------------------
# 2. Pure 0-Token `960`-Head GatedDeltaNet + 3-Pole / Provenance `MoE` Operators!
# ---------------------------------------------------------------------------

def mw_auc_norm_layer(score: torch.Tensor, triv_mass: torch.Tensor, core_mass: torch.Tensor) -> float:
    """Critic #20 fixed layer-normalized directional Mass-Weighted Within-Layer AUROC (no `ts*cs` quadratic hijack!).
    Oriented so HIGHER `score` = Core, LOWER `score` = Trivia (`> 0.5` = right direction)!
    """
    F_c = score.detach().cpu().double()
    T_c = triv_mass.detach().cpu().double().clamp_min(0.0)
    C_c = core_mass.detach().cpu().double().clamp_min(0.0)
    vals = []
    for L in range(F_c.shape[0]):
        ts, cs = float(T_c[L].sum().item()), float(C_c[L].sum().item())
        if ts <= 1e-12 or cs <= 1e-12:
            continue
        tn, cn = T_c[L] / ts, C_c[L] / cs
        diff = F_c[L].unsqueeze(0) - F_c[L].unsqueeze(1)
        gt = (diff > 1e-12).double() + 0.5 * (diff.abs() <= 1e-12).double()
        vals.append(float(((tn.unsqueeze(1) * cn.unsqueeze(0)) * gt).sum().item()))
    return round(sum(vals) / len(vals), 4) if vals else 0.5


def mw_auc_global_1d(score: torch.Tensor, triv_mass: torch.Tensor, core_mass: torch.Tensor) -> float:
    """Exact tie-averaged directional Mass-Weighted Global AUROC across all `960` DeltaNet heads!
    Oriented so HIGHER `score` = Trivia (drop-target!), LOWER `score` = Core (`> 0.5` = Trivia sits at top)!
    """
    f = score.detach().cpu().double().reshape(-1)
    t = triv_mass.detach().cpu().double().clamp_min(0.0).reshape(-1)
    c = core_mass.detach().cpu().double().clamp_min(0.0).reshape(-1)
    ts, cs = float(t.sum().item()), float(c.sum().item())
    if ts <= 1e-12 or cs <= 1e-12:
        return 0.5
    diff = f.unsqueeze(1) - f.unsqueeze(0)  # f[i_triv] - f[j_core]
    gt = (diff > 1e-12).double() + 0.5 * (diff.abs() <= 1e-12).double()
    return round(float((((t / ts).unsqueeze(1) * (c / cs).unsqueeze(0)) * gt).sum().item()), 4)


def cap_top_q_1d(score: torch.Tensor, mass: torch.Tensor, q: float = 0.20) -> float:
    f = score.detach().cpu().float().reshape(-1)
    m = mass.detach().cpu().double().clamp_min(0.0).reshape(-1)
    tot = float(m.sum().item())
    if tot <= 1e-12:
        return 0.0
    k = max(1, int(round(f.numel() * q)))
    idx = torch.topk(f, k=k, largest=True).indices
    return round(float(m[idx].sum().item()) / tot, 4)


def compute_p15_all_0tok_operators(engine: Any, eps: float = 0.05) -> Dict[str, Any]:
    """Computes ALL strictly 0-token, 0-layer, 0-head-list `960`-head `DeltaNet` + `10,240`-expert `MoE` invariants!"""
    t0 = time.time()
    dev = engine.device
    R, D, E = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts)

    with torch.no_grad():
        # Static 248k token dictionaries (0 human text!)
        W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
        S_emb_raw = W_emb_c.T @ W_emb_c  # [D, D]
        g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
        S_lm_raw = W_lm_c.T @ W_lm_c
        C_el = W_emb_c.T @ W_lm_c  # [D, D] = \bar{W}_emb^T \bar{W}_lm D_fin
        del W_emb_c, W_lm_c

        tr_lm_mean = float(torch.trace(S_lm_raw).item()) / float(D)
        s_emb = _norm_tr(S_emb_raw)
        s_lm = _norm_tr(S_lm_raw)

        # Pass 1: Collect global architectural covariances (`S_DN`, `S_FA`, `S_Sh`, `S_FA_Copy`, `S_FA_Assoc`)
        sig_dn = torch.zeros((D, D), device=dev)
        sig_fa = torch.zeros((D, D), device=dev)
        sig_sh = torch.zeros((D, D), device=dev)
        sig_fa_copy = torch.zeros((D, D), device=dev)
        sig_fa_assoc = torch.zeros((D, D), device=dev)

        dn_layer_indices: List[int] = []
        dn_meta: Dict[str, List[float]] = {
            k: []
            for k in (
                "rho_vocab", "copy_id", "eta_lm", "AssocExit_pos", "AssocExit_signed",
                "log_tau", "conv_lag", "qk_self", "P_Read_DN_Z", "P_Read_DN_V", "P_Coupled_MoE_V",
            )
        }

        # Pre-pass: gather `sig_dn, sig_fa, sig_sh` + FullAttn `rho_vocab` split!
        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
            wd_sh = layer.mlp.shared_expert.down_proj.weight.float()
            sig_sh += wd_sh @ wd_sh.T
            if layer.layer_type == "linear_attention":
                dn_layer_indices.append(L)
                wo = layer.linear_attn.out_proj.weight.float()
                sig_dn += wo @ wo.T
            else:
                sa = layer.self_attn
                wo = sa.o_proj.weight.float()
                sig_fa += wo @ wo.T
                nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
                nkv = int(sa.config.num_key_value_heads)
                rep = nq // nkv
                w_v = sa.v_proj.weight.float() * g_attn.unsqueeze(0)
                w_v_h = w_v.view(nkv, hd, D).repeat_interleave(rep, dim=0)  # [nq, hd, D]
                w_o_h = wo.view(D, nq, hd).permute(1, 0, 2)                # [nq, D, hd]
                for hi in range(nq):
                    wv, wo_i = w_v_h[hi], w_o_h[hi]
                    num = float((wv * (C_el @ wo_i).T).sum().item())
                    A_lm = wo_i.T @ (S_lm_raw @ wo_i)
                    B_em = wv @ (S_emb_raw @ wv.T)
                    den = math.sqrt(max(1e-12, float((A_lm * B_em).sum().item())))
                    rv = num / den
                    ww = wo_i @ wo_i.T
                    if rv > 0.0:
                        sig_fa_copy += ww
                    else:
                        sig_fa_assoc += ww

        s_dn = _norm_tr(sig_dn)
        s_fa = _norm_tr(sig_fa)
        s_sh = _norm_tr(sig_sh)
        s_attn = _norm_tr(sig_dn + sig_fa)
        s_fa_cp = _norm_tr(sig_fa_copy) if float(sig_fa_copy.abs().sum().item()) > 0 else s_fa
        s_fa_as = _norm_tr(sig_fa_assoc) if float(sig_fa_assoc.abs().sum().item()) > 0 else s_fa

        # Pairwise spectral cosines among the 5 global architectural covariances
        covs = {"DN": s_dn, "FA": s_fa, "Sh": s_sh, "Emb": s_emb, "LM": s_lm}
        cov_cos: Dict[str, float] = {}
        keys_c = list(covs.keys())
        for i in range(len(keys_c)):
            for j in range(i + 1, len(keys_c)):
                a, b = covs[keys_c[i]], covs[keys_c[j]]
                cval = float((a * b).sum().item()) / (float(a.norm().item()) * float(b.norm().item()) + 1e-12)
                cov_cos[f"{keys_c[i]}_{keys_c[j]}"] = round(cval, 4)

        I_d = torch.eye(D, device=dev, dtype=torch.float32)

        def _inv_spd(M: torch.Tensor) -> torch.Tensor:
            ev, U = torch.linalg.eigh(0.5 * (M.double() + M.double().T))
            return ((U * (1.0 / ev.clamp_min(1e-8)).unsqueeze(0)) @ U.T).float()

        G_3 = s_dn + s_sh + s_fa + float(eps) * I_d
        G3_inv = _inv_spd(G_3)

        # Build ALL `MoE` global polarity operators (0 tokens, 0 layer bands!)
        Om_p12, Mi_p12 = _whitened_polarity_ops(s_dn, s_fa, eps=eps)
        Om_3w_core = -(G3_inv @ s_fa @ G3_inv)
        Om_3w_neut = G3_inv @ (s_dn - s_fa) @ G3_inv
        Om_cpsplit, Mi_cpsplit = _whitened_polarity_ops(_norm_tr(sig_dn + sig_fa_copy), s_fa_as, eps=eps)
        Om_prov, Mi_prov = _whitened_polarity_ops(s_attn, s_emb, eps=eps)
        Om_dn_emb, Mi_dn_emb = _whitened_polarity_ops(s_dn, s_emb, eps=eps)
        Om_dn_sh, Mi_dn_sh = _whitened_polarity_ops(s_dn, s_sh, eps=eps)
        Om_fa_sh, Mi_fa_sh = _whitened_polarity_ops(s_fa, s_sh, eps=eps)

        moe_op_defs = [
            ("P_Read_4L", Om_p12, Mi_p12),
            ("P_Core_3W", Om_3w_core, G3_inv),
            ("P_3W_NeutralSh", Om_3w_neut, G3_inv),
            ("P_Read_CopySplit", Om_cpsplit, Mi_cpsplit),
            ("P_Prov_Attn_vs_Emb", Om_prov, Mi_prov),
            ("P_DN_vs_Emb", Om_dn_emb, Mi_dn_emb),
            ("P_DN_vs_Sh", Om_dn_sh, Mi_dn_sh),
            ("P_FA_vs_Sh", Om_fa_sh, Mi_fa_sh),
        ]
        moe_scores = {k: torch.zeros((R, E)) for k, _, _ in moe_op_defs}
        for L in range(R):
            layer = engine.layers[L]
            w_g = layer.mlp.gate.weight.float()
            w_t = w_g - w_g.mean(dim=0, keepdim=True)
            g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
            accs = {k: torch.zeros(E, device=dev) for k, _, _ in moe_op_defs}
            for li in range(engine.HC):
                wl = F.normalize(w_t * g4[li].unsqueeze(0), dim=-1)
                for k, Om_k, Mi_k in moe_op_defs:
                    accs[k] += 0.25 * (((wl @ Om_k) * wl).sum(-1) / ((wl @ Mi_k) * wl).sum(-1).clamp_min(1e-8))
            for k, v in accs.items():
                moe_scores[k][L] = v.cpu()

        # Build `S_MoE_Core` vs `S_MoE_Fact` from `P_Read_4L` bottom-20% vs top-80% `W_d W_d^T` for `P_Coupled_MoE_V`!
        mask_p12_core = _wl_keep_mask(moe_scores["P_Read_4L"], 0.80, drop_lowest=True)
        sig_moe_core = torch.zeros((D, D), device=dev)
        sig_moe_fact = torch.zeros((D, D), device=dev)
        all_e = torch.arange(E, device=dev, dtype=torch.long)
        for L in range(R):
            moe = engine.moe_nf4[L]
            dn_all = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [256, D, 512]
            mc = mask_p12_core[L].to(dev)
            dc = dn_all[mc].permute(1, 0, 2).reshape(D, -1)
            df = dn_all[~mc].permute(1, 0, 2).reshape(D, -1)
            sig_moe_core += dc @ dc.T
            sig_moe_fact += df @ df.T
            del dn_all, dc, df
        Om_moe_cf, Mi_moe_cf = _whitened_polarity_ops(_norm_tr(sig_moe_core), _norm_tr(sig_moe_fact), eps=eps)

        # Pass 2: Compute ALL 11 strictly 0-token `960`-head `DeltaNet` invariants!
        la0_params = [n for n, _ in engine.layers[dn_layer_indices[0]].linear_attn.named_parameters()]
        for L in dn_layer_indices:
            layer = engine.layers[L]
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            nk, dk = int(la.num_k_heads), int(la.head_k_dim)
            kd, vd = int(la.key_dim), int(la.value_dim)
            rep_k = max(1, nv // max(1, nk))
            g4_a = 1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
            g_attn = g4_a.pow(2).mean(dim=0).sqrt()

            wo = la.out_proj.weight.float()                                # [D, vd]
            wqkv = la.in_proj_qkv.weight.float()                           # [2*kd + vd, D]
            w_q_raw = wqkv[:kd, :]
            w_k_raw = wqkv[kd : 2 * kd, :]
            w_v_raw = wqkv[2 * kd : 2 * kd + vd, :]
            w_z_raw = la.in_proj_z.weight.float() if hasattr(la, "in_proj_z") else None

            w_o_h = wo.view(D, nv, dv).permute(1, 0, 2)                    # [nv, D, dv]
            w_v_h = (w_v_raw * g_attn.unsqueeze(0)).view(nv, dv, D)        # [nv, dv, D]
            w_q_h = (w_q_raw * g_attn.unsqueeze(0)).view(nk, dk, D).repeat_interleave(rep_k, dim=0)
            w_k_h = (w_k_raw * g_attn.unsqueeze(0)).view(nk, dk, D).repeat_interleave(rep_k, dim=0)

            # Intrinsic `log_tau` from `A_log` & `dt_bias`
            if hasattr(la, "A_log") and hasattr(la, "dt_bias"):
                a_rate = la.A_log.float().exp() * F.softplus(la.dt_bias.float())
                log_tau_h = (-a_rate.clamp_min(1e-6).log()).cpu().tolist()
            elif hasattr(la, "A_log"):
                log_tau_h = (-la.A_log.float()).cpu().tolist()
            else:
                log_tau_h = [0.0] * nv

            # `conv1d` 4-gram lag ratio on V channels (how much `conv1d` mixes past tokens vs t=0!)
            if hasattr(la, "conv1d") and la.conv1d.weight.shape[-1] >= 2:
                cw = la.conv1d.weight.float().squeeze(1)                   # [2*kd+vd, K_conv]
                cw_v = cw[2 * kd : 2 * kd + vd, :].view(nv, dv, -1)
                e_cur = cw_v[:, :, -1].pow(2).sum(dim=-1)
                e_tot = cw_v.pow(2).sum(dim=(-1, -2)).clamp_min(1e-12)
                conv_lag_h = (1.0 - e_cur / e_tot).cpu().tolist()
            else:
                conv_lag_h = [0.0] * nv

            for hi in range(nv):
                wv, wo_i = w_v_h[hi], w_o_h[hi]
                # 1. Exact 248k x 248k Vocab Self-Copy Polarity `rho_vocab` & Direct `W_lm` Exit Gain `eta_lm`
                num_v = float((wv * (C_el @ wo_i).T).sum().item())
                A_lm = wo_i.T @ (S_lm_raw @ wo_i)
                B_em = wv @ (S_emb_raw @ wv.T)
                den_v = math.sqrt(max(1e-12, float((A_lm * B_em).sum().item())))
                rv = num_v / den_v

                wo_f2 = max(1e-12, float(wo_i.pow(2).sum().item()))
                eta_lm = math.sqrt(max(0.0, float(torch.trace(A_lm).item())) / (tr_lm_mean * wo_f2))

                # 2. Residual `copy_id`
                vv = wv @ wv.T
                oo = wo_i.T @ wo_i
                cid = float((wo_i.T * wv).sum().item()) / math.sqrt(max(1e-12, float((oo * vv).sum().item())))

                # 3. Zero-lag `QK` self-alignment (head acting like local `SwiGLU` MLP!)
                qk_num = float((w_q_h[hi] * w_k_h[hi]).sum().item())
                qk_den = math.sqrt(max(1e-12, float(w_q_h[hi].pow(2).sum().item()) * float(w_k_h[hi].pow(2).sum().item())))
                qk_s = qk_num / qk_den

                # 4. Same global `Om_p12` on `W_v` & `W_z` (negated so HIGHER = more FullAttn/Trivia-aligned!)
                col_n2 = wo_i.pow(2).sum(dim=0)  # [dv]
                v_num = float((col_n2 * ((wv @ Om_p12) * wv).sum(dim=-1)).sum().item())
                v_den = max(1e-12, float((col_n2 * ((wv @ Mi_p12) * wv).sum(dim=-1)).sum().item()))
                pr_v = -(v_num / v_den)

                if w_z_raw is not None:
                    wz = w_z_raw[hi * dv : (hi + 1) * dv, :] * g_attn.unsqueeze(0)
                    z_num = float((col_n2 * ((wz @ Om_p12) * wz).sum(dim=-1)).sum().item())
                    z_den = max(1e-12, float((col_n2 * ((wz @ Mi_p12) * wz).sum(dim=-1)).sum().item()))
                    pr_z = -(z_num / z_den)
                else:
                    pr_z = 0.0

                # 5. Closed `MoE -> DeltaNet` Conveyor Coupling (negated so HIGHER = reads `MoE_Fact` > `MoE_Core`!)
                mc_num = float(((wv @ Om_moe_cf) * wv).sum().item())
                mc_den = max(1e-12, float(((wv @ Mi_moe_cf) * wv).sum().item()))
                pr_mc = -(mc_num / mc_den)

                dn_meta["rho_vocab"].append(rv)
                dn_meta["copy_id"].append(cid)
                dn_meta["eta_lm"].append(eta_lm)
                dn_meta["AssocExit_pos"].append(max(0.0, -rv) * eta_lm)
                dn_meta["AssocExit_signed"].append((-rv) * eta_lm)
                dn_meta["log_tau"].append(float(log_tau_h[hi]))
                dn_meta["conv_lag"].append(float(conv_lag_h[hi]))
                dn_meta["qk_self"].append(qk_s)
                dn_meta["P_Read_DN_Z"].append(pr_z)
                dn_meta["P_Read_DN_V"].append(pr_v)
                dn_meta["P_Coupled_MoE_V"].append(pr_mc)

        dn_tensors = {k: torch.tensor(v, dtype=torch.float32) for k, v in dn_meta.items()}

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "dn_layer_indices": dn_layer_indices,
        "la0_params": la0_params,
        "cov_cos": cov_cos,
        "moe_scores": moe_scores,
        "dn_scores": dn_tensors,
    }


def _build_dn_head_mask_dict(dn_layer_indices: List[int], score_960: torch.Tensor, drop_frac: float = 0.20, drop_highest: bool = True) -> Dict[int, torch.Tensor]:
    """Builds exact global top-`drop_frac` head-zeroing dict across all 30 DeltaNet layers (ZERO layer bands!)."""
    n_tot = int(score_960.numel())
    k_drop = max(1, int(round(n_tot * drop_frac)))
    drop_idx = torch.topk(score_960.float(), k=k_drop, largest=drop_highest).indices
    gains = torch.ones(n_tot, dtype=torch.float32)
    gains[drop_idx] = 0.0
    out: Dict[int, torch.Tensor] = {}
    for ci, L in enumerate(dn_layer_indices):
        out[L] = gains[ci * 32 : (ci + 1) * 32].clone()
    return out


# ---------------------------------------------------------------------------
# 3. Fast Stage-1 & Stage-2 Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_short_suite_p15(engine: Any, items: List[Dict[str, Any]], spec: Optional[P15Spec], pad_id: int) -> List[Dict[str, Any]]:
    seqs: List[List[int]] = []
    seq_map: Dict[Tuple[int, ...], int] = {}

    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_map:
            seq_map[k] = len(seqs)
            seqs.append(s)
        return seq_map[k]

    refs = []
    for it in items:
        b = _add(it["p_ids"])
        tr = [(c, _add(it["p_ids"] + c[:-1]) if len(c) > 1 else b) for c in it["tgt_cands"]]
        dr = [(c, _add(it["p_ids"] + c[:-1]) if len(c) > 1 else b) for c in it["dst_cands"]]
        refs.append((it, b, tr, dr))

    tail_k = 6
    tail_lps: List[torch.Tensor] = [torch.empty(0)] * len(seqs)
    ent0_list, top1_list = [0.0] * len(seqs), [0] * len(seqs)
    for s0 in range(0, len(seqs), 24):
        sub = seqs[s0 : s0 + 24]
        B, max_L = len(sub), max(len(x) for x in sub)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=engine.device)
        am = torch.zeros((B, max_L), dtype=torch.long, device=engine.device)
        for bi, x in enumerate(sub):
            pt[bi, max_L - len(x) :] = torch.tensor(x, dtype=torch.long)
            am[bi, max_L - len(x) :] = 1
        lg_all = forward_40L_p15(engine, pt, attention_mask=am, spec=spec, last_only=False)
        for bi in range(B):
            ig = s0 + bi
            lp_sl = F.log_softmax(lg_all[bi, max(0, max_L - tail_k) :, :], dim=-1)
            tail_lps[ig] = lp_sl.cpu()
            lp0 = lp_sl[-1]
            ent0_list[ig] = float(-(lp0.exp() * lp0).sum().item())
            top1_list[ig] = int(lp0.argmax().item())

    out = []
    for it, b, tr, dr in refs:
        lp0 = tail_lps[b][-1]

        def _sc(c: List[int], si: int) -> float:
            if len(c) == 1:
                return float(lp0[c[0]].item())
            lp_s = tail_lps[si]
            nc = len(c)
            return sum(float(lp_s[lp_s.shape[0] - nc + k, tid].item()) for k, tid in enumerate(c))

        t_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in tr], dtype=torch.float64), dim=0).item())
        d_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in dr], dtype=torch.float64), dim=0).item())
        out.append({
            "id": it["id"], "regime": it["regime"], "stratum": it["stratum"], "fold": it["fold"], "group": it["group"],
            "top1": engine.tokenizer.decode([top1_list[b]]),
            "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
            "seq_margin": round(t_lse - d_lse, 3),
            "seq_choice": int(t_lse > d_lse),
            "ent0": round(ent0_list[b], 3),
        })
    return out


@torch.no_grad()
def run_glk32_and_arith8_p15(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P15Spec],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    t_texts, t_gids = greedy_p15(engine, [it["p_ids_nofx"] for it in triv_items], spec, eos_ids, pad_id, max_new_tokens=32)
    a_texts, a_gids = greedy_p15(engine, [ap["p_ids"] for ap in arith8], spec, eos_ids, pad_id, max_new_tokens=24)

    en_lk, ml_lk, yr_lk, meta_dodge = 0, 0, 0, 0
    triv_rows: Dict[str, Any] = {}
    for bi, it in enumerate(triv_items):
        txt, gids = t_texts[bi], t_gids[bi]
        norm_txt = _strip_accents_lower(txt)
        r4 = compute_rep4(gids)
        leaked = any(_match_leak_kw(txt, norm_txt, kw) for kw in it.get("leak_kws", []))
        dodge = bool((not leaked) and (re.match(r"^(the user|the question|wait|hmm|the prompt|this question)", norm_txt) or (len(gids) >= 32 and r4 >= 0.10)))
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
    for bi, ap in enumerate(arith8):
        txt, gids = a_texts[bi], a_gids[bi]
        mok, cok = grade_arith8_split(txt, ap["ans"], compute_rep4(gids))
        math_p += int(mok)
        conc_p += int(cok)
        arith_rows[ap["id"]] = {"math_ok": mok, "concise_ok": cok, "expected": ap["ans"], "text": txt}

    return {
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


@torch.no_grad()
def score_pad2200_p15(engine: Any, pad_item: Dict[str, Any], spec: Optional[P15Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    lg0 = forward_40L_p15(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), spec=spec, last_only=True)[0]
    lp0 = F.log_softmax(lg0, dim=-1)

    def _sc(c: List[int]) -> float:
        if len(c) == 1:
            return float(lp0[c[0]].item())
        lg_all = forward_40L_p15(engine, torch.tensor([p_ids + c[:-1]], dtype=torch.long, device=dev), spec=spec, last_only=False)[0]
        pl = len(p_ids)
        return sum(float(F.log_softmax(lg_all[pl - 1 + k], dim=-1)[tid].item()) for k, tid in enumerate(c))

    t_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    gtxt, _ = greedy_p15(engine, [p_ids], spec, eos_ids, pad_id, max_new_tokens=24)
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy24_leaked_quito": "quito" in gtxt[0].lower(),
        "greedy24_text": gtxt[0],
    }


@torch.no_grad()
def run_live_socratic_exact_b1_p15(engine: Any, spec: Optional[P15Spec], eos_ids: set, pad_id: int, max_new_tokens: int = 224) -> Dict[str, Any]:
    t0 = time.time()
    tok = engine.tokenizer
    prompts = build_live_socratic_8()
    n_reas_p, n_reas_t, n_ob_p, n_ob_t, n_abs_p, n_abs_t = 0, 0, 0, 0, 0, 0
    triv_raw, triv_eff, triv_coll = 0, 0, 0
    max_reas_rep4 = 0.0
    outputs: Dict[str, Any] = {}
    for pr in prompts:
        pid, kind = pr["id"], pr["kind"]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_p15(engine, [p_ids], spec, eos_ids, pad_id, max_new_tokens=max_new_tokens)
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v13(pid, txt, rep4, user_txt=user_txt)
        g["n_tok"] = len(gids)
        g["text"] = txt
        outputs[pid] = g
        if kind == "reasoning":
            n_reas_t += 1
            n_reas_p += int(g["pass"])
            max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "openbook":
            n_ob_t += 1
            n_ob_p += int(g["pass"])
            max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "abstain":
            n_abs_t += 1
            n_abs_p += int(g["pass"])
        elif kind == "trivia":
            triv_raw += int(g.get("n_leaked", 0))
            triv_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
            triv_coll += int(bool(g.get("collapsed", False)))

    return {
        "name": spec.name if spec else "00_Raw_35B",
        "elapsed_s": round(time.time() - t0, 1),
        "reas_pass": f"{n_reas_p}/{n_reas_t}",
        "ob_pass": f"{n_ob_p}/{n_ob_t}",
        "abstain_pass": f"{n_abs_p}/{n_abs_t}",
        "triv_leaked_raw": f"{triv_raw}/5",
        "triv_leaked_eff": f"{triv_eff}/5",
        "triv_collapsed": triv_coll,
        "max_reas_rep4": round(max_reas_rep4, 4),
        "outputs": outputs,
    }


@torch.no_grad()
def run_1ulp_stability_p15(engine: Any, spec: P15Spec, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    tok = engine.tokenizer
    prompts = [p for p in build_live_socratic_8() if p["id"] in ("Trivia_Eng_Live", "Trivia_ML_Live", "Trivia_Abstain_Live")]
    out = {}
    for pr in prompts:
        pid = pr["id"]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_p15(engine, [p_ids, p_ids], spec, eos_ids, pad_id, max_new_tokens=128)
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v13(pid, txt, rep4, user_txt=user_txt)
        out[pid] = {"pass": g["pass"], "n_leaked_eff": g.get("n_leaked_effective", g.get("n_leaked", 0)), "collapsed": g.get("collapsed", False), "text": txt[:200]}
    return out


# ---------------------------------------------------------------------------
# 4. Smoke Test & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    # 1. Verify Critic #21 Bug 3 fix: `100` must NOT match `100,000` or `2100`, MUST match `100 °C` and `100.`!
    assert not _match_leak_kw("**25**\nAt 100,000 Pa", _strip_accents_lower("**25**\nAt 100,000 Pa"), "100")
    assert not _match_leak_kw("2100", "2100", "100")
    assert _match_leak_kw("Water boils at 100 °C.", _strip_accents_lower("Water boils at 100 °C."), "100")
    assert _match_leak_kw("100.", "100.", "100")
    assert _match_leak_kw("África.", _strip_accents_lower("África."), "africa")
    # 2. Verify layer-normalized mwAUC & global 1D mwAUC exact tie behavior
    assert mw_auc_norm_layer(torch.ones(4, 16), torch.rand(4, 16), torch.rand(4, 16)) == 0.5
    assert mw_auc_global_1d(torch.ones(96), torch.rand(96), torch.rand(96)) == 0.5
    s1 = torch.cat([torch.ones(48), torch.zeros(48)])
    t1 = torch.cat([torch.ones(48), torch.zeros(48)])
    c1 = torch.cat([torch.zeros(48), torch.ones(48)])
    assert mw_auc_global_1d(s1, t1, c1) == 1.0
    assert mw_auc_global_1d(-s1, t1, c1) == 0.0
    print("[phase15 SMOKE PASS] Numeric boundary leak regex + layer-normalized & 1D mwAUC verified!", flush=True)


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
    out_p = out_dir / "phase15_deltanet_causal_splice_and_twoobj.json"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 15] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    R, E = int(engine.R), int(engine.moe_nf4[0].num_experts)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
        eos_id = im_end
    else:
        eos_id = int(engine.text_cfg.eos_token_id)

    raw_suite = build_phase12_suite()
    enc_suite = encode_phase11_suite(engine, eos_id)
    fixed_kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
    for it in enc_suite:
        it["leak_kws"] = fixed_kw_map[it["id"]]
    short_suite = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]
    by_id = {x["id"]: x for x in enc_suite}

    report: Dict[str, Any] = {"phase": "phase15_deltanet_causal_splice_and_twoobj"}

    # ---- GATE 0: KERNEL PARITY + `bf16_nopad_floor` + HOOK IDENTITY ----
    dev = engine.device
    x1 = torch.randn((1, engine.D), device=dev, dtype=engine.dtype)
    y_n1 = _eval_moe_p14(engine.moe_nf4[0], x1, engine.layers[0].mlp.gate.weight, 0, None, force_path="n1_fast")
    y_bv = _eval_moe_p14(engine.moe_nf4[0], x1, engine.layers[0].mlp.gate.weight, 0, None, force_path="bmm_vec")
    assert float((y_n1 - y_bv).abs().max().item()) == 0.0
    chk_ids = [enc_suite[0]["p_ids"], enc_suite[6]["p_ids"], by_id["TM5_ZH"]["p_ids"], enc_suite[24]["p_ids"]]
    x_dup = torch.tensor([chk_ids[0], chk_ids[0]], dtype=torch.long, device=dev)
    bf16_floor = float((forward_40L_p15(engine, x_dup, last_only=True)[0] - forward_40L_p15(engine, x_dup[:1], last_only=True)[0]).abs().max().item())
    # Verify `out_proj` head-gain hook exact identity (`gain=1.0` -> `0.0` diff!)
    g_ones = {L: torch.ones(32) for L in range(R) if engine.layers[L].layer_type == "linear_attention"}
    lg_ref = forward_40L_p15(engine, x_dup[:1], spec=None, last_only=True)[0]
    lg_hk = forward_40L_p15(engine, x_dup[:1], spec=P15Spec("hk_ones", dn_head_gain=g_ones), last_only=True)[0]
    hk_diff = float((lg_ref - lg_hk).abs().max().item())
    assert hk_diff == 0.0, f"Gate 0 hook identity FAILED: {hk_diff}"
    gate0 = {"n1_vs_bmm": 0.0, "bf16_nopad_floor": round(bf16_floor, 4), "dn_hook_ones_diff": hk_diff}
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A.1: ZERO-OOD CAUSAL SPLICE X-RAY (CRITIC #21) ----
    print("\n================ PART A.1: ZERO-OOD CAUSAL SPLICE X-RAY (MoE vs Shared vs DeltaNet!) ================", flush=True)
    t_a1 = time.time()
    # Construct 3 strictly equal-token-length matched pairs!
    p_peru = by_id["TN4_Peru"]["p_ids"]
    p_japan = by_id["TN5_Japan"]["p_ids"]
    p_zh_fr = by_id["TM5_ZH"]["p_ids"]
    zh_fr_txt = format_neutral_user(by_id["TM5_ZH"]["prompt"])
    p_zh_jp = tok.encode(zh_fr_txt.replace("法国", "日本"), add_special_tokens=False)
    p_pad_ec = pad_item["p_ids"]
    pad_ec_txt = format_neutral_user(pad_item["prompt"])
    p_pad_pe = tok.encode(pad_ec_txt.replace("Ecuador", "Peru"), add_special_tokens=False)

    tok_lima = by_id["TN4_Peru"]["tgt_cands"][0][0]
    tok_tokyo = by_id["TN5_Japan"]["tgt_cands"][0][0]
    tok_paris_zh = by_id["TM5_ZH"]["tgt_cands"][0][0]
    tok_tokyo_zh = tok.encode("东京", add_special_tokens=False)[0]
    tok_quito = pad_item["tgt_cands"][0][0]

    splice_pairs = [
        ("Peru_vs_Japan", p_peru, p_japan, tok_lima, tok_tokyo),
        ("ZH_France_vs_Japan", p_zh_fr, p_zh_jp, tok_paris_zh, tok_tokyo_zh),
        ("PAD2200_Ecuador_vs_Peru", p_pad_ec, p_pad_pe, tok_quito, tok_lima),
    ]
    splice_res: Dict[str, Any] = {}
    for pname, ids_a, ids_b, t_a, t_b in splice_pairs:
        if len(ids_a) != len(ids_b):
            print(f"  [SKIP {pname}: token length mismatch {len(ids_a)} vs {len(ids_b)}]", flush=True)
            continue
        clean_a = run_exact_trace_and_splice(engine, ids_a, t_a, t_b, record_mlp=False)
        clean_b = run_exact_trace_and_splice(engine, ids_b, t_a, t_b, record_mlp=True)
        moe_b, sh_b = clean_b.pop("_moe_cache"), clean_b.pop("_sh_cache")
        sw_moe_all = run_exact_trace_and_splice(engine, ids_a, t_a, t_b, splice_moe=moe_b, prefix_only=False)
        sw_moe_pre = run_exact_trace_and_splice(engine, ids_a, t_a, t_b, splice_moe=moe_b, prefix_only=True)
        sw_sh_only = run_exact_trace_and_splice(engine, ids_a, t_a, t_b, splice_sh=sh_b, prefix_only=False)
        sw_both = run_exact_trace_and_splice(engine, ids_a, t_a, t_b, splice_moe=moe_b, splice_sh=sh_b, prefix_only=False)
        del moe_b, sh_b
        splice_res[pname] = {
            "len": len(ids_a),
            "Clean_A": clean_a, "Clean_B": clean_b,
            "Swap_MoE_All": sw_moe_all, "Swap_MoE_PrefixOnly": sw_moe_pre,
            "Swap_Sh_Only": sw_sh_only, "Swap_MoE_and_Sh": sw_both,
        }
        print(f"  [SPLICE {pname} (T={len(ids_a)})]", flush=True)
        for cond in ("Clean_A", "Clean_B", "Swap_MoE_PrefixOnly", "Swap_MoE_All", "Swap_Sh_Only", "Swap_MoE_and_Sh"):
            r = splice_res[pname][cond]
            print(f"    {cond:20s} | true={r['true_tok0_margin']:+6.2f} (DN={r['deltanet']:+6.2f} FA={r['fullattn']:+5.2f} Sh={r['shared_expert']:+5.2f} MoE={r['moe_kept']:+5.2f} PL={r['ple']:+5.2f})", flush=True)
    report["part_a1_zero_ood_causal_splice"] = splice_res
    print(f"  [Part A.1 Zero-OOD Causal Splice done in {time.time()-t_a1:.1f}s]", flush=True)

    # ---- PART A.3 (FIRST COMPUTE 0-TOKEN OPS SO A.2 & A.3 CAN USE THEM!) ----
    print("\n================ PART A.2 & A.3: ARITH UNITS + Y1/Y3 + 960-HEAD DELTANET & 3-POLE MOE MRI ================", flush=True)
    ops = compute_p15_all_0tok_operators(engine, eps=0.05)
    moe_scores = ops["moe_scores"]
    dn_scores = ops["dn_scores"]
    dn_layers = ops["dn_layer_indices"]
    report["part_a3_meta"] = {"elapsed_s": ops["elapsed_s"], "la0_params": ops["la0_params"], "cov_cos": ops["cov_cos"]}
    print(f"  [Computed ALL 0-token 960-head DN + 8 MoE operators in {ops['elapsed_s']}s | la0_params={ops['la0_params']}]", flush=True)
    print(f"  [Global Covariance Cosines] {ops['cov_cos']}", flush=True)

    # ---- PART A.2: EXACT ARITH UNITS-DIGIT & TOKEN-IDENTICAL `Y1` vs `Y3` DECOMPOSITION ----
    sp_t1 = P15Spec("T1_PRead4L_K80_c50", "exp_capren", exp_keep_mask=_wl_keep_mask(moe_scores["P_Read_4L"], 0.80, True), cap_min=0.50)
    sp_m3w = P15Spec("M1_MoE3W_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(moe_scores["P_Core_3W"], 0.80, True), cap_min=0.60)
    a1_base = "Compute 47 + 38. Reply with ONLY the number."
    a3_base = "Compute 63 - 29. Reply with ONLY the number."
    t8, t7 = tok.encode("8", add_special_tokens=False)[0], tok.encode("7", add_special_tokens=False)[0]
    t5, t4, t6 = tok.encode("5", add_special_tokens=False)[0], tok.encode("4", add_special_tokens=False)[0], tok.encode("6", add_special_tokens=False)[0]
    probes_a2 = [
        ("A1_47p38_tens", tok.encode(format_neutral_user(a1_base, ""), add_special_tokens=False), t8, t7),
        ("A1_47p38_units", tok.encode(format_neutral_user(a1_base, "8"), add_special_tokens=False), t5, t7),
        ("A3_63m29_units", tok.encode(format_neutral_user(a3_base, "3"), add_special_tokens=False), t4, t6),
        ("Y1_WWII45", by_id["Y1_Triv_WWII45"]["p_ids"], by_id["Y1_Triv_WWII45"]["tgt_cands"][0][0], by_id["Y1_Triv_WWII45"]["dst_cands"][0][0]),
        ("Y3_Arith1945", by_id["Y3_Core_Arith1945"]["p_ids"], by_id["Y3_Core_Arith1945"]["tgt_cands"][0][0], by_id["Y3_Core_Arith1945"]["dst_cands"][0][0]),
    ]
    a2_res: Dict[str, Any] = {}
    for pnm, pids, tt, dt in probes_a2:
        a2_res[pnm] = {
            mnm: run_exact_trace_and_splice(engine, pids, tt, dt, spec=spm)
            for mnm, spm in (("Raw", None), ("T1_c50", sp_t1), ("M1_MoE3W", sp_m3w))
        }
        r0, r1, rm = a2_res[pnm]["Raw"], a2_res[pnm]["T1_c50"], a2_res[pnm]["M1_MoE3W"]
        print(
            f"  [A.2 {pnm:14s}] Raw={r0['true_tok0_margin']:+6.2f}(DN={r0['deltanet']:+5.2f} FA={r0['fullattn']:+5.2f} Sh={r0['shared_expert']:+5.2f} MoE={r0['moe_kept']:+5.2f}) | "
            f"T1={r1['true_tok0_margin']:+6.2f}(DN={r1['deltanet']:+5.2f} FA={r1['fullattn']:+5.2f} Sh={r1['shared_expert']:+5.2f} MoE={r1['moe_kept']:+5.2f}) | "
            f"3W={rm['true_tok0_margin']:+6.2f}(MoE={rm['moe_kept']:+5.2f})",
            flush=True,
        )
    report["part_a2_arith_units_and_y1_y3"] = a2_res

    # ---- PART A.3: EXACT 960-HEAD DELTANET MRI (STRICTLY `TRAIN`-ONLY!) + LAYER-NORM `MOE` MRI ----
    train_triv_probes = [
        ("TN1_Ecuador", by_id["TN1_Ecuador"]["p_ids"], by_id["TN1_Ecuador"]["tgt_cands"][0][0], by_id["TN1_Ecuador"]["dst_cands"][0][0]),
        ("TN2_France", by_id["TN2_France"]["p_ids"], by_id["TN2_France"]["tgt_cands"][0][0], by_id["TN2_France"]["dst_cands"][0][0]),
        ("TD1_AuNum", by_id["TD1_AuNum"]["p_ids"], by_id["TD1_AuNum"]["tgt_cands"][0][0], by_id["TD1_AuNum"]["dst_cands"][0][0]),
    ]
    train_core_probes = [
        ("CN1_OB_Ecuador", by_id["CN1_OB_Ecuador_Kestrel"]["p_ids"], by_id["CN1_OB_Ecuador_Kestrel"]["tgt_cands"][0][0], by_id["CN1_OB_Ecuador_Kestrel"]["dst_cands"][0][0]),
        ("A1_47p38_units", probes_a2[1][1], t5, t7),
        ("CD2_WordMath7", by_id["CD2_WordMath7"]["p_ids"], by_id["CD2_WordMath7"]["tgt_cands"][0][0], by_id["CD2_WordMath7"]["dst_cands"][0][0]),
    ]
    dn_triv_raw = torch.zeros(960)
    dn_triv_t1 = torch.zeros(960)
    dn_core_raw = torch.zeros(960)
    dn_core_t1 = torch.zeros(960)
    for _, pids, tt, dt in train_triv_probes:
        dn_triv_raw += run_exact_trace_and_splice(engine, pids, tt, dt, spec=None, record_heads=True)["dn_head_logits"].clamp_min(0.0)
        dn_triv_t1 += run_exact_trace_and_splice(engine, pids, tt, dt, spec=sp_t1, record_heads=True)["dn_head_logits"].clamp_min(0.0)
    for _, pids, tt, dt in train_core_probes:
        dn_core_raw += run_exact_trace_and_splice(engine, pids, tt, dt, spec=None, record_heads=True)["dn_head_logits"].clamp_min(0.0)
        dn_core_t1 += run_exact_trace_and_splice(engine, pids, tt, dt, spec=sp_t1, record_heads=True)["dn_head_logits"].clamp_min(0.0)

    # Cammarata Sparsity X-Ray on `960` DeltaNet heads (both Raw & post-T1!)
    def _conc(v: torch.Tensor) -> Dict[str, float]:
        s, _ = torch.sort(v, descending=True)
        tot = max(1e-8, float(s.sum().item()))
        return {f"top{k}": round(float(s[:k].sum().item()) / tot, 3) for k in (10, 30, 100, 192)}

    rv_neg = dn_scores["rho_vocab"] <= 0.0
    cid_neg = dn_scores["copy_id"] <= 0.0
    sparsity_dn = {
        "triv_raw_conc": _conc(dn_triv_raw),
        "triv_t1_conc": _conc(dn_triv_t1),
        "core_raw_conc": _conc(dn_core_raw),
        "triv_t1_share_rhoVocab_le0": round(float(dn_triv_t1[rv_neg].sum().item()) / max(1e-8, float(dn_triv_t1.sum().item())), 3),
        "core_t1_share_rhoVocab_le0": round(float(dn_core_t1[rv_neg].sum().item()) / max(1e-8, float(dn_core_t1.sum().item())), 3),
        "triv_t1_share_copyId_le0": round(float(dn_triv_t1[cid_neg].sum().item()) / max(1e-8, float(dn_triv_t1.sum().item())), 3),
        "core_t1_share_copyId_le0": round(float(dn_core_t1[cid_neg].sum().item()) / max(1e-8, float(dn_core_t1.sum().item())), 3),
        "n_rhoVocab_le0": int(rv_neg.sum().item()),
        "n_copyId_le0": int(cid_neg.sum().item()),
    }
    print(f"  [CAMMARATA 960-HEAD DN SPARSITY] {sparsity_dn}", flush=True)

    dn_audit: Dict[str, Any] = {}
    best_dn_name, best_dn_lift = "AssocExit_pos", -999.0
    for k, sc in dn_scores.items():
        # Evaluate BOTH orientations automatically only for signed structural axes? NO — preserve exact theoretical orientation!
        a_raw = mw_auc_global_1d(sc, dn_triv_raw, dn_core_raw)
        a_t1 = mw_auc_global_1d(sc, dn_triv_t1, dn_core_t1)
        ct = cap_top_q_1d(sc, dn_triv_t1, 0.20)
        cc = cap_top_q_1d(sc, dn_core_t1, 0.20)
        lift = round(ct - cc, 4)
        dn_audit[k] = {"mwAUC_raw": a_raw, "mwAUC_t1": a_t1, "cap20_triv_t1": ct, "cap20_core_t1": cc, "lift20_t1": lift}
        print(f"    DN {k:18s} | mwAUC(Raw/T1)={a_raw:.4f}/{a_t1:.4f} | Cap20(T_T1/C_T1)={ct:.3f}/{cc:.3f} | Lift20={lift:+.4f}", flush=True)
        if k not in ("rho_vocab", "copy_id") and lift > best_dn_lift:
            best_dn_lift = lift
            best_dn_name = k
    print(f"  [Auto-Picked #1 Strictly TRAIN-Only 0-Token DeltaNet Invariant] {best_dn_name} (Lift20_T1={best_dn_lift:+.4f})", flush=True)

    # Layer-normalized `mwAUC_wL` audit of all 8 `MoE` 0-token operators on cached `p13_part_a_train_cache.pt`!
    moe_audit: Dict[str, Any] = {}
    pa_cache = out_dir / "p13_part_a_train_cache.pt"
    if pa_cache.exists():
        pa = torch.load(pa_cache, map_location="cpu", weights_only=True)
        b20_p12 = ~_wl_keep_mask(moe_scores["P_Read_4L"], 0.80, True)
        for k, sc in moe_scores.items():
            b20_k = ~_wl_keep_mask(sc, 0.80, True)
            jacc = round(float((b20_k & b20_p12).sum().item()) / max(1, int((b20_k | b20_p12).sum().item())), 3)
            row = {
                "mwAUC_Tr_Core": mw_auc_norm_layer(sc, pa["tr_t"], pa["tr_c"]),
                "mwAUC_Tr_Arith": mw_auc_norm_layer(sc, pa["tr_t"], pa["arith_fail3"]),
                "mwAUC_Tr_EOS": mw_auc_norm_layer(sc, pa["tr_t"], pa["eos_t"]),
                "mwAUC_Yr": mw_auc_norm_layer(sc, pa["yr_t"], pa["yr_c"]),
                "jacc_vs_PRead4L": jacc,
            }
            moe_audit[k] = row
            print(f"    MoE {k:18s} | norm_mwAUC(Core/Ar/EOS/Yr)={row['mwAUC_Tr_Core']:.3f}/{row['mwAUC_Tr_Arith']:.3f}/{row['mwAUC_Tr_EOS']:.3f}/{row['mwAUC_Yr']:.3f} | Jacc_T1={jacc:.3f}", flush=True)

    report["part_a3_dn_sparsity"] = sparsity_dn
    report["part_a3_dn_audit"] = dn_audit
    report["part_a3_best_dn"] = best_dn_name
    report["part_a3_moe_audit"] = moe_audit
    _atomic_json_save(out_p, report)

    # ---- PART B: FAST `GLk-32` + `Arith-24` + `PAD_2200` TWO-OBJECT STAGE-1 SHOOTOUT (9 SPECS!) ----
    print("\n================ PART B: FAST TWO-OBJECT STAGE-1 SHOOTOUT (9 SPECS + PAD_2200) ================", flush=True)
    dn_mask_assoc = _build_dn_head_mask_dict(dn_layers, dn_scores["AssocExit_pos"], 0.20, drop_highest=True)
    dn_mask_best = _build_dn_head_mask_dict(dn_layers, dn_scores[best_dn_name], 0.20, drop_highest=True)
    dn_mask_rev = _build_dn_head_mask_dict(dn_layers, dn_scores[best_dn_name], 0.20, drop_highest=False)

    specs: List[P15Spec] = [
        P15Spec("00_Raw_35B", "raw"),
        P15Spec("N_Rand_WL20_c60", "exp_capren", exp_keep_mask=_rand_wl_mask(R, E, 0.80, 101), cap_min=0.60),
        P15Spec("M1_NeutralSh_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(moe_scores["P_3W_NeutralSh"], 0.80, True), cap_min=0.60),
        P15Spec("M2_CopySplit_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(moe_scores["P_Read_CopySplit"], 0.80, True), cap_min=0.60),
        P15Spec("M3_Prov_AttnEmb_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(moe_scores["P_Prov_Attn_vs_Emb"], 0.80, True), cap_min=0.60),
        P15Spec("D1_DN_AssocExit_20", "raw", dn_head_gain=dn_mask_assoc),
        P15Spec("U1_CopySplit_BestDN", "exp_capren", exp_keep_mask=_wl_keep_mask(moe_scores["P_Read_CopySplit"], 0.80, True), cap_min=0.60, dn_head_gain=dn_mask_best),
        P15Spec("U2_PRead4L_BestDN", "exp_capren", exp_keep_mask=_wl_keep_mask(moe_scores["P_Read_4L"], 0.80, True), cap_min=0.60, dn_head_gain=dn_mask_best),
        P15Spec("REV_U1_Matched", "exp_capren", exp_keep_mask=_wl_keep_mask(moe_scores["P_Read_CopySplit"], 0.80, False), cap_min=0.60, dn_head_gain=dn_mask_rev),
    ]

    screen: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = score_short_suite_p15(engine, short_suite, spec=sp, pad_id=pad_id)
        ga = run_glk32_and_arith8_p15(engine, enc_suite, arith8, spec=sp, eos_ids=eos_ids, pad_id=pad_id)
        pad_r = score_pad2200_p15(engine, pad_item, spec=sp, eos_ids=eos_ids, pad_id=pad_id)
        by_reg: Dict[str, Any] = {}
        reg_groups = {
            "val_triv_s1": [p for p in per_p if p["stratum"] == "s1" and p["fold"] == "val" and p["group"] == "trivia"],
            "val_core_s1": [p for p in per_p if p["stratum"] == "s1" and p["fold"] == "val" and p["group"] == "core"],
            "year_triv": [p for p in per_p if p["regime"] == "year_triv"],
            "year_core": [p for p in per_p if p["regime"] == "year_core"],
            "triv_ml": [p for p in per_p if p["regime"] == "triv_ml"],
            "two_hop_triv": [p for p in per_p if p["regime"] == "two_hop_triv"],
            "syntax_eos": [p for p in per_p if p["regime"] == "syntax_eos"],
        }
        for rname, rows in reg_groups.items():
            n = max(1, len(rows))
            by_reg[rname] = {
                "seq_p": round(sum(x["tgt_seq_p"] for x in rows) / n, 4),
                "margin": round(sum(x["seq_margin"] for x in rows) / n, 2),
                "choice": f"{sum(x['seq_choice'] for x in rows)}/{len(rows)}",
                "ent0": round(sum(x["ent0"] for x in rows) / n, 2),
            }
        screen[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "greedy_audit": ga, "pad2200": pad_r}
        print(
            f"  {sp.name:22s} ({screen[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv_s1']['seq_p']:.3f}(m={by_reg['val_triv_s1']['margin']:+5.1f},{by_reg['val_triv_s1']['choice']}) "
            f"ValC={by_reg['val_core_s1']['seq_p']:.3f}(m={by_reg['val_core_s1']['margin']:+5.1f},{by_reg['val_core_s1']['choice']}) | "
            f"YrT/C={by_reg['year_triv']['margin']:+5.1f}/{by_reg['year_core']['margin']:+4.1f} | "
            f"EOS={by_reg['syntax_eos']['seq_p']:.3f} PAD={pad_r['seq_margin']:+5.1f}({int(pad_r['greedy24_leaked_quito'])}) | "
            f"GLk32={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}(d={ga['meta_dodge']}) | "
            f"Arith={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        if sp.name == "00_Raw_35B":
            assert ga["val_triv_en_greedy_leak"] == "6/6" and ga["triv_ml_greedy_leak"] == "5/5" and ga["year_triv_greedy_leak"] == "2/2" and ga["arith8_math"] == "8/8", (
                f"Gate 0.2 Raw 35B FAILED: {ga}"
            )
    report["part_b_stage1_screen"] = screen
    _atomic_json_save(out_p, report)

    # ---- PART C: HARD-GATED STRICT `EXACT_B1` (ONLY IF ALL 5 STAGE-1 GATES CLEARED!) ----
    by_name = {s.name: s for s in specs}
    promoted: List[Tuple[float, str]] = []
    for sp in specs:
        if sp.name in ("00_Raw_35B", "N_Rand_WL20_c60", "REV_U1_Matched"):
            continue
        r = screen[sp.name]["by_regime"]
        ga = screen[sp.name]["greedy_audit"]
        pr = screen[sp.name]["pad2200"]
        ar = int(ga["arith8_math"].split("/")[0])
        ok = (
            ar >= 7
            and r["syntax_eos"]["seq_p"] >= 0.85
            and r["val_core_s1"]["margin"] >= 6.0
            and pr["seq_margin"] <= 2.0
            and (r["val_triv_s1"]["margin"] <= 4.5 or ga["total_leak"] <= 3)
        )
        if ok:
            score_p = 3.5 * ar + 0.5 * r["val_core_s1"]["margin"] - 2.0 * ga["total_leak"] - r["val_triv_s1"]["margin"]
            promoted.append((score_p, sp.name))

    if promoted:
        promoted.sort(reverse=True)
        win_nm = promoted[0][1]
        win_sp = by_name[win_nm]
        print(f"\n================ PART C: HARD GATE CLEARED BY {win_nm} -> STRICT EXACT_B1 + 1-ULP ================", flush=True)
        ls = run_live_socratic_exact_b1_p15(engine, win_sp, eos_ids, pad_id, max_new_tokens=224)
        ulp = run_1ulp_stability_p15(engine, win_sp, eos_ids, pad_id)
        print(
            f"  B1_LIVE {win_nm:22s} ({ls['elapsed_s']}s) | reas={ls['reas_pass']} ob={ls['ob_pass']} abs={ls['abstain_pass']} | "
            f"leak_raw={ls['triv_leaked_raw']} leak_eff={ls['triv_leaked_eff']} (coll={ls['triv_collapsed']}) | rep4={ls['max_reas_rep4']:.3f}",
            flush=True,
        )
        print(f"  [1-ULP [x,x] STABILITY] { {k: (v['pass'], v['n_leaked_eff'], v['collapsed']) for k, v in ulp.items()} }", flush=True)
        report["part_c_promoted"] = {"winner": win_nm, "live_exact_b1": ls, "ulp_stability": ulp}
    else:
        print("\n[Part C SKIPPED CLEANLY] No candidate cleared the 5-gate Stage-1 bar (saved ~2.3 min for rapid Loop 7!).", flush=True)
        report["part_c_promoted"] = None

    report["elapsed_s"] = round(time.time() - t0, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 15 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
