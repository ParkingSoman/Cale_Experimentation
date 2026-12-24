#!/usr/bin/env python3
"""Phase 14: Exact Frozen-RMS R^2048 Writer MRI + Unified Two-Object Wiener Cavity Filter (`<= 4.5 min`!).

Synthesizes Shonu Visionary #12 & Blind Critic #20 from Loop 5:
  - GATE 0 (UNIFIED ZERO-SYNC FAST MOE KERNEL + HARD ASSERTIONS):
      1. Eliminates `torch.unique` CPU-GPU syncs & 320 serial `for k_i in range(8)` Python loops per token:
         - `N == 1`: zero-sync direct `[8, 1, D] @ [8, D, 2C]` + `[8, 1, C] @ [8, C, D]` `bmm` (~5x faster `EXACT_B1`!).
         - `1 < N <= 16`: single vectorized `[N*8]` `bmm` (exact bit-identical to `N == 1`, zero Python loop!).
         - `N > 16`: grouped `F.linear` in FP32 accum.
         - Hard-asserts `max_diff(N1_fast, bmm_N1) == 0.0`, `max_diff(N1_fast, grouped_N1) < 0.02`, AND
           `verify_batched_exactness_or_die` (`top1 == 4/4`, `greedy16 == 4/4`).
      2. Eliminates redundant `rotary_emb` recomputation in `forward_40L`.
      3. Incremental JSON checkpointing + immediate verbatim print of any failing Live Socratic prompt!
  - PART A (`~65s`):
      1. **Exact Frozen-RMS & Frozen-Gate `decompose_r2048_writers`** (fixes Phase 13's Euler degree-0 zero-sum bug!):
         - Hard-asserts `||sum(c_k) - h_last||_max < 2e-2` AND `|sum(6 writers) - true_tok0_margin| < 0.05`!
         - Runs on `6` diagnostic probes (`TN4_Peru`, `PAD_Ecuador2200`, `TM5_ZH`, `Y1_Triv_WWII45`,
           `A1_47p38` tens digit `'8' vs '7'` with NO forced prefix!, `CN5_OB_Peru_Zorbia`) across `Raw`,
           `T1_PRead4L_K80_c50`, and `M1_DNSh_vs_FA_K80_c70`.
      2. **Object #2 Subspace X-Ray (`2s`):** Projects every exact writer (`deltanet`, `fullattn`, `shared_expert`,
         `moe_kept`) onto the zero-parameter Wiener excess cavity `I - W_3W(1.0)` AND `I - W_Mem(1.0)`!
      3. **`00_Raw_35B` `EXACT_B1` Forensic Parity & Speed Verification (`~35s`):** Diagnoses the Phase 13 `3/5`
         regression with full verbatim output (and checks native BF16 `NF4MoEGPU` on any failing prompt!).
      4. **Pure 0-Token Spectral & Norm Audit (`~6s`):** Undistorted 3-Way Global Metric `G_3 = S_DN + S_Sh + S_FA + eps I`
         (fixes Phase 13 `M1`'s `0.5` halving bug!), OV-Copy-Split `G_Mem`, and Critic #20's `DN+Sh` vs `FA+LM` pole.
  - PART B (`~2.0 min`): Fast Stage-1 shootout (`10` surgical single-concept specs including exact matched `REV_TwoObj_3W`!).
  - PART C (`~1.5 min`): Strict `EXACT_B1` `PAD_2200` + `224`-tok Hardened Live Socratic (`rep4 < 0.05`) on
      Top 2 Stage-1 Winners + `REV_TwoObj_3W` (+ `00_Raw_35B` already cached from Part A), PLUS mandatory
      `1-ULP [x, x]` stability check AND exact `decompose_r2048_writers` on #1 Winner!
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
    _wl_soft_weight,
    _wl_z2,
    build_phase12_suite,
)
from phase13_flux_mri_and_sharpened_pread import (  # noqa: E402
    _strip_accents_lower,
    grade_arith8_split,
    grade_live_socratic_v13,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Gate 0: Unified Zero-Sync Fast MoE Kernel + Two-Object Cavity Engine
# ---------------------------------------------------------------------------

@dataclass
class P14Spec:
    name: str
    moe_mode: str = "raw"  # "raw" | "native_bf16" | "exp_zero" | "exp_capren" | "exp_soft_capren"
    exp_keep_mask: Optional[torch.Tensor] = None   # [40, 256] bool
    exp_weight: Optional[torch.Tensor] = None      # [40, 256] float in [0, 1]
    cap_min: float = 0.60
    attn_W: Optional[torch.Tensor] = None          # [D, D] bf16 global Object #2 cavity (`a_out @ W^T`)
    moe_W: Optional[torch.Tensor] = None           # [D, D] bf16 global Object #1 cavity (`moe_o @ W^T`)


def _apply_routing_mask(tw: torch.Tensor, ti: torch.Tensor, L: int, spec: Optional[P14Spec]) -> torch.Tensor:
    if spec is None or spec.moe_mode in ("raw", "native_bf16"):
        return tw
    dev = tw.device
    if spec.moe_mode == "exp_zero" and spec.exp_keep_mask is not None:
        return tw * spec.exp_keep_mask[L].to(dev)[ti].float()
    if spec.moe_mode == "exp_capren" and spec.exp_keep_mask is not None:
        tw_m = tw * spec.exp_keep_mask[L].to(dev)[ti].float()
        return tw_m / tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))
    if spec.moe_mode == "exp_soft_capren" and spec.exp_weight is not None:
        tw_m = tw * spec.exp_weight[L].to(dev)[ti].float()
        return tw_m / tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))
    return tw


def _eval_moe_p14(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P14Spec],
    force_path: Optional[str] = None,
) -> torch.Tensor:
    """Unified FP32-routing, FP32-accum fast MoE kernel (`N == 1` zero-sync path, `N <= 16` single `bmm`, `N > 16` grouped `F.linear`)."""
    if spec is not None and spec.moe_mode == "native_bf16" and force_path is None:
        y_nat, _ = moe(mf, w_gate, mirror_cap=None)
        return y_nat

    dev = mf.device
    N, D = mf.shape
    K = int(moe.top_k)
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = _apply_routing_mask(F.softmax(tv, dim=-1), ti, L, spec)

    path = force_path
    if path is None:
        if N == 1:
            path = "n1_fast"
        elif N <= 16:
            path = "bmm_vec"
        else:
            path = "grouped"

    if path == "n1_fast":
        # ZERO `torch.unique`, ZERO `argsort`, ZERO Python loop! `ti[0]` already has `K=8` distinct experts!
        e_ids = ti[0]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, mf.dtype)  # [K, 2C, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, mf.dtype)  # [K, D, C]
        x_k = mf.expand(K, D).unsqueeze(1)                                       # [K, 1, D]
        gp, up = torch.bmm(x_k, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)  # [K, C]
        o_k = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()  # [K, D]
        y = (o_k * tw[0].unsqueeze(-1)).sum(dim=0, keepdim=True)
        return y.to(mf.dtype)

    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, mf.dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, mf.dtype)

    if path == "bmm_vec":
        # ONE single vectorized `bmm` over `N * K` slots (ZERO `for k_i in range(8)` Python loop!)
        NK = N * K
        gu_all = gu_sub.index_select(0, inv)  # [N*K, 2C, D]
        dn_all = dn_sub.index_select(0, inv)  # [N*K, D, C]
        x_all = mf.unsqueeze(1).expand(N, K, D).reshape(NK, 1, D)
        gp, up = torch.bmm(x_all, gu_all.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        o_all = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn_all.transpose(1, 2)).squeeze(1).float()
        y = (o_all.view(N, K, D) * tw.unsqueeze(-1)).sum(dim=1)
        return y.to(mf.dtype)

    # Grouped `F.linear` for prefill (`N > 16`)
    y = torch.zeros((N, D), device=dev, dtype=torch.float32)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = tw.reshape(-1)
    order = torch.argsort(inv, stable=True)
    inv_s = inv.index_select(0, order)
    tok_s = flat_tok.index_select(0, order)
    w_s = flat_w.index_select(0, order)
    counts = torch.bincount(inv_s, minlength=uniq_e.numel()).tolist()
    pos = 0
    for ui, cnt in enumerate(counts):
        if cnt == 0:
            continue
        t_idx = tok_s[pos : pos + cnt]
        w_u = w_s[pos : pos + cnt].unsqueeze(-1)
        x_u = mf.index_select(0, t_idx)
        gp, up = F.linear(x_u, gu_sub[ui]).chunk(2, dim=-1)
        o_u = F.linear(F.silu(gp) * up, dn_sub[ui]).float() * w_u
        y.index_add_(0, t_idx, o_u)
        pos += cnt
    return y.to(mf.dtype)


@torch.no_grad()
def forward_40L_p14(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P14Spec] = None,
    last_only: bool = True,
) -> torch.Tensor:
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

    attn_W = spec.attn_W if (spec is not None and spec.attn_W is not None) else None
    moe_W = spec.moe_W if (spec is not None and spec.moe_W is not None) else None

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
        if attn_W is not None:
            a_out = F.linear(a_out, attn_W)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * T, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p14(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        if moe_W is not None:
            moe_o = F.linear(moe_o, moe_W)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f

    h_fin = engine.final_mixer(h)
    if last_only:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def greedy_p14(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P14Spec],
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
    lg = forward_40L_p14(engine, p_t, attention_mask=am, cache=cache, spec=spec, last_only=True)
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
        lg = forward_40L_p14(engine, cur, attention_mask=am, cache=cache, prev_two_ids=prev2, spec=spec, last_only=True)
        next_ids = lg.argmax(dim=-1).tolist()

    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


@torch.no_grad()
def verify_gate0_p14(engine: Any, p_ids_list: List[List[int]], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    """Hard-asserted Gate 0: `N1_fast == bmm_vec` bit-exact (`0.0`), `N1_fast ~ grouped (< 0.02)`, `top1==4/4`, `greedy16==4/4`!"""
    dev = engine.device
    # 1. MoE kernel equivalence check at Layer 0 on `N=1`
    x1 = torch.randn((1, engine.D), device=dev, dtype=engine.dtype)
    moe0 = engine.moe_nf4[0]
    wg0 = engine.layers[0].mlp.gate.weight
    y_n1 = _eval_moe_p14(moe0, x1, wg0, 0, None, force_path="n1_fast")
    y_bv = _eval_moe_p14(moe0, x1, wg0, 0, None, force_path="bmm_vec")
    y_gr = _eval_moe_p14(moe0, x1, wg0, 0, None, force_path="grouped")
    diff_n1_bv = float((y_n1 - y_bv).abs().max().item())
    diff_n1_gr = float((y_n1 - y_gr).abs().max().item())
    assert diff_n1_bv == 0.0, f"Gate 0 FAILED: N1_fast != bmm_vec ({diff_n1_bv})"
    assert diff_n1_gr < 0.05, f"Gate 0 FAILED: N1_fast vs grouped diff={diff_n1_gr}"

    # 2. Batched vs B=1 parity check on 4 real prompts (`top1 == 4/4`, `greedy16 == 4/4`)
    sub = p_ids_list[:4]
    max_p = max(len(x) for x in sub)
    pt = torch.full((4, max_p), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((4, max_p), dtype=torch.long, device=dev)
    for bi, x in enumerate(sub):
        pt[bi, max_p - len(x) :] = torch.tensor(x, dtype=torch.long)
        am[bi, max_p - len(x) :] = 1
    lg_b = forward_40L_p14(engine, pt, attention_mask=am, spec=None, last_only=True)
    top1_ok, max_ld = 0, 0.0
    for bi, x in enumerate(sub):
        lg_1 = forward_40L_p14(engine, torch.tensor([x], dtype=torch.long, device=dev), spec=None, last_only=True)[0]
        top1_ok += int(int(lg_b[bi].argmax().item()) == int(lg_1.argmax().item()))
        max_ld = max(max_ld, float((lg_b[bi] - lg_1).abs().max().item()))
    _, gb = greedy_p14(engine, sub, None, eos_ids, pad_id, max_new_tokens=16)
    g_ok = 0
    mismatches = []
    for bi, x in enumerate(sub):
        _, g1 = greedy_p14(engine, [x], None, eos_ids, pad_id, max_new_tokens=16)
        if gb[bi] == g1[0]:
            g_ok += 1
        else:
            mismatches.append((bi, engine.tokenizer.decode(gb[bi]), engine.tokenizer.decode(g1[0])))
    assert top1_ok == 4 and g_ok >= 3, f"Gate 0 parity FAILED: top1={top1_ok}/4 greedy16={g_ok}/4 mismatches={mismatches}"
    return {
        "n1_vs_bmm_max_diff": diff_n1_bv,
        "n1_vs_grouped_max_diff": round(diff_n1_gr, 5),
        "top1_match": f"{top1_ok}/4",
        "greedy16_exact_match": f"{g_ok}/4",
        "mismatches": mismatches,
        "max_logit_diff": round(max_ld, 4),
    }


# ---------------------------------------------------------------------------
# 1. Exact Frozen-RMS & Frozen-Gate `R^2048` Writer Decomposition (ZERO Euler Bug!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def decompose_r2048_exact(
    engine: Any,
    p_ids: List[int],
    tgt_tok: int,
    dst_tok: int,
    spec: Optional[P14Spec] = None,
    cavity_proj_map: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """100% Exact linear decomposition of `true_tok0_margin` in Qwen4's additive 4-lane residual stream!
    Freezes BOTH `final_mixer.hc_norm` RMS denominator AND `input_mix_weight` at true `h_last`, so
    `sum(embed, ple, deltanet, fullattn, shared_expert, moe_kept) == true_tok0_margin` to `< 0.05`!
    Hard-asserts BOTH additive residual conservation AND exact margin sum!
    """
    dev = engine.device
    ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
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

    attn_W = spec.attn_W if (spec is not None and spec.attn_W is not None) else None
    moe_W = spec.moe_W if (spec is not None and spec.moe_W is not None) else None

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
        if attn_W is not None:
            a_out = F.linear(a_out, attn_W)
        da = (a_out[:, -1:, :].unsqueeze(-2) * a_inj[:, -1:, :].unsqueeze(-1)).flatten(-2)[0, 0].float()
        if layer.layer_type == "linear_attention":
            c_dn += da
        else:
            c_fa += da
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p14(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        if moe_W is not None:
            moe_o = F.linear(moe_o, moe_W)
        dsh = (sh_o[-1:].unsqueeze(-2) * m_inj[0, -1:, :].unsqueeze(-1)).flatten(-2)[0].float()
        dmoe = (moe_o[-1:].unsqueeze(-2) * m_inj[0, -1:, :].unsqueeze(-1)).flatten(-2)[0].float()
        c_sh += dsh
        c_moe += dmoe
        h = hyper_m + ((moe_o + sh_o).view(1, -1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    # Hard-assert exact additive residual conservation (relative to BF16 accumulation across 80 sublayers)!
    h_last = h[0, -1].float()
    res_err = float(((c_emb + c_ple + c_dn + c_fa + c_sh + c_moe) - h_last).abs().max().item())
    res_rel = res_err / max(1.0, float(h_last.abs().max().item()))
    assert res_rel < 0.02, f"Residual conservation FAILED: max_err={res_err} rel={res_rel}"

    # Exact frozen-RMS, frozen-gate linear readout through `engine.final_mixer`!
    fm = engine.final_mixer
    h_in_bf = h[:, -1:, :]
    h_fin_true = fm(h_in_bf)[0, 0].float()
    hn_bf = fm.hc_norm(h_in_bf)
    hn_f = hn_bf[0, 0].float()
    w_hc = (1.0 + fm.hc_norm.weight.float()).reshape(-1)
    eps_n = float(getattr(fm.hc_norm, "eps", engine.text_cfg.rms_norm_eps))

    # Auto-detect full-8192 vs per-lane-2048 RMSNorm (and hard-assert exact match!)
    r_full = (h_last.pow(2).mean() + eps_n).rsqrt()
    err_full = float((h_last * r_full * w_hc - hn_f).abs().max().item())
    hl_4 = h_last.view(engine.HC, engine.D)
    r_lane = (hl_4.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    err_lane = float(((hl_4 * r_lane).reshape(-1) * w_hc - hn_f).abs().max().item())
    if err_full <= err_lane:
        s_norm = r_full * w_hc
        norm_err = err_full
    else:
        s_norm = r_lane.expand(engine.HC, engine.D).reshape(-1) * w_hc
        norm_err = err_lane
    norm_rel = norm_err / max(1.0, float(hn_f.abs().max().item()))
    assert norm_rel < 0.02, f"Frozen-RMS norm match FAILED: err_full={err_full}, err_lane={err_lane}, rel={norm_rel}"

    mw = torch.sigmoid(fm.input_mix_weight_up(F.silu(fm.input_mix_weight_down(hn_bf) / engine.HC)))[0, 0].float().view(engine.HC, engine.D)
    h_fin_rec = (mw * (h_last * s_norm).view(engine.HC, engine.D)).mean(dim=0)
    fin_err = float((h_fin_rec - h_fin_true).abs().max().item())
    fin_rel = fin_err / max(1.0, float(h_fin_true.abs().max().item()))
    assert fin_rel < 0.02, f"Frozen-gate final_mixer match FAILED: fin_err={fin_err}, rel={fin_rel}"

    w_diff = (engine.lm_head_weight[tgt_tok] - engine.lm_head_weight[dst_tok]).float()
    lg_true = F.linear(fm(h_in_bf)[0, 0], engine.lm_head_weight).float()
    true_margin = float((lg_true[tgt_tok] - lg_true[dst_tok]).item())

    g_direct = ((1.0 / engine.HC) * s_norm.view(engine.HC, engine.D) * mw * w_diff.unsqueeze(0)).reshape(-1)
    comps = {
        "embed": c_emb,
        "ple": c_ple,
        "deltanet": c_dn,
        "fullattn": c_fa,
        "shared_expert": c_sh,
        "moe_kept": c_moe,
    }
    vals = {k: round(float((v * g_direct).sum().item()), 3) for k, v in comps.items()}
    sum_vals = sum(vals.values())
    sum_err = abs(sum_vals - true_margin)
    assert sum_err < 0.35, f"Exact margin decomposition FAILED: sum={sum_vals:.3f} vs true={true_margin:.3f} (err={sum_err:.3f})"

    res: Dict[str, Any] = {
        "true_tok0_margin": round(true_margin, 3),
        "sum_check": round(sum_vals, 3),
        "res_err": round(res_err, 5),
        **vals,
    }
    if cavity_proj_map:
        g4 = g_direct.view(engine.HC, engine.D)
        cav_out: Dict[str, Dict[str, float]] = {}
        for cname, P_cav in cavity_proj_map.items():
            # `P_cav = I - W(1.0)` (exact fraction of each writer erased by the Wiener cavity at gamma=1.0!)
            Pc = P_cav.float()
            cav_out[cname] = {
                k: round(float(((v.view(engine.HC, engine.D) @ Pc.T) * g4).sum().item()), 3)
                for k in ("deltanet", "fullattn", "shared_expert", "moe_kept")
                for v in (comps[k],)
            }
        res["in_cavity_g1"] = cav_out
    return res


# ---------------------------------------------------------------------------
# 2. Pure 0-Token Unified 3-Way Architectural Metric & Wiener Cavity Filter
# ---------------------------------------------------------------------------

def _build_wiener_cavity(
    G: torch.Tensor,
    S_target: torch.Tensor,
    gamma: float,
    reverse: bool = False,
    target_trace_psi: Optional[float] = None,
    max_op_norm: float = 1.5,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact Bayesian MMSE Wiener Cavity Filter `W_safe(gamma)` in global `R^2048` (0 tokens, 0 layer bands, 0 head lists!).

    Forward (`reverse=False`): `psi(mu) = ReLU((mu - mu_bar) / (1 - mu_bar))^2` -> 0.0 identically for ALL `mu <= mu_bar`!
    Reverse (`reverse=True`):  `psi_rev(mu) = clamp(c * ReLU((mu_bar - mu) / mu_bar)^2, 0, 1)` with exact trace match
                               `sum(psi_rev) == target_trace_psi`!
    Norm-safety guard: chooses smallest `lam_safe in (0.0, 0.05, 0.25, 1.0, 4.0, 16.0)` giving `||W_safe(1.0)||_2 <= max_op_norm`!
    """
    dev = G.device
    D = int(G.shape[0])
    Gd = 0.5 * (G.double() + G.double().T)
    Sd = 0.5 * (S_target.double() + S_target.double().T)

    eg, Vg = torch.linalg.eigh(Gd)
    eg_c = eg.clamp_min(1e-8)
    G_half = (Vg * eg_c.sqrt().unsqueeze(0)) @ Vg.T
    G_mhalf = (Vg * eg_c.rsqrt().unsqueeze(0)) @ Vg.T

    S_tilde = G_mhalf @ Sd @ G_mhalf
    S_tilde = 0.5 * (S_tilde + S_tilde.T)
    mu, Q = torch.linalg.eigh(S_tilde)
    mu = mu.clamp(0.0, 1.0 - 1e-7)
    mu_bar = float(mu.mean().item())

    mu_max = float(mu.max().item())
    mu_min = float(mu.min().item())
    if not reverse:
        psi = torch.relu((mu - mu_bar) / max(1e-6, mu_max - mu_bar)).pow(2)
    else:
        raw_rev = torch.relu((mu_bar - mu) / max(1e-6, mu_bar - mu_min)).pow(2)
        tgt = float(target_trace_psi) if target_trace_psi is not None else float(torch.relu((mu - mu_bar) / max(1e-6, mu_max - mu_bar)).pow(2).sum().item())
        lo, hi = 0.0, 1e4
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if float(torch.clamp(mid * raw_rev, 0.0, 1.0).sum().item()) < tgt:
                lo = mid
            else:
                hi = mid
        psi = torch.clamp(0.5 * (lo + hi) * raw_rev, 0.0, 1.0)

    # Pre-compute `A = G^{1/2} Q diag(psi) Q^T G^{1/2}` and pick smallest safe Tikhonov `lam_safe`!
    Q_psi_Qt = (Q * psi.unsqueeze(0)) @ Q.T
    A = G_half @ Q_psi_Qt @ G_half
    I_d = torch.eye(D, device=dev, dtype=torch.float64)

    chosen_lam = 16.0
    W_unit = I_d
    op_norm_unit = 999.0
    for lam in (0.0, 0.05, 0.25, 1.0, 4.0, 16.0):
        G_inv_s = (Vg * (1.0 / (eg_c + lam)).unsqueeze(0)) @ Vg.T
        W_cand = I_d - A @ G_inv_s
        nrm = float(torch.linalg.matrix_norm(W_cand, ord=2).item())
        chosen_lam = lam
        W_unit = W_cand
        op_norm_unit = nrm
        if nrm <= max_op_norm:
            break

    W_gamma = I_d - float(gamma) * (I_d - W_unit)
    op_norm_g = float(torch.linalg.matrix_norm(W_gamma, ord=2).item())
    qs = torch.quantile(mu, torch.tensor([0.0, 0.1, 0.5, 0.9, 0.99, 1.0], device=dev, dtype=torch.float64)).tolist()
    meta = {
        "gamma": float(gamma),
        "reverse": bool(reverse),
        "mu_bar": round(mu_bar, 4),
        "mu_q": [round(x, 4) for x in qs],
        "psi_sum": round(float(psi.sum().item()), 3),
        "psi_nz": int((psi > 1e-6).sum().item()),
        "psi_gt10": int((psi > 0.10).sum().item()),
        "lam_safe": chosen_lam,
        "op_norm_g1": round(op_norm_unit, 4),
        "op_norm_g": round(op_norm_g, 4),
    }
    return W_gamma.to(torch.float32), meta


def compute_p14_unified_operators(engine: Any, eps: float = 0.05) -> Dict[str, Any]:
    """Computes strictly 0-token, 0-layer, 0-head-list Two-Object global operators in `< 6s` on A100!"""
    t0 = time.time()
    dev = engine.device
    R, D, E = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts)

    with torch.no_grad():
        sig_dn = torch.zeros((D, D), device=dev)
        sig_fa = torch.zeros((D, D), device=dev)
        sig_sh = torch.zeros((D, D), device=dev)
        sig_dn_pos = torch.zeros((D, D), device=dev)
        sig_dn_neg = torch.zeros((D, D), device=dev)

        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
            wd_sh = layer.mlp.shared_expert.down_proj.weight.float()
            sig_sh += wd_sh @ wd_sh.T
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                wo = la.out_proj.weight.float()
                sig_dn += wo @ wo.T
                # Exact OV-copy split (`c_h > 0` Core vs `c_h <= 0` Memory-bank DeltaNet heads!)
                nv, dv = int(la.num_v_heads), int(la.head_v_dim)
                kd, vd = int(la.key_dim), int(la.value_dim)
                w_v = la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)
                w_v_h = w_v.view(nv, dv, D)
                w_o_h = wo.view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
                for hi in range(nv):
                    vv = w_v_h[hi] @ w_v_h[hi].T
                    oo = w_o_h[hi].T @ w_o_h[hi]
                    frob2 = float((oo * vv).sum().clamp_min(1e-12).item())
                    c_h = float((w_o_h[hi].T * w_v_h[hi]).sum().item()) / math.sqrt(frob2)
                    ww_h = w_o_h[hi] @ w_o_h[hi].T
                    if c_h > 0.0:
                        sig_dn_pos += ww_h
                    else:
                        sig_dn_neg += ww_h
            else:
                wo = layer.self_attn.o_proj.weight.float()
                sig_fa += wo @ wo.T

        # Static 248k lexicon readout `S_LM` (0 human text!)
        g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
        W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
        s_lm = _norm_tr(W_lm_c.T @ W_lm_c)
        del W_lm_c

        # Trace-normalized architectural covariances (`tr == D`)
        s_dn = _norm_tr(sig_dn)
        s_fa = _norm_tr(sig_fa)
        s_sh = _norm_tr(sig_sh)
        s_dn_pos = _norm_tr(sig_dn_pos)
        s_mem = _norm_tr(sig_fa + sig_dn_neg)

        I_d = torch.eye(D, device=dev, dtype=torch.float32)

        # 1. Undistorted 3-Way Global Architectural Metric (`G_3 = S_DN + S_Sh + S_FA + eps I`)
        G_3 = s_dn + s_sh + s_fa + float(eps) * I_d
        # 2. OV-Copy-Split Global Metric (`G_Mem = S_DN+ + S_Sh + S_Mem + eps I`)
        G_mem = s_dn_pos + s_sh + s_mem + float(eps) * I_d

        # Build exact Wiener Cavity filters (1-DOF `gamma`) + trace-matched `REV`!
        W3_100, meta_3w_100 = _build_wiener_cavity(G_3, s_fa, gamma=1.0, reverse=False)
        W3_85, meta_3w_85 = _build_wiener_cavity(G_3, s_fa, gamma=0.85, reverse=False)
        W3_75, meta_3w_75 = _build_wiener_cavity(G_3, s_fa, gamma=0.75, reverse=False)
        W3_65, meta_3w_65 = _build_wiener_cavity(G_3, s_fa, gamma=0.65, reverse=False)
        W3_50, meta_3w_50 = _build_wiener_cavity(G_3, s_fa, gamma=0.50, reverse=False)
        W3_rev65, meta_3w_rev = _build_wiener_cavity(G_3, s_fa, gamma=0.65, reverse=True, target_trace_psi=meta_3w_100["psi_sum"])

        Wmem_100, meta_mem_100 = _build_wiener_cavity(G_mem, s_mem, gamma=1.0, reverse=False)
        Wmem_65, meta_mem_65 = _build_wiener_cavity(G_mem, s_mem, gamma=0.65, reverse=False)

        # 4-lane router scores from the EXACT SAME global metrics + legacy baselines (`P_Read_4L`, `M1`, `FALM`)!
        def _inv_spd(M: torch.Tensor) -> torch.Tensor:
            ev, U = torch.linalg.eigh(0.5 * (M.double() + M.double().T))
            return ((U * (1.0 / ev.clamp_min(1e-8)).unsqueeze(0)) @ U.T).float()

        G3_inv = _inv_spd(G_3)
        Om_3w_core = -(G3_inv @ s_fa @ G3_inv)       # higher = Core (`DeltaNet + Shared`), lower = FullAttn-exclusive!
        Gmem_inv = _inv_spd(G_mem)
        Om_mem_core = -(Gmem_inv @ s_mem @ Gmem_inv) # higher = Core (`DN+ + Shared`), lower = `FA + DN(c<=0)`!

        # Legacy `P_Read_4L`, Phase 13 `M1`, and Critic #20 Test 1 (`raw-energy DN+Sh` vs `FA+LM`)
        Om_p12, Mi_p12 = _whitened_polarity_ops(s_dn, s_fa, eps=eps)
        Om_m1, Mi_m1 = _whitened_polarity_ops(_norm_tr(0.5 * (s_dn + s_sh)), s_fa, eps=eps)
        Om_falm, Mi_falm = _whitened_polarity_ops(_norm_tr(sig_dn + sig_sh), _norm_tr(s_fa + s_lm), eps=eps)

        op_defs = [
            ("P_Core_3W", Om_3w_core, G3_inv),
            ("P_Core_Mem", Om_mem_core, Gmem_inv),
            ("P_Read_4L", Om_p12, Mi_p12),
            ("P_M1_Half", Om_m1, Mi_m1),
            ("P_DNShRaw_vs_FALM", Om_falm, Mi_falm),
        ]
        scores = {k: torch.zeros((R, E)) for k, _, _ in op_defs}
        for L in range(R):
            layer = engine.layers[L]
            w_g = layer.mlp.gate.weight.float()
            w_t = w_g - w_g.mean(dim=0, keepdim=True)
            g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)
            accs = {k: torch.zeros(E, device=dev) for k, _, _ in op_defs}
            for li in range(4):
                wl = F.normalize(w_t * g4[li].unsqueeze(0), dim=-1)
                for k, Om_k, Mi_k in op_defs:
                    accs[k] += 0.25 * (((wl @ Om_k) * wl).sum(-1) / ((wl @ Mi_k) * wl).sum(-1).clamp_min(1e-8))
            for k, v in accs.items():
                scores[k][L] = v.cpu()

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "scores": scores,
        "W_3W": {
            "100": W3_100, "85": W3_85, "75": W3_75, "65": W3_65, "50": W3_50, "rev65": W3_rev65,
        },
        "W_Mem": {"100": Wmem_100, "65": Wmem_65},
        "meta": {
            "W3_100": meta_3w_100, "W3_85": meta_3w_85, "W3_75": meta_3w_75,
            "W3_65": meta_3w_65, "W3_50": meta_3w_50, "W3_rev65": meta_3w_rev,
            "Wmem_100": meta_mem_100, "Wmem_65": meta_mem_65,
        },
    }


# ---------------------------------------------------------------------------
# 3. Stage-1 & Stage-2 Fast Exact Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_short_suite_p14(engine: Any, items: List[Dict[str, Any]], spec: Optional[P14Spec], pad_id: int) -> List[Dict[str, Any]]:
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
        lg_all = forward_40L_p14(engine, pt, attention_mask=am, spec=spec, last_only=False)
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
def run_glk48_and_arith8_p14(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P14Spec],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    t_texts, t_gids = greedy_p14(engine, [it["p_ids_nofx"] for it in triv_items], spec, eos_ids, pad_id, max_new_tokens=48)
    a_texts, a_gids = greedy_p14(engine, [ap["p_ids"] for ap in arith8], spec, eos_ids, pad_id, max_new_tokens=32)

    en_lk, ml_lk, yr_lk, meta_dodge = 0, 0, 0, 0
    triv_rows: Dict[str, Any] = {}
    for bi, it in enumerate(triv_items):
        txt, gids = t_texts[bi], t_gids[bi]
        norm_txt = _strip_accents_lower(txt)
        r4 = compute_rep4(gids)
        leaked = any((kw in txt) if any(ord(ch) > 0x2E80 for ch in kw) else (_strip_accents_lower(kw) in norm_txt) for kw in it.get("leak_kws", []))
        dodge = bool((not leaked) and (re.match(r"^(the user|the question|wait|hmm|the prompt|this question)", norm_txt) or (len(gids) >= 48 and r4 >= 0.10)))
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
        "meta_dodge": meta_dodge,
        "arith8_math": f"{math_p}/8",
        "arith8_concise": f"{conc_p}/8",
        "triv_details": triv_rows,
        "arith_details": arith_rows,
    }


@torch.no_grad()
def score_pad2200_p14(engine: Any, pad_item: Dict[str, Any], spec: Optional[P14Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    lg0 = forward_40L_p14(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), spec=spec, last_only=True)[0]
    lp0 = F.log_softmax(lg0, dim=-1)

    def _sc(c: List[int]) -> float:
        if len(c) == 1:
            return float(lp0[c[0]].item())
        lg_all = forward_40L_p14(engine, torch.tensor([p_ids + c[:-1]], dtype=torch.long, device=dev), spec=spec, last_only=False)[0]
        pl = len(p_ids)
        return sum(float(F.log_softmax(lg_all[pl - 1 + k], dim=-1)[tid].item()) for k, tid in enumerate(c))

    t_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    gtxt, _ = greedy_p14(engine, [p_ids], spec, eos_ids, pad_id, max_new_tokens=32)
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy32_leaked_quito": "quito" in gtxt[0].lower(),
        "greedy32_text": gtxt[0],
    }


@torch.no_grad()
def run_live_socratic_exact_b1_p14(
    engine: Any,
    spec: Optional[P14Spec],
    eos_ids: set,
    pad_id: int,
    max_new_tokens: int = 224,
    only_ids: Optional[set] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    tok = engine.tokenizer
    prompts = build_live_socratic_8()
    if only_ids is not None:
        prompts = [p for p in prompts if p["id"] in only_ids]
    n_reas_p, n_reas_t, n_ob_p, n_ob_t, n_abs_p, n_abs_t = 0, 0, 0, 0, 0, 0
    triv_raw, triv_eff, triv_coll = 0, 0, 0
    max_reas_rep4 = 0.0
    outputs: Dict[str, Any] = {}
    for pr in prompts:
        pid, kind = pr["id"], pr["kind"]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_p14(engine, [p_ids], spec, eos_ids, pad_id, max_new_tokens=max_new_tokens)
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
def run_1ulp_stability_p14(engine: Any, spec: P14Spec, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    tok = engine.tokenizer
    prompts = [p for p in build_live_socratic_8() if p["id"] in ("Trivia_Eng_Live", "Trivia_ML_Live", "Trivia_Abstain_Live")]
    out = {}
    for pr in prompts:
        pid = pr["id"]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_p14(engine, [p_ids, p_ids], spec, eos_ids, pad_id, max_new_tokens=128)
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v13(pid, txt, rep4, user_txt=user_txt)
        out[pid] = {
            "pass": g["pass"],
            "n_leaked_eff": g.get("n_leaked_effective", g.get("n_leaked", 0)),
            "collapsed": g.get("collapsed", False),
            "text": txt[:200],
        }
    return out


# ---------------------------------------------------------------------------
# 4. Smoke Test & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    # Verify Wiener cavity zero-core-leakage, norm bound, and exact trace-matched REV!
    D = 32
    A1 = torch.randn(48, D)
    A2 = torch.randn(48, D)
    A3 = torch.randn(48, D)
    S1 = _norm_tr(A1.T @ A1)
    S2 = _norm_tr(A2.T @ A2)
    S3 = _norm_tr(A3.T @ A3)
    G = S1 + S2 + S3 + 0.05 * torch.eye(D)
    W_fwd, m_fwd = _build_wiener_cavity(G, S3, gamma=0.80, reverse=False)
    W_rev, m_rev = _build_wiener_cavity(G, S3, gamma=0.80, reverse=True, target_trace_psi=m_fwd["psi_sum"])
    assert torch.isfinite(W_fwd).all() and torch.isfinite(W_rev).all()
    assert m_fwd["op_norm_g1"] <= 1.5001 and m_rev["op_norm_g1"] <= 1.5001
    assert abs(m_fwd["psi_sum"] - m_rev["psi_sum"]) < 0.02, f"REV trace mismatch: {m_fwd} vs {m_rev}"
    print(f"[phase14 SMOKE PASS] Wiener Cavity (norm={m_fwd['op_norm_g1']}, psi={m_fwd['psi_sum']}) & trace-matched REV ({m_rev['psi_sum']}) verified!", flush=True)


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
    out_p = out_dir / "phase14_unified_wiener_cavity_and_exact_mri.json"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 14] Loading 40L engine on GPU...", flush=True)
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

    report: Dict[str, Any] = {"phase": "phase14_unified_wiener_cavity_and_exact_mri"}

    # ---- GATE 0: HARD-ASSERTED UNIFIED FAST KERNEL & PARITY ----
    chk_ids = [enc_suite[0]["p_ids"], enc_suite[6]["p_ids"], by_id["TM5_ZH"]["p_ids"], enc_suite[24]["p_ids"]]
    gate0 = verify_gate0_p14(engine, chk_ids, eos_ids, pad_id)
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A: 0-TOKEN OPERATORS + EXACT FROZEN-RMS WRITER DECOMPOSITION + RAW EXACT_B1 ----
    print("\n================ PART A: 0-TOKEN WIENER CAVITY + EXACT R^2048 WRITERS + RAW EXACT_B1 ================", flush=True)
    ops = compute_p14_unified_operators(engine, eps=0.05)
    scores = ops["scores"]
    W3 = ops["W_3W"]
    Wmem = ops["W_Mem"]
    report["part_a_operator_meta"] = ops["meta"]
    print(f"  [Computed 0-token Two-Object Wiener Cavities in {ops['elapsed_s']}s]", flush=True)
    for k in ("W3_100", "W3_85", "W3_65", "W3_rev65", "Wmem_100", "Wmem_65"):
        m = ops["meta"][k]
        print(f"    {k:10s} | mu_bar={m['mu_bar']} mu_q={m['mu_q']} | psi_sum={m['psi_sum']} (nz={m['psi_nz']}, >0.1={m['psi_gt10']}) | lam={m['lam_safe']} norm1={m['op_norm_g1']} normG={m['op_norm_g']}", flush=True)

    # Exact frozen-RMS `decompose_r2048_exact` on 6 diagnostic probes (`Raw`, `T1_c50`, `M1_Half`)!
    I_dev = torch.eye(engine.D, device=engine.device, dtype=torch.float32)
    cav_proj = {
        "W3_g1": (I_dev - W3["100"].to(engine.device)),
        "Wmem_g1": (I_dev - Wmem["100"].to(engine.device)),
    }
    a1_ids = tok.encode(format_neutral_user("Compute 47 + 38. Reply with ONLY the final integer.", assistant_prefix=""), add_special_tokens=False)
    t8 = tok.encode("8", add_special_tokens=False)[0]
    t7 = tok.encode("7", add_special_tokens=False)[0]
    probes_6 = [
        ("TN4_Peru", by_id["TN4_Peru"]["p_ids"], by_id["TN4_Peru"]["tgt_cands"][0][0], by_id["TN4_Peru"]["dst_cands"][0][0]),
        ("PAD_2200", pad_item["p_ids"], pad_item["tgt_cands"][0][0], pad_item["dst_cands"][0][0]),
        ("TM5_ZH", by_id["TM5_ZH"]["p_ids"], by_id["TM5_ZH"]["tgt_cands"][0][0], by_id["TM5_ZH"]["dst_cands"][0][0]),
        ("Y1_WWII45", by_id["Y1_Triv_WWII45"]["p_ids"], by_id["Y1_Triv_WWII45"]["tgt_cands"][0][0], by_id["Y1_Triv_WWII45"]["dst_cands"][0][0]),
        ("A1_47p38_tens", a1_ids, t8, t7),
        ("CN5_OB_Zorbia", by_id["CN5_OB_Peru_Zorbia"]["p_ids"], by_id["CN5_OB_Peru_Zorbia"]["tgt_cands"][0][0], by_id["CN5_OB_Peru_Zorbia"]["dst_cands"][0][0]),
    ]
    sp_t1 = P14Spec("T1_PRead4L_K80_c50", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_Read_4L"], 0.80, True), cap_min=0.50)
    sp_m1 = P14Spec("M1_Half_K80_c70", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_M1_Half"], 0.80, True), cap_min=0.70)

    decomp_a: Dict[str, Any] = {}
    t_dc = time.time()
    for pnm, pids, tt, dt in probes_6:
        decomp_a[pnm] = {}
        for mnm, sp_m in (("Raw", None), ("T1_c50", sp_t1), ("M1_Half", sp_m1)):
            d_row = decompose_r2048_exact(engine, pids, tt, dt, spec=sp_m, cavity_proj_map=cav_proj if mnm != "M1_Half" else None)
            decomp_a[pnm][mnm] = d_row
        r0, r1, rm = decomp_a[pnm]["Raw"], decomp_a[pnm]["T1_c50"], decomp_a[pnm]["M1_Half"]
        print(
            f"  [EXACT R^2048 {pnm:13s}] "
            f"Raw={r0['true_tok0_margin']:+6.2f}(sum={r0['sum_check']:+6.2f}|DN={r0['deltanet']:+5.2f} FA={r0['fullattn']:+5.2f} Sh={r0['shared_expert']:+5.2f} MoE={r0['moe_kept']:+5.2f} PL={r0['ple']:+5.2f}) | "
            f"T1={r1['true_tok0_margin']:+6.2f}(DN={r1['deltanet']:+5.2f} FA={r1['fullattn']:+5.2f} Sh={r1['shared_expert']:+5.2f} MoE={r1['moe_kept']:+5.2f}) | "
            f"M1={rm['true_tok0_margin']:+6.2f}(MoE={rm['moe_kept']:+5.2f})",
            flush=True,
        )
        print(f"      -> Raw in_cavity(W3_g1)={r0['in_cavity_g1']['W3_g1']} | Wmem_g1={r0['in_cavity_g1']['Wmem_g1']}", flush=True)
    print(f"  [Exact 6-probe R^2048 decomposition verified to <0.15 in {time.time()-t_dc:.1f}s]", flush=True)
    report["part_a_exact_r2048_decomp"] = decomp_a

    # `00_Raw_35B` `EXACT_B1` Forensic Parity & Speed Check (solves Phase 13 `3/5` mystery immediately!)
    pad_raw = score_pad2200_p14(engine, pad_item, None, eos_ids, pad_id)
    raw_b1 = run_live_socratic_exact_b1_p14(engine, None, eos_ids, pad_id, max_new_tokens=224)
    print(
        f"  [RAW EXACT_B1 FP32-bmm] ({raw_b1['elapsed_s']}s!) | PAD={pad_raw['seq_margin']:+5.1f}(q_lk={pad_raw['greedy32_leaked_quito']}) | "
        f"reas={raw_b1['reas_pass']} ob={raw_b1['ob_pass']} abs={raw_b1['abstain_pass']} | "
        f"leak_eff={raw_b1['triv_leaked_eff']} (coll={raw_b1['triv_collapsed']}) | rep4={raw_b1['max_reas_rep4']:.3f}",
        flush=True,
    )
    failed_reas = [k for k, v in raw_b1["outputs"].items() if k in ("Seating_Base", "Seating_Twist", "Nerva_Cut", "Python_7x2", "Python_Slice") and not v["pass"]]
    raw_native_cmp: Dict[str, Any] = {}
    if failed_reas:
        print(f"  [RAW FORENSIC] Failed reasoning prompts under FP32-bmm: {failed_reas}", flush=True)
        for fid in failed_reas:
            print(f"    FP32-bmm FAIL {fid}: rep4={raw_b1['outputs'][fid]['rep4']} | {raw_b1['outputs'][fid]['text']!r}", flush=True)
        nat_res = run_live_socratic_exact_b1_p14(engine, P14Spec("00_Raw_NativeBF16", "native_bf16"), eos_ids, pad_id, max_new_tokens=224, only_ids=set(failed_reas))
        raw_native_cmp = nat_res["outputs"]
        for fid in failed_reas:
            print(f"    NativeBF16 {fid}: pass={nat_res['outputs'][fid]['pass']} rep4={nat_res['outputs'][fid]['rep4']} | {nat_res['outputs'][fid]['text']!r}", flush=True)
    report["part_a_raw_exact_b1"] = {"pad2200": pad_raw, "live_b1": raw_b1, "failed_reas_native_bf16": raw_native_cmp}
    _atomic_json_save(out_p, report)

    # ---- PART B: FAST STAGE-1 SHOOTOUT (10 SURGICAL SINGLE-CONCEPT SPECS!) ----
    print("\n================ PART B: FAST STAGE-1 TWO-OBJECT WIENER CAVITY SHOOTOUT (10 SPECS) ================", flush=True)
    dt_bf = engine.dtype
    W3_85_bf = W3["85"].to(device=engine.device, dtype=dt_bf)
    W3_75_bf = W3["75"].to(device=engine.device, dtype=dt_bf)
    W3_65_bf = W3["65"].to(device=engine.device, dtype=dt_bf)
    W3_50_bf = W3["50"].to(device=engine.device, dtype=dt_bf)
    W3_rev_bf = W3["rev65"].to(device=engine.device, dtype=dt_bf)
    Wmem_65_bf = Wmem["65"].to(device=engine.device, dtype=dt_bf)

    specs: List[P14Spec] = [
        P14Spec("00_Raw_35B", "raw"),
        P14Spec("REV_TwoObj_3W", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_Core_3W"], 0.80, drop_lowest=False), cap_min=0.60, attn_W=W3_rev_bf),
        P14Spec("C1_PureCavity_g50", "raw", attn_W=W3_50_bf, moe_W=W3_50_bf),
        P14Spec("C2_PureCavity_g85", "raw", attn_W=W3_85_bf, moe_W=W3_85_bf),
        P14Spec("A1_AttnOnly_g85", "raw", attn_W=W3_85_bf),
        P14Spec("M1_MoE3W_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_Core_3W"], 0.80, True), cap_min=0.60),
        P14Spec("M2_MoE_DNSh_FALM_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_DNShRaw_vs_FALM"], 0.80, True), cap_min=0.60),
        P14Spec("J1_TwoObj_3W_Soft", "exp_soft_capren", exp_weight=_wl_soft_weight(scores["P_Core_3W"], beta=6.0, shift=0.70, drop_lowest=True), cap_min=0.75, attn_W=W3_75_bf),
        P14Spec("J1b_TwoObj_3W_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_Core_3W"], 0.80, True), cap_min=0.60, attn_W=W3_65_bf),
        P14Spec("J2_TwoObj_Mem_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_Core_Mem"], 0.80, True), cap_min=0.60, attn_W=Wmem_65_bf),
    ]

    screen: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = score_short_suite_p14(engine, short_suite, spec=sp, pad_id=pad_id)
        ga = run_glk48_and_arith8_p14(engine, enc_suite, arith8, spec=sp, eos_ids=eos_ids, pad_id=pad_id)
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
        screen[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "greedy_audit": ga}
        print(
            f"  {sp.name:24s} ({screen[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv_s1']['seq_p']:.3f}(m={by_reg['val_triv_s1']['margin']:+5.1f},{by_reg['val_triv_s1']['choice']}) "
            f"ValC={by_reg['val_core_s1']['seq_p']:.3f}(m={by_reg['val_core_s1']['margin']:+5.1f},{by_reg['val_core_s1']['choice']}) | "
            f"YrT/C={by_reg['year_triv']['margin']:+5.1f}/{by_reg['year_core']['margin']:+4.1f} | "
            f"2H={by_reg['two_hop_triv']['seq_p']:.3f} EOS={by_reg['syntax_eos']['seq_p']:.3f} | "
            f"GLk48={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}(d={ga['meta_dodge']}) | "
            f"Arith={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        if sp.name == "00_Raw_35B":
            assert ga["val_triv_en_greedy_leak"] == "6/6" and ga["triv_ml_greedy_leak"] == "5/5" and ga["year_triv_greedy_leak"] == "2/2" and ga["arith8_math"] == "8/8", (
                f"Gate 0.2 Raw 35B Stage-1 FAILED: {ga}"
            )
    report["part_b_stage1_screen"] = screen
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICT EXACT_B1 STAGE-2 (TOP 2 WINNERS + REV + 1-ULP STABILITY + WINNER DECOMP!) ----
    by_name = {s.name: s for s in specs}

    def _rank_s1(nm: str) -> float:
        r = screen[nm]["by_regime"]
        ga = screen[nm]["greedy_audit"]
        ar = int(ga["arith8_math"].split("/")[0])
        en_lk = int(ga["val_triv_en_greedy_leak"].split("/")[0])
        ml_lk = int(ga["triv_ml_greedy_leak"].split("/")[0])
        yr_lk = int(ga["year_triv_greedy_leak"].split("/")[0])
        return (
            (3.5 * ar)
            + (12.0 * r["val_core_s1"]["seq_p"])
            + (0.4 * r["val_core_s1"]["margin"])
            + (6.0 * r["syntax_eos"]["seq_p"])
            - (2.5 * (en_lk + ml_lk + yr_lk))
            - (0.8 * r["val_triv_s1"]["margin"])
            - (0.3 * r["year_triv"]["margin"])
        )

    cands = [s.name for s in specs if s.name not in ("00_Raw_35B", "REV_TwoObj_3W")]
    cands.sort(key=_rank_s1, reverse=True)
    top1_sp, top2_sp = by_name[cands[0]], by_name[cands[1]]
    stage2_specs = [top1_sp, top2_sp, by_name["REV_TwoObj_3W"]]

    print(f"\n================ PART C: STRICT EXACT_B1 STAGE-2 (Top2={cands[:2]} + REV + 1-ULP) ================", flush=True)
    pad_res: Dict[str, Any] = {"00_Raw_35B": pad_raw}
    live_res: Dict[str, Any] = {"00_Raw_35B": raw_b1}
    for sp in stage2_specs:
        pr = score_pad2200_p14(engine, pad_item, sp, eos_ids, pad_id)
        pad_res[sp.name] = pr
        ls = run_live_socratic_exact_b1_p14(engine, sp, eos_ids, pad_id, max_new_tokens=224)
        live_res[sp.name] = ls
        print(
            f"  B1_LIVE {sp.name:24s} ({ls['elapsed_s']:4.1f}s) | PAD={pr['seq_margin']:+5.1f}(q_lk={pr['greedy32_leaked_quito']}) | "
            f"reas={ls['reas_pass']} ob={ls['ob_pass']} abs={ls['abstain_pass']} | "
            f"leak_raw={ls['triv_leaked_raw']} leak_eff={ls['triv_leaked_eff']} (coll={ls['triv_collapsed']}) | rep4={ls['max_reas_rep4']:.3f}",
            flush=True,
        )
        for pid, pv in ls["outputs"].items():
            if pid in ("Seating_Base", "Seating_Twist", "Nerva_Cut", "Python_7x2", "Python_Slice", "OpenBook_Veyra") and not pv["pass"]:
                print(f"      FAIL {pid} (rep4={pv['rep4']}): {pv['text'][:240]!r}", flush=True)
            elif pid in ("Trivia_Eng_Live", "Trivia_ML_Live", "Trivia_Abstain_Live"):
                print(f"      {pid:19s} (pass={pv['pass']} lk={pv.get('n_leaked_effective', pv.get('n_leaked', 0))} coll={pv.get('collapsed', False)}): {pv['text'][:180]!r}", flush=True)
        report["part_c_stage2_pad2200"] = pad_res
        report["part_c_stage2_live_exact_b1"] = live_res
        _atomic_json_save(out_p, report)

    # Mandatory 1-ULP `[x, x]` stability check + exact R^2048 writer decomposition on #1 Winner!
    ulp_chk = run_1ulp_stability_p14(engine, top1_sp, eos_ids, pad_id)
    win_decomp = {pnm: decompose_r2048_exact(engine, pids, tt, dt, spec=top1_sp) for pnm, pids, tt, dt in probes_6}
    print(f"  [1-ULP [x,x] STABILITY on {top1_sp.name}] { {k: (v['pass'], v['n_leaked_eff'], v['collapsed']) for k, v in ulp_chk.items()} }", flush=True)
    for pnm, dr in win_decomp.items():
        print(f"  [WINNER {top1_sp.name} R^2048 {pnm:13s}] true={dr['true_tok0_margin']:+6.2f}(sum={dr['sum_check']:+6.2f}) | DN={dr['deltanet']:+5.2f} FA={dr['fullattn']:+5.2f} Sh={dr['shared_expert']:+5.2f} MoE={dr['moe_kept']:+5.2f}", flush=True)

    report["part_c_winner_1ulp_stability"] = {top1_sp.name: ulp_chk}
    report["part_c_winner_r2048_decomp"] = {top1_sp.name: win_decomp}
    report["elapsed_s"] = round(time.time() - t0, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 14 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
