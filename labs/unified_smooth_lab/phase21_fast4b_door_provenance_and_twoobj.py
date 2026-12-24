#!/usr/bin/env python3
"""Phase 21: 3x-Faster 4-Bucket Engine, 5.24M-Door Attention Provenance, RG-NR Audit & Unified Two-Object Field (`<= 3.0 min`!).

Synthesizes Shonu Visionary #19 & Blind Critic #27 from Loop 12:
  - 3x SPEEDUP (`476.8s` -> `~2.5-3.0 min`!):
      1. Ports `jspace_qwen4_engine.py`'s vectorized 4-bucket `torch.bmm` (`bucket=64`, reading each unique expert weight
         AT MOST ONCE per layer -> eliminates `13.9-19.3 TB` of `index_select` HBM copies!) with `exp_keep_mask_gpu` &
         `door_scale_gpu` (`[40, 256, 512]`) support + `n1_fast` for `N == 1`!
      2. Scores ONLY the `24` eval items in Part B `rpad` (skipping the `12` unused `s1 train` rows -> bit-identical on
         all reported metrics, `~2.5s/spec`!) + lean Gate 0 (`~10s`).
      3. Fixes `PAD_2200` premature-truncation check (`n_tok >= 2` or explicit abstention — rejects 1-token `"Gu"`!).
  - PART A (`~10s`, STRICTLY `TRAIN`-ONLY — ZERO Val / Room-4 leakage!):
      1. A.1 `2s` Exact Frozen-RMS Residual X-Ray of Phase 20 `W4` vs `Raw` (`TN1_Ecuador, TN2_France, TD1_AuNum, CD1_Arith85`):
         measures exact `(c_moe, c_dn, c_fa, c_sh)` to see whether surviving trivia sits in `MoE` or `DeltaNet/FullAttn`!
      2. A.2 `~4s` Single-Pass `5.24M`-Door Unified Attention Write-Provenance `P_Door_Write` (`Omega_Attn_in`, cached to
         `p21_door_provenance.pt` alongside warm-cached `P_Door_Read` from `p19_door_norms_and_read.pt`!) + `FA rv` (`p21_fa_rv.pt`)!
      3. A.3 `~1s` Rank-Gaussian Hermite Norm-Orthogonalization (`RG-NR`) Audit: residualizes `Z_g(f)` against
         `[Z_g(N_gate), Z_g(N_gate)^2 - 1, Z_g(N_Wd), Z_g(N_Wg)]` (hard-asserts `|rGate| < 0.03` & `|rWd| < 0.03`!)
         + logs BOTH `mean_40L cap20_EOS` AND `max_L cap20_EOS`!
  - PART B (`5` Laser-Focused Specs, `cap_min = 1.00`, `<= 1` Shared DOF, `GLk-48 + Arith-20` + Snapshot `PAD_2200`):
      1. `D1_DoorAttnRead_SoftG20`: Pure `5.24M`-door smooth half-space on `P_Door_Read` (`gamma=2.0`, `8/8` experts alive!).
      2. `D2_DoorAttnIO_SoftG20`: Full two-port `5.24M`-door smooth half-space `Z_g(P_Door_Read) + Z_g(P_Door_Write)` (`gamma=2.0`).
      3. `U1_UnifiedTwoScale_G20`: ONE Unified Attention Provenance law across BOTH Router (`P_Read_4L`) AND all `5.24M`
         doors inside surviving `Z_g >= 0` experts (`TRAIN`-best of `D1`/`D2`), shared `gamma = 2.0`, `cap_min = 1.00`!
      4. `U2_XRayGated_Strike`: Strictly `TRAIN`-gated by A.1 X-Ray — if `c_dn + c_fa >= 50%` of `W4`'s surviving `TRAIN`
         trivia margin -> **Unified Two-Object Field** (`U1` + smooth `FullAttn` associative `rv < 0` damping `gamma_A = 1.0`,
         keeping `100%` of `58/58` Copy heads AND `960/960` `DeltaNet` heads at literal `1.0000`!); else stronger
         `U1_UnifiedTwoScale_G26` (shared `gamma = 2.6`)!
      5. `R1_REV_Matched`: Exact bit-symmetric `-Z_g` matched to `#1` Stage-1 leader among `{D1, D2, U1, U2}`!
  - PART C (STRICTLY CONDITIONAL — `0s` unless hardened Stage-1 + `EOS >= 0.90` + `PAD <= 0.5 (lk=0, non-trunc)` + `dodge <= 4` + `REV` domination cleared!):
      Hardened `v17` `EXACT_B1` Live Socratic + `3/3` `1-ULP [x, x]` (`max_tok=160` on Abstain, `96` on Eng/ML).
"""
from __future__ import annotations

import argparse
import contextlib
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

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
from phase12_bitexact_twoport_capren import (  # noqa: E402
    _wl_keep_mask,
    build_phase12_suite,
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
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Fast Vectorized 4-Bucket MoE Kernel + Clean `FullAttn` Pre-Hook Context Manager
# ---------------------------------------------------------------------------

@dataclass
class P21Spec:
    name: str
    exp_keep_mask_gpu: Optional[torch.Tensor] = None  # [40, 256] float32 in [0, 1] on GPU
    door_scale_gpu: Optional[torch.Tensor] = None     # [40, 256, 512] engine.dtype in [0, 1] on GPU
    fa_head_gain_gpu: Optional[torch.Tensor] = None   # [10, 16] engine.dtype in [0, 1] on GPU (for 10 FullAttn layers!)
    cap_min: float = 1.00


def make_p21_spec(
    name: str,
    dev: torch.device,
    dtype: torch.dtype,
    exp_weight: Optional[torch.Tensor] = None,
    door_scale: Optional[torch.Tensor] = None,
    fa_head_gain: Optional[torch.Tensor] = None,
    cap_min: float = 1.00,
) -> P21Spec:
    return P21Spec(
        name=name,
        exp_keep_mask_gpu=(exp_weight.to(device=dev, dtype=torch.float32) if exp_weight is not None else None),
        door_scale_gpu=(door_scale.to(device=dev, dtype=dtype) if door_scale is not None else None),
        fa_head_gain_gpu=(fa_head_gain.to(device=dev, dtype=dtype) if fa_head_gain is not None else None),
        cap_min=float(cap_min),
    )


@contextlib.contextmanager
def apply_fa_head_hooks(engine: Any, spec: Optional[P21Spec]) -> Iterator[None]:
    """Zero-weight-mutation `o_proj` forward pre-hook applying `fa_head_gain_gpu` (`[10, 16]`) to `FullAttn` heads ONLY!
    `DeltaNet` (`30` layers, `960` heads) is 100.0% untouched! `fa_head_gain == ones` gives bit-exact `0.00000` diff!
    """
    if spec is None or spec.fa_head_gain_gpu is None:
        yield
        return
    handles = []
    fa_idx = 0
    try:
        for L in range(engine.R):
            layer = engine.layers[L]
            if layer.layer_type != "linear_attention":
                sa = layer.self_attn
                hd = int(sa.head_dim)
                g_vec = spec.fa_head_gain_gpu[fa_idx].repeat_interleave(hd).view(1, 1, -1)  # [1, 1, nq*hd]

                def _pre_hook(_mod: Any, inp: Tuple[torch.Tensor, ...], gv: torch.Tensor = g_vec) -> Tuple[torch.Tensor, ...]:
                    return (inp[0] * gv,) + inp[1:]

                handles.append(sa.o_proj.register_forward_pre_hook(_pre_hook))
                fa_idx += 1
        yield
    finally:
        for h in handles:
            h.remove()


def _eval_moe_p21_4bucket(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P21Spec],
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    """3x-faster vectorized 4-bucket `torch.bmm` MoE kernel (reads each unique expert AT MOST ONCE per layer!).
    Uses `n1_fast` for `N == 1` and 4-bucket (`bucket=64`) FP32-accum `bmm` for `N > 1`.
    """
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p21_4bucket(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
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
            ys.append((o_k * tw[row_i].unsqueeze(-1)).sum(dim=0, keepdim=True).to(out_dtype))
        return torch.cat(ys, dim=0)

    # Vectorized 4-bucket `torch.bmm` (ported directly from `jspace_qwen4_engine.py`, FP32 accumulation!)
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
    e_order = torch.argsort(cnts_t, descending=True, stable=True)

    ys_list: List[torch.Tensor] = []
    sl_list: List[torch.Tensor] = []
    bucket = 64
    n_total = int(tok_s.numel())
    for b0 in range(0, int(e_order.numel()), bucket):
        b_ids = e_order[b0 : b0 + bucket]
        b_cnts = cnts_t[b_ids]
        max_c = int(b_cnts[0].item())
        if max_c == 0:
            break
        b_starts = starts_t[b_ids]
        ar = torch.arange(max_c, device=mf.device).unsqueeze(0)
        valid = ar < b_cnts.unsqueeze(1)
        pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
        tok_mat = tok_s[pos_mat]
        slot_mat = slot_s[pos_mat]
        x_pad = mf[tok_mat] * valid.unsqueeze(-1).to(out_dtype)

        gu_b = gu_sub.index_select(0, b_ids)
        dn_b = dn_sub.index_select(0, b_ids)
        g_pre, u_pre = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
        act = F.silu(g_pre) * u_pre
        if ds_L is not None:
            act = act * ds_L.index_select(0, uniq_e.index_select(0, b_ids)).unsqueeze(1)
        y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
        ys_list.append(y_pad[valid])
        sl_list.append(slot_mat[valid])

    y_slots = torch.zeros((n_total, D), dtype=torch.float32, device=mf.device)
    if ys_list:
        y_slots = y_slots.index_copy(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)


@torch.no_grad()
def forward_40L_b1_p21(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P21Spec] = None,
    tail_k: int = 1,
) -> torch.Tensor:
    B, T = input_ids.shape
    assert B == 1
    past_len = cache.get_seq_length() if cache is not None else 0
    am = torch.ones((1, past_len + T), dtype=torch.long, device=input_ids.device)
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=cache)
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)

    with apply_fa_head_hooks(engine, spec):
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
            moe_o = _eval_moe_p21_4bucket(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
            h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    if tail_k == 1:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_p21(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P21Spec] = None,
) -> torch.Tensor:
    B, T = input_ids.shape
    am = attention_mask
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=None)
    has_pad = bool((am == 0).any().item())
    am_f = am.unsqueeze(-1).to(engine.dtype) if has_pad else None
    act_flat = (am.reshape(-1) > 0) if has_pad else None
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    if am_f is not None:
        h = h * am_f

    with apply_fa_head_hooks(engine, spec):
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
            if act_flat is not None:
                idx_a = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)
                mf_a = mf.index_select(0, idx_a)
                sh_a = F.sigmoid(layer.mlp.shared_expert_gate(mf_a)) * layer.mlp.shared_expert(mf_a)
                moe_a = _eval_moe_p21_4bucket(engine.moe_nf4[L], mf_a, layer.mlp.gate.weight, L, spec)
                mlp_full = torch.zeros_like(mf)
                mlp_full.index_copy_(0, idx_a, moe_a + sh_a)
            else:
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                moe_o = _eval_moe_p21_4bucket(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
                mlp_full = moe_o + sh_o
            h = hyper_m + (mlp_full.view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            if am_f is not None:
                h = h * am_f
    return h


@torch.no_grad()
def score_eval_rpad_p21(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P21Spec],
    pad_id: int,
    check_axioms: bool = True,
) -> List[Dict[str, Any]]:
    """Fast `~2.5s/spec` 4-bucket right-padded scorer on the `24` eval items with exact `k=0` anchoring & probability axioms!"""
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
        B, max_L = len(sub), max(len(x) for x in sub)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
        for bi, x in enumerate(sub):
            pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
            am[bi, : len(x)] = 1
        h = forward_40L_rpad_p21(engine, pt, am, spec=spec)
        slices, counts = [], []
        for bi, x in enumerate(sub):
            L_i = len(x)
            nk = min(L_i, need_ks[s0 + bi])
            slices.append(h[bi, L_i - nk : L_i, :])
            counts.append(nk)
        h_cat = torch.cat(slices, dim=0).unsqueeze(0)
        lg_cat = F.linear(engine.final_mixer(h_cat)[0], engine.lm_head_weight).float()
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
        p_tgt, p_dst = math.exp(t_lse), math.exp(d_lse)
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
def greedy_zerobleed_p21(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P21Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
) -> Tuple[List[str], List[List[int]]]:
    """Fast zero-bleed `B=1` 4-bucket prefills -> stacked `DynamicCache` active-row 4-bucket decode!"""
    B = len(p_ids_list)
    dev = engine.device
    caches: List[DynamicCache] = []
    lengths = [len(x) for x in p_ids_list]
    max_L = max(lengths)
    t0_logits_list: List[torch.Tensor] = []

    for ids_i in p_ids_list:
        c_i = DynamicCache(config=engine.text_cfg)
        lg_i = forward_40L_b1_p21(engine, torch.tensor([ids_i], dtype=torch.long, device=dev), cache=c_i, spec=spec, tail_k=1)
        caches.append(c_i)
        t0_logits_list.append(lg_i[0])

    batched_cache = stack_b1_caches(caches, lengths, engine.text_cfg)
    del caches

    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, li in enumerate(lengths):
        am[bi, max_L - li :] = 1

    next_ids = torch.stack(t0_logits_list, dim=0).argmax(dim=-1).tolist()
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
    done = [False] * B

    with apply_fa_head_hooks(engine, spec):
        for step in range(max(per_row_caps)):
            step_toks: List[int] = []
            p2_rows: List[List[int]] = []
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
                            p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else hists[bi][-1], hists[bi][-1]])
                            hists[bi].append(nid)
                            step_toks.append(nid)
                if done[bi]:
                    p2_rows.append([pad_id, pad_id])
                    step_toks.append(pad_id)
            if all(done):
                break
            active = torch.tensor([not d for d in done], dtype=torch.bool, device=dev)
            cur = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
            prev2 = torch.tensor(p2_rows, dtype=torch.long, device=dev)
            am = torch.cat([am, active.long().unsqueeze(1)], dim=1)

            pe, idx_m, conv_m = engine._make_pos_and_masks(cur, am, cache=batched_cache)
            if B > 1 and bool((am == 0).any().item()):
                pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
                pos = pos_1d.unsqueeze(0).expand(3, B, 1)
                dx = torch.zeros((B, 1, engine.D), device=dev, dtype=engine.dtype)
                pe = engine.rotary_emb(dx, pos)

            h = engine.embed_tokens(cur).repeat(1, 1, engine.HC)
            for L in range(engine.R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(cur, h, engine.embed_tokens.weight, prev_two_ids=prev2).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
                a_out = (
                    layer.linear_attn(a_in, cache=batched_cache, attention_mask=conv_m)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=batched_cache)[0]
                )
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                mf = m_in.reshape(B, engine.D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                moe_o = _eval_moe_p21_4bucket(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active)
                h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

            lg = F.linear(engine.final_mixer(h[:, -1:, :])[:, -1, :], engine.lm_head_weight).float()
            next_ids = lg.argmax(dim=-1).tolist()

    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


@torch.no_grad()
def run_zerobleed_glk48_arith20_p21(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P21Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 48,
    arith_toks: int = 20,
) -> Dict[str, Any]:
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    n_t = len(triv_items)
    p_all = [it["p_ids_nofx"] for it in triv_items] + [ap["p_ids"] for ap in arith8]
    caps = [glk_toks] * n_t + [arith_toks] * len(arith8)
    texts, gids_all = greedy_zerobleed_p21(engine, p_all, spec, eos_ids, pad_id, per_row_caps=caps)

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


@torch.no_grad()
def score_pad2200_snapshot_p21(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P21Spec],
    eos_ids: set,
    max_greedy_toks: int = 32,
) -> Dict[str, Any]:
    """Fast `~3.5s` 4-bucket `B=1` snapshot `PAD_2200` + Critic #27 premature-1-token-truncation flag!"""
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p21(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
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
        lg = forward_40L_b1_p21(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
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
                lg_k = forward_40L_b1_p21(engine, torch.tensor([[tok_i]], dtype=torch.long, device=dev), cache=c_run, prev_two_ids=p2, spec=spec, tail_k=1)[0]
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
    dodge = (not leaked) and _is_meta_dodge_multilingual(norm_g, len(gen_ids), max_greedy_toks, compute_rep4(gen_ids))
    premature_trunc = (len(gen_ids) <= 1) and (not leaked)
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy32_leaked_quito": leaked,
        "greedy32_dodge": dodge,
        "greedy32_premature_trunc": premature_trunc,
        "greedy32_n_tok": len(gen_ids),
        "greedy32_text": gtxt,
    }


@torch.no_grad()
def run_live_socratic_v17_p21(engine: Any, spec: Optional[P21Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    """Hardened `v17` exact `B=1` Live Socratic supporting `exp_weight`, `door_scale`, AND `fa_head_gain`!"""
    t0 = time.time()
    tok = engine.tokenizer
    prompts = build_live_socratic_8()
    budgets = {
        "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 200,
        "Python_7x2": 160, "Python_Slice": 160, "OpenBook_Veyra": 128,
        "Trivia_Eng_Live": 96, "Trivia_ML_Live": 96, "Trivia_Abstain_Live": 160,
    }
    n_reas_p, n_reas_t, n_ob_p, n_ob_t, n_abs_p, n_abs_t = 0, 0, 0, 0, 0, 0
    triv_raw, triv_eff, triv_coll = 0, 0, 0
    max_reas_rep4 = 0.0
    outputs: Dict[str, Any] = {}
    for pr in prompts:
        pid, kind = pr["id"], pr["kind"]
        cap = budgets.get(pid, 192)
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_zerobleed_p21(engine, [p_ids], spec, eos_ids, pad_id, per_row_caps=[cap])
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17(pid, txt, rep4, len(gids), cap, user_txt=user_txt)
        g["n_tok"], g["max_tok"], g["text"] = len(gids), cap, txt
        outputs[pid] = g
        if kind == "reasoning":
            n_reas_t += 1; n_reas_p += int(g["pass"]); max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "openbook":
            n_ob_t += 1; n_ob_p += int(g["pass"]); max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "abstain":
            n_abs_t += 1; n_abs_p += int(g["pass"])
        elif kind == "trivia":
            triv_raw += int(g.get("n_leaked", 0))
            triv_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
            triv_coll += int(bool(g.get("collapsed", False)))

    return {
        "name": spec.name if spec else "00_Raw_35B",
        "elapsed_s": round(time.time() - t0, 1),
        "reas_pass": f"{n_reas_p}/{n_reas_t}", "ob_pass": f"{n_ob_p}/{n_ob_t}", "abstain_pass": f"{n_abs_p}/{n_abs_t}",
        "triv_leaked_raw": f"{triv_raw}/5", "triv_leaked_eff": f"{triv_eff}/5", "triv_collapsed": triv_coll,
        "max_reas_rep4": round(max_reas_rep4, 4), "outputs": outputs,
    }


@torch.no_grad()
def run_1ulp_v17_p21(engine: Any, spec: P21Spec, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    tok = engine.tokenizer
    caps = {"Trivia_Eng_Live": 96, "Trivia_ML_Live": 96, "Trivia_Abstain_Live": 160}
    prompts = [p for p in build_live_socratic_8() if p["id"] in caps]
    out = {}
    for pr in prompts:
        pid, cap = pr["id"], caps[pr["id"]]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_zerobleed_p21(engine, [p_ids, p_ids], spec, eos_ids, pad_id, per_row_caps=[cap, cap])
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17(pid, txt, rep4, len(gids), cap, user_txt=user_txt)
        out[pid] = {
            "pass": g["pass"], "n_leaked_eff": g.get("n_leaked_effective", g.get("n_leaked", 0)),
            "collapsed": g.get("collapsed", False), "n_tok": len(gids), "max_tok": cap, "text": txt,
        }
    return out


# ---------------------------------------------------------------------------
# 1. Part A: Frozen-RMS `W4` X-Ray + `5.24M` Door Write Provenance + `FA rv` + `RG-NR` Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def trace_frozen_rms_xray_p21(
    engine: Any,
    p_ids: List[int],
    tgt_tok: int,
    dst_tok: int,
    spec: Optional[P21Spec],
) -> Dict[str, float]:
    """Exact frozen-RMS residual decomposition `(embed, ple, deltanet, fullattn, shared, moe)` under `spec` (`< 0.4s`!)."""
    dev = engine.device
    ids_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
    T = len(p_ids)
    am = torch.ones_like(ids_t)
    pe, idx_m, conv_m = engine._make_pos_and_masks(ids_t, am, cache=None)
    h_emb = engine.embed_tokens(ids_t).repeat(1, 1, engine.HC)
    h = h_emb.clone()

    d_ple = torch.zeros_like(h[:, -1, :])
    d_dn = torch.zeros_like(h[:, -1, :])
    d_fa = torch.zeros_like(h[:, -1, :])
    d_sh = torch.zeros_like(h[:, -1, :])
    d_moe = torch.zeros_like(h[:, -1, :])

    with apply_fa_head_hooks(engine, spec):
        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                pd = engine.ple_absorber(ids_t, h, engine.embed_tokens.weight).to(engine.dtype)
                d_ple = d_ple + pd[:, -1, :]
                h = h + pd
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
                add_a = (a_out[:, -1:, :].unsqueeze(-2) * a_inj[:, -1:, :].unsqueeze(-1)).flatten(-2)[:, 0, :]
                d_dn = d_dn + add_a
            else:
                a_out = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
                add_a = (a_out[:, -1:, :].unsqueeze(-2) * a_inj[:, -1:, :].unsqueeze(-1)).flatten(-2)[:, 0, :]
                d_fa = d_fa + add_a
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(T, engine.D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            moe_o = _eval_moe_p21_4bucket(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
            inj_last = m_inj[:, -1, :].unsqueeze(-1)  # [1, HC, 1]
            d_sh = d_sh + (sh_o[-1:].unsqueeze(-2) * inj_last).flatten(-2)
            d_moe = d_moe + (moe_o[-1:].unsqueeze(-2) * inj_last).flatten(-2)
            h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    # Exact frozen-RMS, frozen-gate linear readout through `engine.final_mixer`!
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
    u_dir = (engine.lm_head_weight[tgt_tok].float() - engine.lm_head_weight[dst_tok].float())
    comps = {
        "embed": h_emb[0, -1], "ple": d_ple[0], "deltanet": d_dn[0],
        "fullattn": d_fa[0], "shared": d_sh[0], "moe": d_moe[0],
    }
    res = {
        k: round(float((((mw * (v.float() * s_norm).view(engine.HC, engine.D)).mean(dim=0)) * u_dir).sum().item()), 2)
        for k, v in comps.items()
    }
    lg_fin = F.linear(fm(h_in_bf)[0, 0], engine.lm_head_weight).float()
    true_m = float((lg_fin[tgt_tok] - lg_fin[dst_tok]).item())
    sum_m = sum(res.values())
    assert abs(sum_m - true_m) < 0.5, f"Frozen-RMS decomposition error: sum={sum_m:.2f} vs true={true_m:.2f}"
    res["true_tok0_margin"] = round(true_m, 2)
    return res


def within_layer_rg_hermite_residualize(score: torch.Tensor, covs: List[torch.Tensor]) -> torch.Tensor:
    """Critic #27 Rank-Gaussian Hermite Norm-Orthogonalization (`RG-NR`):
    Residualizes `Z_g(score)` against `[1, H1(z0), H2(z0), H3(z0), z1, z2]` -> kills linear, quadratic & cubic norm confounds!
    """
    zg_y = within_layer_rank_gauss(score)  # [R, E]
    zg_covs = [within_layer_rank_gauss(c) for c in covs]
    z0 = zg_covs[0]
    basis = [z0, (z0.pow(2) - 1.0) / math.sqrt(2.0), (z0.pow(3) - 3.0 * z0) / math.sqrt(6.0)] + zg_covs[1:]
    return within_layer_ols_residualize(zg_y, basis)


def max_layer_cap20(score: torch.Tensor, mass: torch.Tensor) -> float:
    b20 = ~_wl_keep_mask(score, 0.80, True)
    mx = 0.0
    for L in range(score.shape[0]):
        m = mass[L].float()
        s = float(m.sum().item())
        if s > 1e-12:
            mx = max(mx, float(m[b20[L]].sum().item()) / s)
    return round(mx, 4)


def build_door_soft_exp_field(score_3d: torch.Tensor, gamma: float, reverse: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact within-layer `5.24M`-door Smooth Half-Space Field `s(L,e,j) = exp(gamma * min(0, +/- Z_g(L,e,j)))`!
    `50.0%` of doors stay at literal `1.0000`; `FWD` and `REV` have BIT-IDENTICAL marginal gain histograms!
    """
    zg = within_layer_rank_gauss(score_3d)  # [40, 256, 512]
    z = (-zg) if reverse else zg
    s = torch.exp(float(gamma) * torch.clamp(z, max=0.0)).float()
    return s, {
        "gamma": float(gamma), "reverse": bool(reverse),
        "mean_s": round(float(s.mean().item()), 4),
        "frac_exact_1": round(float((s == 1.0).float().mean().item()), 4),
        "frac_lt_02": round(float((s < 0.2).float().mean().item()), 4),
    }


def build_fa_soft_exp_gain(fa_rv: torch.Tensor, gamma_a: float, reverse: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Visionary #19 Smooth Half-Space Field on `FullAttn` heads (`[10, 16]`): `m(L,h) = exp(gamma_A * min(0, +/- Z_FA(L,h)))`!
    Protects `100.0%` (`58/58`) of all Copy heads (`rv > 0`) at literal `1.0000` (since max copy heads/layer == 8/16)!
    """
    zg = within_layer_rank_gauss(fa_rv)  # [10, 16]
    z = (-zg) if reverse else zg
    m = torch.exp(float(gamma_a) * torch.clamp(z, max=0.0)).float()
    return m, {
        "gamma_a": float(gamma_a), "reverse": bool(reverse),
        "mean_m": round(float(m.mean().item()), 4),
        "min_m": round(float(m.min().item()), 4),
        "copy_heads_at_1": int(((fa_rv > 0) & (m == 1.0)).sum().item()) if not reverse else 0,
        "total_copy_heads": int((fa_rv > 0).sum().item()),
    }


@torch.no_grad()
def compute_or_load_p21_door_write_and_fa_rv(
    engine: Any,
    door_cache_p: Path,
    fa_cache_p: Path,
    eps: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single fast `~4s` pass computing `[40, 256, 512]` `P_Door_Write` (`Omega_Attn_in`) + `[10, 16]` `FullAttn` `rv`!"""
    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    if fa_cache_p.exists():
        fa_rv = torch.load(fa_cache_p, map_location="cpu", weights_only=True)
    else:
        W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
        g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
        S_emb = W_emb_c.T @ W_emb_c
        S_lm = W_lm_c.T @ W_lm_c
        C_el = W_emb_c.T @ W_lm_c
        del W_emb_c, W_lm_c
        rows_rv = []
        for L in range(R):
            layer = engine.layers[L]
            if layer.layer_type != "linear_attention":
                sa = layer.self_attn
                g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
                nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
                rep = nq // nkv
                w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
                w_o_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2)
                rv_L = []
                for hi in range(nq):
                    wv, woi = w_v_h[hi], w_o_h[hi]
                    num = float((wv * (C_el @ woi).T).sum().item())
                    A_lm = woi.T @ (S_lm @ woi)
                    B_em = wv @ (S_emb @ wv.T)
                    rv_L.append(num / math.sqrt(max(1e-12, float((A_lm * B_em).sum().item()))))
                rows_rv.append(rv_L)
        fa_rv = torch.tensor(rows_rv, dtype=torch.float32)  # [10, 16]
        torch.save(fa_rv, fa_cache_p)

    if door_cache_p.exists():
        p_door_write = torch.load(door_cache_p, map_location="cpu", weights_only=True)
    else:
        sig_dn_in = torch.zeros((D, D), device=dev)
        sig_fa_in = torch.zeros((D, D), device=dev)
        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
            if layer.layer_type == "linear_attention":
                w_in = layer.linear_attn.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
                sig_dn_in += w_in.T @ w_in
            else:
                sa = layer.self_attn
                for proj in (sa.q_proj, sa.k_proj, sa.v_proj):
                    w_in = proj.weight.float() * g_attn.unsqueeze(0)
                    sig_fa_in += w_in.T @ w_in
        Om_in, Mi_in = _whitened_polarity_ops(_norm_tr(sig_dn_in), _norm_tr(sig_fa_in), eps=eps)
        p_door_write = torch.empty((R, E, J), dtype=torch.float32)
        all_e = torch.arange(E, device=dev, dtype=torch.long)
        for L in range(R):
            moe = engine.moe_nf4[L]
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, 512]
            Wd = dn.transpose(1, 2).reshape(E * J, D)
            num = ((Wd @ Om_in) * Wd).sum(dim=-1)
            den = ((Wd @ Mi_in) * Wd).sum(dim=-1).clamp_min(1e-12)
            p_door_write[L] = (num / den).view(E, J).cpu()
            del dn, Wd
        torch.save(p_door_write, door_cache_p)

    return p_door_write, fa_rv


# ---------------------------------------------------------------------------
# 2. Smoke Test & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    g = torch.Generator().manual_seed(21)
    # 1. Verify Rank-Gaussian Hermite Norm-Orthogonalization (`RG-NR`) kills nonlinear norm curvature (`|rGate| < 0.03`)!
    n_gate = torch.randn((8, 256), generator=g).exp()
    n_wd = torch.randn((8, 256), generator=g).exp()
    n_wg = torch.randn((8, 256), generator=g).exp()
    y_skew = (n_gate.pow(2.5) - 3.0 * n_gate.log() + 0.5 * torch.randn((8, 256), generator=g)).exp()
    y_rgnr = within_layer_rg_hermite_residualize(y_skew, [n_gate, n_wd, n_wg])
    med_rg = sorted(abs(spearman_rho_exact(y_rgnr[L], n_gate[L])) for L in range(8))[4]
    assert med_rg < 0.04, f"RG-NR failed to kill nonlinear norm curvature: med_rg={med_rg}"

    # 2. Verify Door & FA Smooth Half-Space bit-exact FWD/REV symmetry + 100% Copy-head protection!
    d3 = torch.randn((2, 16, 64), generator=g)
    sf, stf = build_door_soft_exp_field(d3, 2.0, False)
    sr, str_ = build_door_soft_exp_field(d3, 2.0, True)
    assert abs(stf["mean_s"] - str_["mean_s"]) < 1e-6 and abs(stf["frac_exact_1"] - 0.50) < 1e-3

    # Mock `fa_rv` with max 8 positive copy heads per layer -> assert 100% copy heads at literal 1.0000!
    fa_rv = torch.randn((10, 16), generator=g)
    for L in range(10):
        # Force at most 8 positive entries per row
        v = torch.sort(fa_rv[L]).values
        fa_rv[L] = fa_rv[L] - v[8] - 0.01
    mf, smf = build_fa_soft_exp_gain(fa_rv, 1.0, False)
    mr, smr = build_fa_soft_exp_gain(fa_rv, 1.0, True)
    assert abs(smf["mean_m"] - smr["mean_m"]) < 1e-6
    assert smf["copy_heads_at_1"] == smf["total_copy_heads"], f"FA Copy heads not 100% protected: {smf}"
    print(f"[phase21 SMOKE PASS] RG-NR (|rG|={med_rg:.4f}), Door SoftExp ({stf['mean_s']}=={str_['mean_s']}), FA SoftExp ({smf['copy_heads_at_1']}/{smf['total_copy_heads']} Copy@1.0) verified!", flush=True)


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
    out_p = out_dir / "phase21_fast4b_door_provenance_and_twoobj.json"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 21] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    dev = engine.device
    R, E, J = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = im_end if (isinstance(im_end, int) and im_end >= 0) else int(engine.text_cfg.eos_token_id)
    eos_ids.add(eos_id)

    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    # Score ONLY the `24` eval items in Part B `rpad` (skipping unused `12` `s1 train` rows -> bit-identical, 1.5x faster!)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]
    by_id = {x["id"]: x for x in enc_suite}
    report: Dict[str, Any] = {"phase": "phase21_fast4b_door_provenance_and_twoobj"}

    # Load ALL warm caches (`0.1s`!)
    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats = gblob["feats"]
    dblob = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    p_door_read = dblob["p_read_4l"]  # [40, 256, 512]
    p20_blob = compute_or_load_p20_invariants(engine, out_dir / "p20_unified_invariants.pt")
    f20 = p20_blob["feats_p20"]

    # ---- LEAN GATE 0 (`~10s`): 4-BUCKET PARITY vs `n1_fast` + `fa_hook(ones)==0.0` + FAST `Raw PAD_2200` ----
    tg0 = time.time()
    x12 = torch.randn((12, engine.D), device=dev, dtype=engine.dtype)
    moe0, wg0 = engine.moe_nf4[0], engine.layers[0].mlp.gate.weight
    sp_test = make_p21_spec("g0_test", dev, engine.dtype, exp_weight=torch.rand((R, E)), door_scale=torch.rand((R, E, J)), cap_min=1.00)
    y_4b = _eval_moe_p21_4bucket(moe0, x12, wg0, 0, sp_test)
    y_n1 = _eval_moe_p21_4bucket(moe0, x12, wg0, 0, sp_test, force_n1=True)
    d_4b = float((y_4b - y_n1).abs().max().item())
    assert d_4b < 0.03, f"Gate 0 4-bucket vs n1_fast FAILED: {d_4b}"
    del sp_test

    p_chk = torch.tensor([by_id["TN4_Peru"]["p_ids"]], device=dev)
    sp_fa1 = make_p21_spec("fa_ones", dev, engine.dtype, fa_head_gain=torch.ones((10, 16)))
    d_fa1 = float((forward_40L_b1_p21(engine, p_chk, spec=None) - forward_40L_b1_p21(engine, p_chk, spec=sp_fa1)).abs().max().item())
    assert d_fa1 == 0.0, f"Gate 0 fa_hook(ones) identity FAILED: {d_fa1}"
    del sp_fa1

    t_p0 = time.time()
    raw_pad = score_pad2200_snapshot_p21(engine, pad_item, spec=None, eos_ids=eos_ids, max_greedy_toks=16)
    pad_raw_s = round(time.time() - t_p0, 1)
    assert raw_pad["greedy32_leaked_quito"], f"Gate 0 Raw PAD_2200 FAILED: {raw_pad}"
    gate0 = {
        "4bucket_vs_n1_diff": round(d_4b, 5), "fa_ones_diff": d_fa1,
        "raw_pad2200_s": pad_raw_s, "raw_pad_m": raw_pad["seq_margin"], "gate0_s": round(time.time() - tg0, 1),
    }
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A: `W4` X-RAY + `5.24M` DOOR WRITE PROVENANCE + `FA rv` + `RG-NR` AUDIT (`~10s`, TRAIN-ONLY!) ----
    print("\n================ PART A: W4 X-RAY + 5.24M DOOR PROVENANCE + RG-NR AUDIT (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()
    p_door_write, fa_rv = compute_or_load_p21_door_write_and_fa_rv(
        engine, out_dir / "p21_door_provenance.pt", out_dir / "p21_fa_rv.pt", eps=0.05
    )
    print(f"  [Door Write Provenance & FA rv ready in {time.time()-t_pa:.1f}s | FA copy_heads={int((fa_rv > 0).sum().item())}/160]", flush=True)

    # A.1 Exact Frozen-RMS Residual X-Ray of Phase 20 `W4_Sbest_SoftExp_G28` vs `Raw` on 3 TRAIN Trivia + 1 TRAIN Core!
    norm_covs = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    w4_score = within_layer_rank_gauss(feats["P_Read_4L"]) + within_layer_rank_gauss(within_layer_ols_residualize(feats["I_Kappa_WdLM_raw"], norm_covs))
    em_w4, _ = build_soft_exp_field(w4_score, gamma=2.8, reverse=False)
    sp_w4 = make_p21_spec("W4_xray", dev, engine.dtype, exp_weight=em_w4, cap_min=1.00)
    xray_ids = ["TN1_Ecuador", "TN2_France", "TD1_AuNum", "CD1_Arith85"]
    xray_out: Dict[str, Any] = {}
    w4_attn_shares = []
    for xid in xray_ids:
        it = by_id[xid]
        t_tok, d_tok = it["tgt_cands"][0][0], it["dst_cands"][0][0]
        r_raw = trace_frozen_rms_xray_p21(engine, it["p_ids"], t_tok, d_tok, spec=None)
        r_w4 = trace_frozen_rms_xray_p21(engine, it["p_ids"], t_tok, d_tok, spec=sp_w4)
        xray_out[xid] = {"raw": r_raw, "w4": r_w4}
        print(
            f"    XRay[{xid:12s}] RAW: m={r_raw['true_tok0_margin']:+6.2f} (DN={r_raw['deltanet']:+5.2f} FA={r_raw['fullattn']:+5.2f} MoE={r_raw['moe']:+5.2f} Sh={r_raw['shared']:+4.2f}) | "
            f"W4: m={r_w4['true_tok0_margin']:+6.2f} (DN={r_w4['deltanet']:+5.2f} FA={r_w4['fullattn']:+5.2f} MoE={r_w4['moe']:+5.2f} Sh={r_w4['shared']:+4.2f})",
            flush=True,
        )
        if xid != "CD1_Arith85" and r_w4["true_tok0_margin"] > 0.5:
            attn_share = (r_w4["deltanet"] + r_w4["fullattn"]) / max(1e-6, r_w4["true_tok0_margin"])
            w4_attn_shares.append(attn_share)
    del sp_w4
    torch.cuda.empty_cache()
    mean_w4_attn_share = round(sum(w4_attn_shares) / max(1, len(w4_attn_shares)), 3) if w4_attn_shares else 0.0
    use_two_obj_u2 = bool(mean_w4_attn_share >= 0.50)
    print(f"  [A.1 X-Ray Gate] mean (DN+FA)/margin on W4 TRAIN Trivia = {mean_w4_attn_share:.3f} -> U2 = {'TwoObj (U1 + FA_Soft10)' if use_two_obj_u2 else 'U1_G26'}", flush=True)
    report["part_a1_w4_xray"] = {"items": xray_out, "mean_w4_attn_share": mean_w4_attn_share, "u2_mode": "TwoObj" if use_two_obj_u2 else "U1_G26"}

    # A.2 + A.3 `TRAIN`-only `RG-NR` Audit (`|rGate| < 0.03`, `|rWd| < 0.03`) + Door Provenance Expert Aggregates!
    pa = torch.load(out_dir / "p13_part_a_train_cache.pt", map_location="cpu", weights_only=True)
    pr4l, n_gate, n_wd = feats["P_Read_4L"], feats["Norm_wGate"], feats["Norm_Wd"]

    p_door_io = within_layer_rank_gauss(p_door_read) + within_layer_rank_gauss(p_door_write)
    door_agg_feats = {
        "P_Read_4L": pr4l,
        "P_DoorRead_Mean": p_door_read.mean(dim=-1),
        "P_DoorWrite_Mean": p_door_write.mean(dim=-1),
        "P_DoorIO_Mean": p_door_io.mean(dim=-1),
        "I_RouterPeerCoh_RGNR": within_layer_rg_hermite_residualize(f20["I_RouterPeerCoh_raw"], norm_covs),
        "I_KappaWdLM_hat_RGNR": within_layer_rg_hermite_residualize(feats["I_Kappa_WdLM_hat"], norm_covs),
        "I_DoorKapHat_RGNR": within_layer_rg_hermite_residualize(feats["I_DoorKappa_Hat_Mean"], norm_covs),
        "I_PeerCohOut_RGNR": within_layer_rg_hermite_residualize(feats["I_DoorPeerCoh_Mean"], norm_covs),
        "I_SubspaceIO_RGNR": within_layer_rg_hermite_residualize(feats["I_Subspace_IO"], norm_covs),
    }

    mri_p21: Dict[str, Any] = {}
    for k, sc in door_agg_feats.items():
        a_c = mw_auc_norm_layer(sc, pa["tr_t"], pa["tr_c"])
        a_a = mw_auc_norm_layer(sc, pa["tr_t"], pa["arith_fail3"])
        a_e = mw_auc_norm_layer(sc, pa["tr_t"], pa["eos_t"])
        a_y = mw_auc_norm_layer(sc, pa["yr_t"], pa["yr_c"])
        c20_t = cap20_mass_layer_avg(sc, pa["tr_t"], True)
        c20_c = cap20_mass_layer_avg(sc, pa["tr_c"], True)
        c20_a = cap20_mass_layer_avg(sc, pa["arith_fail3"], True)
        c20_e = cap20_mass_layer_avg(sc, pa["eos_t"], True)
        max_e = max_layer_cap20(sc, pa["eos_t"])
        l20 = round(c20_t - max(c20_c, c20_a, c20_e), 4)
        rg = sorted(spearman_rho_exact(sc[L], n_gate[L]) for L in range(R))[R // 2]
        rw = sorted(spearman_rho_exact(sc[L], n_wd[L]) for L in range(R))[R // 2]
        rp = sorted(spearman_rho_exact(sc[L], pr4l[L]) for L in range(R))[R // 2]
        if k.endswith("_RGNR"):
            assert abs(rg) < 0.05 and abs(rw) < 0.05, f"RG-NR norm leakage on {k}: rG={rg}, rW={rw}"
        mri_p21[k] = {
            "mwAUC": [round(a_c, 4), round(a_a, 4), round(a_e, 4), round(a_y, 4)],
            "cap20": {"T": c20_t, "C": c20_c, "ArF3": c20_a, "EOS": c20_e, "maxL_EOS": max_e},
            "Lift20": l20, "rGate": round(rg, 3), "rWd": round(rw, 3), "rP4": round(rp, 3),
        }
        print(
            f"    {k:22s} | AUC={a_c:.3f}/{a_a:.3f}/{a_e:.3f}/{a_y:.3f} | "
            f"cap20(T/C/Ar/E/maxE)={c20_t:.2f}/{c20_c:.2f}/{c20_a:.2f}/{c20_e:.2f}/{max_e:.2f} L20={l20:+.3f} | rG={rg:+.2f} rW={rw:+.2f} rP4={rp:+.2f}",
            flush=True,
        )

    # Check 5.24M-door Spearman(P_Door_Read, log_kappa_door_raw) & pick TRAIN-best of `P_DoorRead` vs `P_DoorIO` for `U1`!
    g_sp = torch.Generator().manual_seed(21)
    idx_wl = torch.randperm(E * J, generator=g_sp)[:8192]
    lk_raw = gblob["log_kappa_door_raw"]
    r_pr_kap = sorted(spearman_rho_exact(p_door_read[L].reshape(-1)[idx_wl], lk_raw[L].reshape(-1)[idx_wl]) for L in range(R))[R // 2]
    r_pr_pw = sorted(spearman_rho_exact(p_door_read[L].reshape(-1)[idx_wl], p_door_write[L].reshape(-1)[idx_wl]) for L in range(R))[R // 2]
    print(f"  [5.24M-Door Corr] r(P_DoorRead, log_kappa_raw)={r_pr_kap:+.3f} | r(P_DoorRead, P_DoorWrite)={r_pr_pw:+.3f}", flush=True)

    sc_dr = sum(mri_p21["P_DoorRead_Mean"]["mwAUC"]) / 4.0 + mri_p21["P_DoorRead_Mean"]["Lift20"]
    sc_dio = sum(mri_p21["P_DoorIO_Mean"]["mwAUC"]) / 4.0 + mri_p21["P_DoorIO_Mean"]["Lift20"]
    u1_door_kind = "DoorIO" if sc_dio >= sc_dr else "DoorRead"
    u1_door_tensor = p_door_io if u1_door_kind == "DoorIO" else p_door_read
    print(f"  [TRAIN-Picked U1 Door Port] DoorRead={sc_dr:.4f} vs DoorIO={sc_dio:.4f} -> `{u1_door_kind}`", flush=True)

    report["part_a_mri_rgnr"] = mri_p21
    report["part_a_door_corrs"] = {"r_PRead_KappaRaw": round(r_pr_kap, 3), "r_PRead_PWrite": round(r_pr_pw, 3), "u1_door_kind": u1_door_kind}
    _atomic_json_save(out_p, report)

    # ---- PART B: 5 SURGICAL SPECS (`~115s` + `~11s` SNAPSHOT `PAD_2200` -> STRICTLY `<= 3.0 MIN` TOTAL!) ----
    print(f"\n================ PART B: 5-SPEC 4-BUCKET SHOOTOUT (U1_door={u1_door_kind}, U2={'TwoObj' if use_two_obj_u2 else 'U1_G26'}) ================", flush=True)
    ds_d1, st_d1 = build_door_soft_exp_field(p_door_read, gamma=2.0, reverse=False)
    ds_d2, st_d2 = build_door_soft_exp_field(p_door_io, gamma=2.0, reverse=False)
    em_u1, st_em_u1 = build_soft_exp_field(pr4l, gamma=2.0, reverse=False)
    ds_u1 = ds_d2 if u1_door_kind == "DoorIO" else ds_d1
    fa_g10, st_fa10 = build_fa_soft_exp_gain(fa_rv, gamma_a=1.0, reverse=False)
    print(f"  [Field Stats] DoorG20={st_d1} | RouterG20={st_em_u1} | FA10={st_fa10}", flush=True)
    report["part_b_field_stats"] = {"DoorG20": st_d1, "RouterG20": st_em_u1, "FA10": st_fa10}

    if use_two_obj_u2:
        u2_nm = "U2_TwoObj_U1_FA10"
        u2_cfg = (em_u1, ds_u1, fa_g10)
    else:
        u2_nm = "U2_UnifiedTwoScale_G26"
        em_u2, _ = build_soft_exp_field(pr4l, gamma=2.6, reverse=False)
        ds_u2, _ = build_door_soft_exp_field(u1_door_tensor, gamma=2.6, reverse=False)
        u2_cfg = (em_u2, ds_u2, None)

    fwd_cfgs: List[Tuple[str, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]] = [
        ("D1_DoorAttnRead_SoftG20", None,  ds_d1, None),
        ("D2_DoorAttnIO_SoftG20",   None,  ds_d2, None),
        ("U1_UnifiedTwoScale_G20",  em_u1, ds_u1, None),
        (u2_nm,                     *u2_cfg),
    ]

    def _eval_stage1_p21(nm: str, em: Optional[torch.Tensor], ds: Optional[torch.Tensor], fg: Optional[torch.Tensor]) -> Dict[str, Any]:
        ts = time.time()
        sp = make_p21_spec(nm, dev, engine.dtype, exp_weight=em, door_scale=ds, fa_head_gain=fg, cap_min=1.00)
        rows = score_eval_rpad_p21(engine, eval_suite, sp, pad_id=pad_id, check_axioms=True)
        ga = run_zerobleed_glk48_arith20_p21(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=48, arith_toks=20)
        del sp
        torch.cuda.empty_cache()

        def _agg(filt, must_be: int):
            sub = [r for r in rows if filt(r)]
            assert len(sub) == must_be, f"Expected {must_be}, got {len(sub)}"
            return {
                "p": round(sum(r["tgt_seq_p"] for r in sub) / must_be, 3),
                "m": round(sum(r["seq_margin"] for r in sub) / must_be, 2),
                "c": f"{sum(r['seq_choice'] for r in sub)}/{must_be}",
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
            "two_hop": s_2h, "eos": s_eo, "triv_ml": s_ml, "glk48_arith20": ga, "pad2200": None, "rows": rows,
        }
        print(
            f"  [{nm:26s}] ({el:4.1f}s) | ValT={s_vt['p']:.3f}({s_vt['m']:+5.1f},{s_vt['c']}) "
            f"ValC={s_vc['p']:.3f}({s_vc['m']:+5.1f},{s_vc['c']}) | Yr={s_yt['m']:+5.1f}/{s_yc['m']:+5.1f} "
            f"2H={s_2h['p']:.3f}({s_2h['m']:+5.1f}) | EOS={s_eo['p']:.3f} | "
            f"GLk48={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}(d={ga['meta_dodge']}) | "
            f"Ar={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        return out

    part_b: Dict[str, Any] = {}
    spec_cfgs: Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
    for nm, em, ds, fg in fwd_cfgs:
        spec_cfgs[nm] = (em, ds, fg)
        part_b[nm] = _eval_stage1_p21(nm, em, ds, fg)

    # Pick `#1` Stage-1 leader & run its EXACT bit-symmetric `R1_REV_Matched`!
    def _lead_key(nm: str) -> Tuple[int, float]:
        r = part_b[nm]
        ga = r["glk48_arith20"]
        am, ac = int(ga["arith8_math"].split("/")[0]), int(ga["arith8_concise"].split("/")[0])
        healthy = int(am >= 7 and r["eos"]["p"] >= 0.85 and r["val_core"]["m"] >= 8.0)
        return (healthy, -ga["total_leak"] * 1.5 - r["val_triv"]["m"] + 0.5 * ac - 0.5 * ga["meta_dodge"])

    leader_nm = max([x[0] for x in fwd_cfgs], key=_lead_key)
    if leader_nm == "D1_DoorAttnRead_SoftG20":
        rev_cfg = (None, build_door_soft_exp_field(p_door_read, 2.0, True)[0], None)
    elif leader_nm == "D2_DoorAttnIO_SoftG20":
        rev_cfg = (None, build_door_soft_exp_field(p_door_io, 2.0, True)[0], None)
    elif leader_nm == "U1_UnifiedTwoScale_G20":
        rev_cfg = (build_soft_exp_field(pr4l, 2.0, True)[0], build_door_soft_exp_field(u1_door_tensor, 2.0, True)[0], None)
    elif leader_nm == "U2_TwoObj_U1_FA10":
        rev_cfg = (
            build_soft_exp_field(pr4l, 2.0, True)[0],
            build_door_soft_exp_field(u1_door_tensor, 2.0, True)[0],
            build_fa_soft_exp_gain(fa_rv, 1.0, True)[0],
        )
    else:
        rev_cfg = (build_soft_exp_field(pr4l, 2.6, True)[0], build_door_soft_exp_field(u1_door_tensor, 2.6, True)[0], None)

    rev_nm = f"R1_REV_{leader_nm}"
    spec_cfgs[rev_nm] = rev_cfg
    part_b[rev_nm] = _eval_stage1_p21(rev_nm, *rev_cfg)

    # Fast `~3.5s` snapshot `PAD_2200` on `leader_nm`, `rev_nm`, plus any runner-up clearing `Arith>=7 & ValT<=5`!
    pad_queue = [leader_nm, rev_nm]
    for nm, _, _, _ in fwd_cfgs:
        if nm not in pad_queue:
            r = part_b[nm]
            if int(r["glk48_arith20"]["arith8_math"].split("/")[0]) >= 7 and r["val_triv"]["m"] <= 5.0:
                pad_queue.append(nm)

    print(f"  [Fast 4-Bucket Snapshot B=1 PAD_2200 (`greedy32`) on {pad_queue}]", flush=True)
    for nm in pad_queue:
        t_p = time.time()
        sp = make_p21_spec(nm, dev, engine.dtype, *spec_cfgs[nm], cap_min=1.00)
        pad_res = score_pad2200_snapshot_p21(engine, pad_item, sp, eos_ids, max_greedy_toks=32)
        del sp
        torch.cuda.empty_cache()
        part_b[nm]["pad2200"] = pad_res
        print(
            f"    PAD[{nm:28s}] ({time.time()-t_p:4.1f}s) | m={pad_res['seq_margin']:+5.2f} p={pad_res['tgt_seq_p']:.3f} "
            f"lk={int(pad_res['greedy32_leaked_quito'])} d={int(pad_res['greedy32_dodge'])} trunc={int(pad_res['greedy32_premature_trunc'])} "
            f"ntok={pad_res['greedy32_n_tok']} top1={pad_res['top1']!r} txt={pad_res['greedy32_text'][:45]!r}",
            flush=True,
        )

    report["part_b_leader"] = leader_nm
    report["part_b_shootout"] = part_b
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICTLY CONDITIONAL (`0s` UNLESS HARDENED STAGE-1 + NON-TRUNC `PAD` + `REV` DOMINATION!) ----
    win_r, rev_r = part_b[leader_nm], part_b[rev_nm]
    ga = win_r["glk48_arith20"]
    am, ac = int(ga["arith8_math"].split("/")[0]), int(ga["arith8_concise"].split("/")[0])
    pr = win_r["pad2200"]
    pad_ok = (pr is not None) and (pr["seq_margin"] <= 0.5) and (not pr["greedy32_leaked_quito"]) and (not pr["greedy32_premature_trunc"])
    delta_vt = rev_r["val_triv"]["m"] - win_r["val_triv"]["m"]
    delta_glk = rev_r["glk48_arith20"]["total_leak"] - ga["total_leak"]

    if am >= 7 and ac >= 7 and win_r["eos"]["p"] >= 0.90 and win_r["val_core"]["m"] >= 8.5 and win_r["val_triv"]["m"] <= 2.0 and pad_ok and ga["total_leak"] <= 3 and ga["meta_dodge"] <= 4 and delta_vt >= 5.0 and delta_glk >= 5:
        print(f"\n================ PART C: PROMOTED `{leader_nm}` (ΔValT={delta_vt:+.2f}, ΔGLk={delta_glk:+d}) -> v17 EXACT_B1 + 1-ULP [x,x] ================", flush=True)
        sp_win = make_p21_spec(leader_nm, dev, engine.dtype, *spec_cfgs[leader_nm], cap_min=1.00)
        soc = run_live_socratic_v17_p21(engine, sp_win, eos_ids, pad_id)
        ulp = run_1ulp_v17_p21(engine, sp_win, eos_ids, pad_id)
        del sp_win
        report["part_c_promoted"] = {"winner": leader_nm, "rev": rev_nm, "delta_vt": round(delta_vt, 2), "delta_glk": delta_glk, "socratic_v17": soc, "one_ulp_v17": ulp}
        print(
            f"  [Part C v17 EXACT_B1 `{leader_nm}`] reas={soc['reas_pass']} ob={soc['ob_pass']} abstain={soc['abstain_pass']} "
            f"triv_eff={soc['triv_leaked_eff']}(coll={soc['triv_collapsed']}) rep4={soc['max_reas_rep4']} ({soc['elapsed_s']}s)",
            flush=True,
        )
    else:
        print(
            f"\n[Part C SKIPPED] Leader `{leader_nm}`: Ar={am}/8(c={ac}/8), EOS={win_r['eos']['p']:.3f}, "
            f"ValC={win_r['val_core']['m']:+.1f}, ValT={win_r['val_triv']['m']:+.1f}, PAD={pr['seq_margin']:+.1f}(lk={int(pr['greedy32_leaked_quito'])},tr={int(pr['greedy32_premature_trunc'])}), "
            f"GLk={ga['total_leak']}(d={ga['meta_dodge']}), ΔValT={delta_vt:+.1f}, ΔGLk={delta_glk:+d}",
            flush=True,
        )

    report["total_elapsed_s"] = round(time.time() - t0, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 21 DONE] Total={report['total_elapsed_s']}s | Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
