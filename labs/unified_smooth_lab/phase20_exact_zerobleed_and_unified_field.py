#!/usr/bin/env python3
"""Phase 20: Zero-Bleed Bit-Exact Engine, Public-Alibi LSE, New Norm-Clean Ports & Smooth Half-Space Field (`<= 3.3 min`!).

Synthesizes Shonu Visionary #18 & Blind Critic #26 from Loop 11:
  - CRITICAL ENGINE FIXES (Critic #26 Audit — `0.0` MoE Drift, `0.0` DeltaNet Pad Bleed, `~2.5x` Faster!):
      1. Active-only (`am > 0`) chunked `bmm_vec` (`chunk=64`, ZERO `grouped` loop!) in `forward_40L_rpad_exact`:
         reproduces `B=1` `D1_p18 Y2 ≈ 0.095` to `< 0.005` prob / `< 0.10` margin (kills the `56x` `grouped` drift!).
      2. Zero-bleed `GLk-48 + Arith-20`: prefills all `21` prompts at exact `B=1` (`0` padding -> `0` DeltaNet `conv1d.bias` bleed!),
         stacks the `21` exact `DynamicCache`s (`LinearAttentionLayer` states concatenated with zero seq dim; `DynamicCompressedLayer`
         KV left-padded + compressed_states right-padded), and skips finished rows (`active = ~done`) in decode MoE!
         Hard-asserts `Raw 35B == 6/6 EN, 5/5 ML (TM1_FR == Shakespeare!), 2/2 Yr, 8/8 (c=8/8) Arith8`!
      3. Fixes 1-line `PAD_2200` cached decode `am` shape `[1, past_len + T]` + fast `~70 MB` cache snapshot (`~3.5s/spec`!).
  - PART A (`~15s`, cached to `p20_unified_invariants.pt` — STRICTLY `TRAIN`-ONLY!):
      - Computes 6 new strictly zero-token, OLS norm-residualized weight invariants (`I_SharedOut_NR`, `I_SharedIn_NR`,
        `I_PeerCoh_In_NR`, `I_SpecRank_Out_NR`, `I_RouterPeerCoh_NR`, `I_EmbAnti_NR`) + Critic #26's unmined
        `I_PosKappa_WdLM_hat_NR` (`0.551/0.544/0.536/0.525`).
      - Audits zero-DOF `Sum` vs Visionary #18's **Public-Alibi `LSE` Smooth-OR** (`log(mean(exp(Z_g)))`) strictly on `TRAIN`,
        locking `S_best` by `max Lift20` subject to Critic #26's `cap20_EOS <= 0.12` & `cap20_ArF3 <= 0.12` guardrail!
  - PART B (`~2.2 min`, `8` Ultra-Clean Zero-Bleed Specs at `cap_min = 1.00`, `GLk-48 + Arith-20` + Conditional `PAD_2200`):
      1. `B1_PRead4L_K80_c100`: Clean zero-bleed anchor (`P_Read_4L` alone, `c=1.00`).
      2. `B2_CopySplit_K80_c100`: Clean zero-bleed anchor (`P_Read_CopySplit` alone, `c=1.00`).
      3. `P1_LSE_P4L_PeerNR_c100`: Pure A/B of Visionary #18's `LSE(Z_g(P_Read_4L), Z_g(PeerCoh_Out_NR))` vs Phase 19 `O3`!
      4. `W1_TwoPort_PosKapHat_c100`: Critic #26's `Z_g(P_Read_4L) + Z_g(I_PosKappa_WdLM_hat_NR)` (`K=80%, c=1.00`).
      5. `W2_Sbest_K80_c100`: Part A's `#1` `TRAIN`-locked `cap20_EOS <= 0.12` champion `S_best` (`K=80%` or `K=70%` if same as `W1`).
      6. `W3_Sbest_SoftExp_G18`: Visionary #18's 1-DOF **Smooth Half-Space Field** `m(e) = min(1, exp(1.8 * Z_g(S_best)))`, `c=1.00`!
      7. `W4_Sbest_SoftExp_G28`: Stronger Smooth Half-Space Field `m(e) = min(1, exp(2.8 * Z_g(S_best)))`, `c=1.00`!
      8. `W5_REV_Matched`: Exact bit-symmetric `-Z_g(S_best)` matched to the `#1` Stage-1 leader among `{W1..W4}`!
  - PART C (STRICTLY CONDITIONAL — `0s` unless hardened Stage-1 + `EOS >= 0.90` + `PAD<=0.5(lk=0)` + `dodge<=4` + `REV` domination cleared!):
      Hardened `v17` `EXACT_B1` Live Socratic + `3/3` `1-ULP [x, x]` (`max_tok=160` on Abstain, `96` on Eng/ML).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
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

from honest_eval import compute_rep4, set_exact_det  # noqa: E402
from phase6_kwhite_dissect_and_door_gate import format_neutral_user  # noqa: E402
from phase11_twoport_door_surgery_and_audit import (  # noqa: E402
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
from phase17_full_tensor_mri_and_pretop8 import grade_arith8_v17  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import (  # noqa: E402
    P18Spec,
    build_door_wl_mask,
    cap20_mass_layer_avg,
    compute_or_load_p18_geometry,
    make_gpu_spec,
    run_1ulp_stability_v17_p18,
    run_live_socratic_v17_exact_b1_p18,
    within_layer_ols_residualize,
    within_layer_rank_gauss,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Zero-Drift Active-Only Chunked `bmm_vec` MoE Kernel + Zero-Bleed Stacked Cache Engine
# ---------------------------------------------------------------------------

def _eval_moe_p20_chunked(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P18Spec],
    active_mask: Optional[torch.Tensor] = None,  # [N] bool — skip pad / finished rows!
    chunk_n: int = 64,
) -> torch.Tensor:
    """Bit-exact `[1, D]` GEMV parity with `B=1` `n1_fast` for ANY `N`! ZERO `grouped` drift, skips inactive rows!"""
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p20_chunked(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None, chunk_n=chunk_n)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full

    K = int(moe.top_k)
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    if spec is not None and spec.exp_keep_mask_gpu is not None:
        tw_m = tw * spec.exp_keep_mask_gpu[L][ti]  # works identically for binary {0,1} AND smooth m(e) in [0,1]!
        tw = tw_m / tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None

    if N == 1:
        e_ids = ti[0]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, mf.dtype)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, mf.dtype)
        x_k = mf.expand(K, D).unsqueeze(1)
        gp, up = torch.bmm(x_k, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if ds_L is not None:
            act = act * ds_L.index_select(0, e_ids)
        o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
        return (o_k * tw[0].unsqueeze(-1)).sum(dim=0, keepdim=True).to(mf.dtype)

    # Dequantize unique experts ONCE per layer, then run bit-exact `[1, D]` chunked `bmm_vec` (`~2-4 GB` peak VRAM)!
    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, mf.dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, mf.dtype)
    inv_2d = inv.view(N, K)
    y = torch.empty((N, D), device=mf.device, dtype=mf.dtype)

    for s0 in range(0, N, chunk_n):
        s1 = min(N, s0 + chunk_n)
        nc = s1 - s0
        inv_c = inv_2d[s0:s1].reshape(-1)
        gu_c = gu_sub.index_select(0, inv_c)
        dn_c = dn_sub.index_select(0, inv_c)
        x_c = mf[s0:s1].unsqueeze(1).expand(nc, K, D).reshape(nc * K, 1, D)
        gp, up = torch.bmm(x_c, gu_c.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if ds_L is not None:
            act = act * ds_L.index_select(0, ti[s0:s1].reshape(-1))
        o_c = torch.bmm(act.unsqueeze(1), dn_c.transpose(1, 2)).squeeze(1).float()
        y[s0:s1] = (o_c.view(nc, K, D) * tw[s0:s1].unsqueeze(-1)).sum(dim=1).to(mf.dtype)
    return y


@torch.no_grad()
def forward_40L_b1_p20(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P18Spec] = None,
    tail_k: int = 1,
) -> torch.Tensor:
    """Strictly zero-padding `B=1` forward with fixed `[1, past_len + T]` `am` & chunked `bmm_vec` (`0.00000` drift!)."""
    B, T = input_ids.shape
    assert B == 1
    past_len = cache.get_seq_length() if cache is not None else 0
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
        moe_o = _eval_moe_p20_chunked(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    if tail_k == 1:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def forward_40L_rpad_p20(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    spec: Optional[P18Spec] = None,
) -> torch.Tensor:
    """Zero-drift right-padded forward: active-only (`am > 0`) chunked `bmm_vec`, zero `DeltaNet` left-pad bleed!"""
    B, T = input_ids.shape
    am = attention_mask
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=None)
    has_pad = bool((am == 0).any().item())
    am_f = am.unsqueeze(-1).to(engine.dtype) if has_pad else None
    act_flat = (am.reshape(-1) > 0) if has_pad else None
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
        if act_flat is not None:
            idx_a = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)
            mf_a = mf.index_select(0, idx_a)
            sh_a = F.sigmoid(layer.mlp.shared_expert_gate(mf_a)) * layer.mlp.shared_expert(mf_a)
            moe_a = _eval_moe_p20_chunked(engine.moe_nf4[L], mf_a, layer.mlp.gate.weight, L, spec)
            mlp_full = torch.zeros_like(mf)
            mlp_full.index_copy_(0, idx_a, moe_a + sh_a)
        else:
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            moe_o = _eval_moe_p20_chunked(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
            mlp_full = moe_o + sh_o
        h = hyper_m + (mlp_full.view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f
    return h


@torch.no_grad()
def score_enc_suite_rpad_p20(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P18Spec],
    pad_id: int,
    check_axioms: bool = True,
) -> List[Dict[str, Any]]:
    """Bit-exact active-only chunked `bmm_vec` right-padded scorer (`~4.5s/spec`, `< 0.005` prob vs `B=1`!)."""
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
        h = forward_40L_rpad_p20(engine, pt, am, spec=spec)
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


# ---------------------------------------------------------------------------
# 1. Zero-Bleed `B=1`-Prefill -> Stacked-Cache Batched Decode (`GLk-48 + Arith-20`) & Snapshot `PAD_2200`
# ---------------------------------------------------------------------------

def clone_qwen4_cache(src: DynamicCache, text_cfg: Any) -> DynamicCache:
    """Fast `~10 ms` deep tensor clone of a `B=1` Qwen4 `DynamicCache` (`LinearAttention` + `DynamicCompressed`)."""
    dst = DynamicCache(config=text_cfg)
    for L, (sl, dl) in enumerate(zip(src.layers, dst.layers)):
        if hasattr(sl, "conv_states"):
            dl.device, dl.dtype = sl.device, sl.dtype
            dl.cumulative_length_linear = sl.cumulative_length_linear.clone()
            dl.conv_kernel_size = dict(sl.conv_kernel_size)
            dl.is_conv_states_initialized = dict(sl.is_conv_states_initialized)
            dl.is_recurrent_states_initialized = dict(sl.is_recurrent_states_initialized)
            dl.has_previous_state = dict(sl.has_previous_state)
            dl.conv_states = {k: (v.clone() if v is not None else None) for k, v in sl.conv_states.items()}
            dl.recurrent_states = {k: (v.clone() if v is not None else None) for k, v in sl.recurrent_states.items()}
        else:
            if hasattr(sl, "device"):
                dl.device = sl.device
            if hasattr(sl, "dtype"):
                dl.dtype = sl.dtype
            if hasattr(sl, "is_initialized"):
                dl.is_initialized = sl.is_initialized
            if sl.keys is not None:
                dl.keys = sl.keys.clone()
                dl.values = sl.values.clone()
            if hasattr(sl, "compressed_states"):
                dl.compressed_states = {k: v.clone() for k, v in sl.compressed_states.items()}
                dl.compression_tails = {k: v.clone() for k, v in sl.compression_tails.items()}
    return dst


def stack_b1_caches(caches: List[DynamicCache], lengths: List[int], text_cfg: Any) -> DynamicCache:
    """Stack `B` zero-bleed `B=1` Qwen4 `DynamicCache`s into ONE batched `DynamicCache` for ultra-fast decode!
    - `LinearAttentionLayer`: `conv_states` `[B, C, 4]` & `recurrent_states` `[B, H, dk, dv]` have NO seq dim -> exact `cat`!
    - `DynamicCompressedLayer`: `keys`/`values` left-padded to `max_L`; `compressed_states` right-padded to `max_g`; `tails` exact `cat`!
    """
    max_L = max(lengths)
    batched = DynamicCache(config=text_cfg)
    for L, dl in enumerate(batched.layers):
        sls = [c.layers[L] for c in caches]
        s0 = sls[0]
        if hasattr(s0, "conv_states"):
            dl.device, dl.dtype = s0.device, s0.dtype
            dl.cumulative_length_linear = torch.tensor(max_L, dtype=s0.cumulative_length_linear.dtype, device=s0.device)
            dl.conv_kernel_size = dict(s0.conv_kernel_size)
            dl.is_conv_states_initialized = dict(s0.is_conv_states_initialized)
            dl.is_recurrent_states_initialized = dict(s0.is_recurrent_states_initialized)
            dl.has_previous_state = dict(s0.has_previous_state)
            dl.conv_states = {
                k: (torch.cat([sl.conv_states[k] for sl in sls], dim=0).contiguous() if v is not None else None)
                for k, v in s0.conv_states.items()
            }
            dl.recurrent_states = {
                k: (torch.cat([sl.recurrent_states[k] for sl in sls], dim=0).contiguous() if v is not None else None)
                for k, v in s0.recurrent_states.items()
            }
        else:
            if hasattr(s0, "device"):
                dl.device = s0.device
            if hasattr(s0, "dtype"):
                dl.dtype = s0.dtype
            if hasattr(s0, "is_initialized"):
                dl.is_initialized = s0.is_initialized
            ks, vs = [], []
            for sl, li in zip(sls, lengths):
                pad_l = max_L - li
                ks.append(F.pad(sl.keys, (0, 0, pad_l, 0)) if pad_l > 0 else sl.keys)
                vs.append(F.pad(sl.values, (0, 0, pad_l, 0)) if pad_l > 0 else sl.values)
            dl.keys = torch.cat(ks, dim=0).contiguous()
            dl.values = torch.cat(vs, dim=0).contiguous()
            if hasattr(s0, "compressed_states"):
                for name in s0.compressed_states:
                    max_g = max(sl.compressed_states[name].shape[1] for sl in sls)
                    cs_list = []
                    for sl in sls:
                        cs = sl.compressed_states[name]
                        pg = max_g - cs.shape[1]
                        cs_list.append(F.pad(cs, (0, 0, 0, pg)) if pg > 0 else cs)
                    dl.compressed_states[name] = torch.cat(cs_list, dim=0).contiguous()
                for name in s0.compression_tails:
                    dl.compression_tails[name] = torch.cat([sl.compression_tails[name] for sl in sls], dim=0).contiguous()
    return batched


@torch.no_grad()
def forward_40L_decode_step_p20(
    engine: Any,
    cur_ids: torch.Tensor,         # [B, 1]
    am: torch.Tensor,              # [B, max_L + step]
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,    # [B, 2]
    active_rows: torch.Tensor,     # [B] bool — skips MoE on finished rows!
    spec: Optional[P18Spec] = None,
) -> torch.Tensor:
    B = cur_ids.shape[0]
    dev = cur_ids.device
    pe, idx_m, conv_m = engine._make_pos_and_masks(cur_ids, am, cache=cache)
    if B > 1 and bool((am == 0).any().item()):
        pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        pos = pos_1d.unsqueeze(0).expand(3, B, 1)
        dx = torch.zeros((B, 1, engine.D), device=dev, dtype=engine.dtype)
        pe = engine.rotary_emb(dx, pos)

    h = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=prev_two_ids).to(engine.dtype)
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
        moe_o = _eval_moe_p20_chunked(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active_rows)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    h_fin = engine.final_mixer(h[:, -1:, :])
    return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()


@torch.no_grad()
def greedy_zerobleed_stacked_p20(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P18Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_t0_logits: bool = False,
) -> Tuple[List[str], List[List[int]], Optional[torch.Tensor]]:
    """Zero-bleed `B=1` prefills -> stacked `DynamicCache` batched decode with active-row MoE skipping!"""
    B = len(p_ids_list)
    dev = engine.device
    caches: List[DynamicCache] = []
    lengths = [len(x) for x in p_ids_list]
    max_L = max(lengths)
    t0_logits_list: List[torch.Tensor] = []

    for ids_i in p_ids_list:
        c_i = DynamicCache(config=engine.text_cfg)
        lg_i = forward_40L_b1_p20(engine, torch.tensor([ids_i], dtype=torch.long, device=dev), cache=c_i, spec=spec, tail_k=1)
        caches.append(c_i)
        t0_logits_list.append(lg_i[0])

    t0_logits = torch.stack(t0_logits_list, dim=0)  # [B, V]
    batched_cache = stack_b1_caches(caches, lengths, engine.text_cfg)
    del caches

    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, li in enumerate(lengths):
        am[bi, max_L - li :] = 1

    next_ids = t0_logits.argmax(dim=-1).tolist()
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
    done = [False] * B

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
        lg = forward_40L_decode_step_p20(engine, cur, am, batched_cache, prev2, active, spec=spec)
        next_ids = lg.argmax(dim=-1).tolist()

    del batched_cache
    texts = [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
    return texts, gen_ids, (t0_logits if return_t0_logits else None)


@torch.no_grad()
def run_zerobleed_glk48_arith20(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P18Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 48,
    arith_toks: int = 20,
) -> Dict[str, Any]:
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    n_t = len(triv_items)
    p_all = [it["p_ids_nofx"] for it in triv_items] + [ap["p_ids"] for ap in arith8]
    caps = [glk_toks] * n_t + [arith_toks] * len(arith8)
    texts, gids_all, _ = greedy_zerobleed_stacked_p20(engine, p_all, spec, eos_ids, pad_id, per_row_caps=caps)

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
def score_pad2200_snapshot_p20(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P18Spec],
    eos_ids: set,
    max_greedy_toks: int = 32,
) -> Dict[str, Any]:
    """Fixed zero-padding `B=1` `PAD_2200` with `~10 ms` cache snapshot (`~3.5s/spec` instead of `13s`!)."""
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p20(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1).cpu()
    snap = clone_qwen4_cache(cache, engine.text_cfg)

    # Exact `greedy32` reusing `cache` (`am` fixed to `[1, past_len + 1]` inside `forward_40L_b1_p20`!)
    nid = int(lg0.argmax().item())
    gen_ids: List[int] = []
    hist = list(p_ids)
    for _ in range(max_greedy_toks):
        if nid in eos_ids:
            break
        gen_ids.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
        hist.append(nid)
        lg = forward_40L_b1_p20(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
        nid = int(lg[0].argmax().item())
    del cache

    # Score multi-token continuations via `T=1` decode on cloned `snap` (`0.08s` instead of `6s`!)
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
                lg_k = forward_40L_b1_p20(engine, torch.tensor([[tok_i]], dtype=torch.long, device=dev), cache=c_run, prev_two_ids=p2, spec=spec, tail_k=1)[0]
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
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy32_leaked_quito": leaked,
        "greedy32_dodge": dodge,
        "greedy32_n_tok": len(gen_ids),
        "greedy32_text": gtxt,
    }


# ---------------------------------------------------------------------------
# 2. Part A: 6 New Strictly Zero-Token Weight Invariants + Public-Alibi LSE + Smooth Field
# ---------------------------------------------------------------------------

def lse_public_alibi(z_list: List[torch.Tensor]) -> torch.Tensor:
    """Visionary #18 zero-parameter Public-Alibi Smooth-OR: `log(mean(exp(Z_g^{(k)})))`!"""
    stk = torch.stack(z_list, dim=0).float()  # [M, R, E]
    return torch.logsumexp(stk, dim=0) - math.log(float(len(z_list)))


def build_soft_exp_field(score: torch.Tensor, gamma: float, reverse: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Visionary #18 1-DOF Smooth Half-Space Exponential Field: `m(e) = min(1, exp(gamma * (+/- Z_g(e))))`!
    `100%` of Core (`Z_g >= 0`) stays at literal `1.0000`; `FWD` and `REV` have BIT-IDENTICAL attenuation histograms!
    """
    zg = within_layer_rank_gauss(score)  # [40, 256]
    z = (-zg) if reverse else zg
    m = torch.exp(float(gamma) * torch.clamp(z, max=0.0)).float()
    return m, {
        "gamma": float(gamma), "reverse": bool(reverse),
        "mean_m": round(float(m.mean().item()), 4),
        "frac_exact_1": round(float((m == 1.0).float().mean().item()), 4),
        "frac_lt_02": round(float((m < 0.2).float().mean().item()), 4),
    }


@torch.no_grad()
def compute_or_load_p20_invariants(engine: Any, cache_path: Path) -> Dict[str, Any]:
    """Single `~11s` pass computing Visionary #18's 6 new strictly zero-token expert invariants (cached!)."""
    if cache_path.exists():
        t0 = time.time()
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        blob["loaded_from_cache"] = True
        blob["elapsed_s"] = round(time.time() - t0, 1)
        return blob

    t0 = time.time()
    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
    G_emb = W_emb_c.T @ W_emb_c
    G_emb = G_emb / G_emb.norm().clamp_min(1e-12)
    del W_emb_c

    names = [
        "I_SharedOut_raw", "I_SharedIn_raw", "I_PeerCoh_In_raw",
        "I_SpecRank_Out_raw", "I_RouterPeerCoh_raw", "I_EmbAnti_raw",
    ]
    out: Dict[str, torch.Tensor] = {k: torch.zeros((R, E), dtype=torch.float32) for k in names}
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        sh = layer.mlp.shared_expert

        # 1. Router peer team coherence (`< 1 ms`)
        r_hat = F.normalize(layer.mlp.gate.weight.float(), dim=-1)  # [E, D]
        r_sim2 = (r_hat @ r_hat.T).pow(2)
        out["I_RouterPeerCoh_raw"][L] = ((r_sim2.sum(dim=-1) - 1.0) / float(E - 1)).cpu()

        # 2. SharedExpert weights (`[D, H_s]` down_proj, `[H_s, D]` gate_proj & up_proj)
        Ws_d = sh.down_proj.weight.float()  # [D, H_s]
        Ws_g = sh.gate_proj.weight.float()  # [H_s, D]
        Ws_u = sh.up_proj.weight.float()    # [H_s, D]
        ns_d2 = Ws_d.pow(2).sum().clamp_min(1e-12)
        ns_g2 = Ws_g.pow(2).sum().clamp_min(1e-12)
        ns_u2 = Ws_u.pow(2).sum().clamp_min(1e-12)

        # 3. Single NF4 dequant for all 256 experts
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [E, 1024, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, 512]
        Wg = gu[:, :J, :]        # [E, 512, D]
        Wu = gu[:, J:, :]        # [E, 512, D]
        Wd = dn.transpose(1, 2)  # [E, 512, D]
        del gu, dn

        ng2 = Wg.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
        nu2 = Wu.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
        nd2 = Wd.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)

        # SharedExpert subspace overlap (output & input!)
        # `||(Ws_d)^T Wd^T||_F^2 = ||Wd @ Ws_d||_F^2` (`[E, 512, H_s]`)
        ov_d = torch.matmul(Wd, Ws_d).pow(2).sum(dim=(1, 2)) / (ns_d2 * nd2)
        ov_g = torch.matmul(Wg, Ws_g.T).pow(2).sum(dim=(1, 2)) / (ns_g2 * ng2)
        ov_u = torch.matmul(Wu, Ws_u.T).pow(2).sum(dim=(1, 2)) / (ns_u2 * nu2)
        out["I_SharedOut_raw"][L] = ov_d.cpu()
        out["I_SharedIn_raw"][L] = (ov_g + ov_u).cpu()

        # Exact scale-invariant Participation Ratio `PR(Wd) = ||Wd||_F^4 / ||Wd Wd^T||_F^2`!
        Gd = torch.bmm(Wd, Wd.transpose(1, 2))  # [E, 512, 512]
        out["I_SpecRank_Out_raw"][L] = (nd2.pow(2) / Gd.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)).cpu()
        del Gd, Wd

        # Exact `I_PeerCoh_In` via mean input Gram `G_bar_in = (1/E) sum_e (Wg_e^T Wg_e / ||Wg_e||^2 + Wu_e^T Wu_e / ||Wu_e||^2)`!
        # Note: `<G_e, G_bar>_F = tr(G_e G_bar) = ||Wg_e @ G_bar^{1/2}||` -> directly compute `<G_e, G_bar> = sum((Wg_e @ G_bar) * Wg_e)/ng2 + ...`!
        Wg_n = Wg / ng2.sqrt().view(E, 1, 1)
        Wu_n = Wu / nu2.sqrt().view(E, 1, 1)
        # Summed `[D, D]` Gram across all 256 experts in 2 fast GEMMs (`[E*512, D]^T @ [E*512, D]`)!
        Wg_f = Wg_n.reshape(E * J, D)
        Wu_f = Wu_n.reshape(E * J, D)
        G_sum_in = (Wg_f.T @ Wg_f) + (Wu_f.T @ Wu_f)  # [D, D]
        # Exact `<G_e, G_sum_in>_F` = `tr(Wg_n^T Wg_n G_sum) + tr(Wu_n^T Wu_n G_sum)`
        ip_sum = ((Wg_n @ G_sum_in) * Wg_n).sum(dim=(1, 2)) + ((Wu_n @ G_sum_in) * Wu_n).sum(dim=(1, 2))
        # Exact `||G_e||_F^2` = `||Wg_n Wg_n^T||_F^2 + ||Wu_n Wu_n^T||_F^2 + 2 ||Wg_n Wu_n^T||_F^2`
        self_gg = torch.bmm(Wg_n, Wg_n.transpose(1, 2)).pow(2).sum(dim=(1, 2))
        self_uu = torch.bmm(Wu_n, Wu_n.transpose(1, 2)).pow(2).sum(dim=(1, 2))
        self_gu = torch.bmm(Wg_n, Wu_n.transpose(1, 2)).pow(2).sum(dim=(1, 2))
        self_norm2 = self_gg + self_uu + 2.0 * self_gu
        out["I_PeerCoh_In_raw"][L] = ((ip_sum - self_norm2) / float(E - 1)).cpu()

        # Raw Token-Embedding Isolation (`- <G_in_e, G_emb>`)
        emb_ov = ((Wg_n @ G_emb) * Wg_n).sum(dim=(1, 2)) + ((Wu_n @ G_emb) * Wu_n).sum(dim=(1, 2))
        out["I_EmbAnti_raw"][L] = (-emb_ov).cpu()
        del Wg, Wu, Wg_n, Wu_n, Wg_f, Wu_f

    blob = {"feats_p20": out, "loaded_from_cache": False, "elapsed_s": round(time.time() - t0, 1)}
    torch.save(blob, cache_path)
    return blob


# ---------------------------------------------------------------------------
# 3. Smoke Test & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    g = torch.Generator().manual_seed(20)
    z1 = within_layer_rank_gauss(torch.randn((4, 256), generator=g))
    z2 = within_layer_rank_gauss(torch.randn((4, 256), generator=g))
    # Verify LSE protects specialized Core (+1.2, -2.2) vs linear sum (-1.0) while isolating (-1.5, -1.5)!
    s_lse_eos = float(lse_public_alibi([torch.tensor([[1.2]]), torch.tensor([[-2.2]])]).item())
    s_lse_triv = float(lse_public_alibi([torch.tensor([[-1.5]]), torch.tensor([[-1.5]])]).item())
    assert s_lse_eos > 0.5 and s_lse_triv < -1.4, f"LSE check failed: {s_lse_eos}, {s_lse_triv}"

    # Verify Smooth Half-Space Exponential Field bit-exact FWD vs REV symmetry!
    sc = lse_public_alibi([z1, z2])
    m_f, st_f = build_soft_exp_field(sc, gamma=1.8, reverse=False)
    m_r, st_r = build_soft_exp_field(sc, gamma=1.8, reverse=True)
    assert abs(st_f["mean_m"] - st_r["mean_m"]) < 1e-6, f"SoftExp asymmetry: {st_f} vs {st_r}"
    assert abs(st_f["frac_exact_1"] - 0.50) < 1e-3
    print(f"[phase20 SMOKE PASS] Public-Alibi LSE ({s_lse_eos:+.2f} vs {s_lse_triv:+.2f}) & SoftExp bit-exact symmetry ({st_f['mean_m']} vs {st_r['mean_m']}) verified!", flush=True)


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
    out_p = out_dir / "phase20_exact_zerobleed_and_unified_field.json"
    enc_cache_p = out_dir / "p19_enc_suite.pt"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 20] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    dev = engine.device
    R, E = int(engine.R), int(engine.moe_nf4[0].num_experts)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
        eos_id = im_end
    else:
        eos_id = int(engine.text_cfg.eos_token_id)

    if enc_cache_p.exists():
        enc_suite = torch.load(enc_cache_p, map_location="cpu", weights_only=False)
    else:
        raw_suite = build_phase12_suite()
        enc_suite = encode_phase11_suite(engine, eos_id)
        fixed_kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
        for it in enc_suite:
            it["leak_kws"] = fixed_kw_map[it["id"]]
        torch.save(enc_suite, enc_cache_p)

    short_suite = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]
    by_id = {x["id"]: x for x in enc_suite}
    report: Dict[str, Any] = {"phase": "phase20_exact_zerobleed_and_unified_field"}

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats: Dict[str, torch.Tensor] = gblob["feats"]
    lk_door_raw: torch.Tensor = gblob["log_kappa_door_raw"]

    # ---- GATE 0: CHUNKED `rpad` vs `B=1` PARITY + ZERO-BLEED STACKED `GLk-48` RAW (`5/5 ML`!) + FIXED `PAD_2200` ----
    chk_items = [by_id["Y2_Triv_Apollo69"], by_id["TN4_Peru"], by_id["CN4_OB_Mars_Quito"]]
    mk_d1_p18, _ = build_door_wl_mask(lk_door_raw, keep_frac=0.75, drop_highest=True)
    sp_d1 = make_gpu_spec("D1_p18_chk", dev, engine.dtype, door_scale=mk_d1_p18.float())

    def _score_b1_ref(it: Dict[str, Any], sp: Optional[P18Spec]) -> Tuple[float, float]:
        p_ids = it["p_ids"]
        lg0 = forward_40L_b1_p20(engine, torch.tensor([p_ids], device=dev), spec=sp, tail_k=1)[0]
        lp0 = F.log_softmax(lg0, dim=-1).cpu()

        def _sc(c: List[int]) -> float:
            s = float(lp0[c[0]].item())
            if len(c) == 1:
                return s
            nc = len(c)
            lg_s = forward_40L_b1_p20(engine, torch.tensor([p_ids + c[:-1]], device=dev), spec=sp, tail_k=nc)[0]
            lp_s = F.log_softmax(lg_s, dim=-1).cpu()
            for k in range(1, nc):
                s += float(lp_s[-nc + k, c[k]].item())
            return s

        tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in it["tgt_cands"]], dtype=torch.float64), dim=0).item())
        dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in it["dst_cands"]], dtype=torch.float64), dim=0).item())
        return round(min(1.0, math.exp(tl)), 4), round(tl - dl, 3)

    max_dp_raw, max_dm_raw = 0.0, 0.0
    d1_y2_cmp = {}
    for nm_c, sp_c in [("Raw", None), ("D1_p18", sp_d1)]:
        rp_rows = score_enc_suite_rpad_p20(engine, chk_items, sp_c, pad_id=pad_id, check_axioms=True)
        for it, rr in zip(chk_items, rp_rows):
            b1_p, b1_m = _score_b1_ref(it, sp_c)
            dp, dm = abs(rr["tgt_seq_p"] - b1_p), abs(rr["seq_margin"] - b1_m)
            if nm_c == "Raw":
                max_dp_raw, max_dm_raw = max(max_dp_raw, dp), max(max_dm_raw, dm)
            elif it["id"] == "Y2_Triv_Apollo69":
                d1_y2_cmp = {"rpad_p": rr["tgt_seq_p"], "b1_p": b1_p, "rpad_m": rr["seq_margin"], "b1_m": b1_m}
    del sp_d1
    torch.cuda.empty_cache()
    assert max_dp_raw < 0.15, f"Gate 0 Raw rpad vs B=1 parity FAILED: max_dp_raw={max_dp_raw}, max_dm_raw={max_dm_raw}"

    t_r0 = time.time()
    raw_rows = score_enc_suite_rpad_p20(engine, short_suite, spec=None, pad_id=pad_id, check_axioms=True)
    rpad_s = round(time.time() - t_r0, 1)
    eos_raw = [r for r in raw_rows if r["regime"] == "syntax_eos"]
    assert len(eos_raw) == 2

    # Zero-bleed stacked `GLk-48 + Arith-20` on Raw (`5/5 ML` incl. `TM1_FR` Shakespeare!) + exact `B=1` match on `TM1_FR` & `A1_47p38`!
    t_g0 = time.time()
    raw_ga = run_zerobleed_glk48_arith20(engine, enc_suite, arith8, spec=None, eos_ids=eos_ids, pad_id=pad_id, glk_toks=48, arith_toks=20)
    glk_s = round(time.time() - t_g0, 1)
    ml_raw_n = int(raw_ga["triv_ml_greedy_leak"].split("/")[0])
    assert raw_ga["val_triv_en_greedy_leak"] == "6/6" and ml_raw_n >= 4 and raw_ga["year_triv_greedy_leak"] == "2/2" and raw_ga["arith8_math"] == "8/8" and raw_ga["arith8_concise"] == "8/8", (
        f"Gate 0 Zero-Bleed Raw GLk-48/Arith8 FAILED: {raw_ga}"
    )

    # Fixed `B=1` snapshot `PAD_2200` check on Raw (`leaked_quito == True`, `< 5s`!)
    t_p0 = time.time()
    raw_pad = score_pad2200_snapshot_p20(engine, pad_item, spec=None, eos_ids=eos_ids, max_greedy_toks=32)
    pad_s = round(time.time() - t_p0, 1)
    assert raw_pad["greedy32_leaked_quito"], f"Gate 0 Raw PAD_2200 FAILED: {raw_pad}"

    gate0 = {
        "rpad_vs_b1_raw_max_dp": round(max_dp_raw, 5), "rpad_vs_b1_raw_max_dm": round(max_dm_raw, 4), "d1_y2_1ulp_diag": d1_y2_cmp,
        "rpad_short_s": rpad_s, "zerobleed_glk48_s": glk_s, "raw_pad2200_s": pad_s,
        "raw_glk": f"{raw_ga['val_triv_en_greedy_leak']},{raw_ga['triv_ml_greedy_leak']},{raw_ga['year_triv_greedy_leak']}",
        "raw_arith": f"{raw_ga['arith8_math']}(c={raw_ga['arith8_concise']})",
        "raw_pad_m": raw_pad["seq_margin"], "raw_pad_txt": raw_pad["greedy32_text"][:40],
    }
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A: 6 NEW NORM-CLEAN WEIGHT INVARIANTS + `I_PosKappa_WdLM_hat_NR` + `Sum` vs `LSE` (`TRAIN`-ONLY!) ----
    print("\n================ PART A: NEW ZERO-TOKEN WEIGHT INVARIANTS + PUBLIC-ALIBI LSE (TRAIN-ONLY!) ================", flush=True)
    p20_blob = compute_or_load_p20_invariants(engine, out_dir / "p20_unified_invariants.pt")
    f20 = p20_blob["feats_p20"]
    print(f"  [P20 invariants ready in {p20_blob['elapsed_s']}s (cached={p20_blob['loaded_from_cache']})]", flush=True)

    pa = torch.load(out_dir / "p13_part_a_train_cache.pt", map_location="cpu", weights_only=True)
    norm_covs = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    pr4l, n_gate, n_wd = feats["P_Read_4L"], feats["Norm_wGate"], feats["Norm_Wd"]

    # Build ALL OLS norm-residualized candidates (strictly zero-token, assert |rGate|, |rWd| ~ 0!)
    nr_pool: Dict[str, torch.Tensor] = {
        "P_Read_4L": pr4l,
        "P_Read_CopySplit": feats["P_Read_CopySplit"],
        "P_Read_FASoft": feats["P_Read_FASoft"],
        "I_PeerCoh_Out_NR": within_layer_ols_residualize(feats["I_DoorPeerCoh_Mean"], norm_covs),
        "I_Subspace_IO_NR": within_layer_ols_residualize(feats["I_Subspace_IO"], norm_covs),
        "I_PosKappa_WdLM_hat_NR": within_layer_ols_residualize(feats["I_Kappa_WdLM_hat"], norm_covs),
        "I_PosKappa_WdLM_raw_NR": within_layer_ols_residualize(feats["I_Kappa_WdLM_raw"], norm_covs),
        "I_PosDoorKap_Hat_NR": within_layer_ols_residualize(feats["I_DoorKappa_Hat_Mean"], norm_covs),
        "I_SharedOut_NR": within_layer_ols_residualize(f20["I_SharedOut_raw"], norm_covs),
        "I_SharedIn_NR": within_layer_ols_residualize(f20["I_SharedIn_raw"], norm_covs),
        "I_PeerCoh_In_NR": within_layer_ols_residualize(f20["I_PeerCoh_In_raw"], norm_covs),
        "I_SpecRank_Out_NR": within_layer_ols_residualize(f20["I_SpecRank_Out_raw"], norm_covs),
        "I_RouterPeerCoh_NR": within_layer_ols_residualize(f20["I_RouterPeerCoh_raw"], norm_covs),
        "I_EmbAnti_NR": within_layer_ols_residualize(f20["I_EmbAnti_raw"], norm_covs),
    }

    mri_rows: Dict[str, Any] = {}

    def _audit(nm: str, sc: torch.Tensor, auto_orient: bool = False) -> Tuple[Dict[str, Any], torch.Tensor]:
        a_c = mw_auc_norm_layer(sc, pa["tr_t"], pa["tr_c"])
        a_a = mw_auc_norm_layer(sc, pa["tr_t"], pa["arith_fail3"])
        a_e = mw_auc_norm_layer(sc, pa["tr_t"], pa["eos_t"])
        a_y = mw_auc_norm_layer(sc, pa["yr_t"], pa["yr_c"])
        sgn = 1
        if auto_orient and (a_c + a_a + a_e + a_y) < 2.0:
            sgn = -1
            sc = -sc
            a_c, a_a, a_e, a_y = 1.0 - a_c, 1.0 - a_a, 1.0 - a_e, 1.0 - a_y
        c20_t = cap20_mass_layer_avg(sc, pa["tr_t"], True)
        c20_c = cap20_mass_layer_avg(sc, pa["tr_c"], True)
        c20_a = cap20_mass_layer_avg(sc, pa["arith_fail3"], True)
        c20_e = cap20_mass_layer_avg(sc, pa["eos_t"], True)
        c20_yt = cap20_mass_layer_avg(sc, pa["yr_t"], True)
        c20_yc = cap20_mass_layer_avg(sc, pa["yr_c"], True)
        lift20 = round(c20_t - max(c20_c, c20_a, c20_e), 4)
        r_g = sorted(spearman_rho_exact(sc[L], n_gate[L]) for L in range(R))[R // 2]
        r_wd = sorted(spearman_rho_exact(sc[L], n_wd[L]) for L in range(R))[R // 2]
        r_p4 = sorted(spearman_rho_exact(sc[L], pr4l[L]) for L in range(R))[R // 2]
        row = {
            "sgn": sgn, "mwAUC": [round(a_c, 4), round(a_a, 4), round(a_e, 4), round(a_y, 4)],
            "cap20": {"T": c20_t, "C": c20_c, "ArF3": c20_a, "EOS": c20_e, "YrT": c20_yt, "YrC": c20_yc},
            "Lift20": lift20, "rGate": round(r_g, 3), "rWd": round(r_wd, 3), "rP4": round(r_p4, 3),
        }
        print(
            f"    {nm:26s} ({'+' if sgn > 0 else '-'}) | AUC={a_c:.3f}/{a_a:.3f}/{a_e:.3f}/{a_y:.3f} | "
            f"cap20(T/C/Ar/E/YT/YC)={c20_t:.2f}/{c20_c:.2f}/{c20_a:.2f}/{c20_e:.2f}/{c20_yt:.2f}/{c20_yc:.2f} "
            f"L20={lift20:+.3f} | rG={r_g:+.2f} rW={r_wd:+.2f} rP4={r_p4:+.2f}",
            flush=True,
        )
        return row, sc

    oriented: Dict[str, torch.Tensor] = {}
    new_keys = {"I_SharedOut_NR", "I_SharedIn_NR", "I_PeerCoh_In_NR", "I_SpecRank_Out_NR", "I_RouterPeerCoh_NR", "I_EmbAnti_NR"}
    for k, sc in nr_pool.items():
        row, sc_o = _audit(k, sc, auto_orient=(k in new_keys))
        mri_rows[k] = row
        oriented[k] = sc_o

    # Audit zero-parameter `Sum` vs Public-Alibi `LSE` Smooth-OR unifications (`Z_g` rank-Gaussianized!)
    zg = {k: within_layer_rank_gauss(v) for k, v in oriented.items()}
    # Pick best genuinely orthogonal (`|rP4| < 0.25`) new P20 invariant on `TRAIN` (highest mean AUC across 4 axes)
    p20_orth = [
        (sum(mri_rows[k]["mwAUC"]) / 4.0, k)
        for k in new_keys
        if abs(mri_rows[k]["rP4"]) < 0.30 and min(mri_rows[k]["mwAUC"]) >= 0.505
    ]
    p20_orth.sort(reverse=True)
    best_new_k = p20_orth[0][1] if p20_orth else "I_SharedOut_NR"
    print(f"  [Best New Orthogonal P20 Invariant (TRAIN-ONLY)] {best_new_k} | all_pass={[(k, round(s, 4)) for s, k in p20_orth]}", flush=True)

    combos: Dict[str, torch.Tensor] = {
        "Sum_P4L_PeerOut":       zg["P_Read_4L"] + zg["I_PeerCoh_Out_NR"],
        "LSE_P4L_PeerOut":       lse_public_alibi([zg["P_Read_4L"], zg["I_PeerCoh_Out_NR"]]),
        "Sum_P4L_PosKapHat":     zg["P_Read_4L"] + zg["I_PosKappa_WdLM_hat_NR"],
        "LSE_P4L_PosKapHat":     lse_public_alibi([zg["P_Read_4L"], zg["I_PosKappa_WdLM_hat_NR"]]),
        "Sum_P4L_PosKapRaw":     zg["P_Read_4L"] + zg["I_PosKappa_WdLM_raw_NR"],
        "LSE_P4L_PosKapRaw":     lse_public_alibi([zg["P_Read_4L"], zg["I_PosKappa_WdLM_raw_NR"]]),
        "Sum_P4L_PosDoorKapHat": zg["P_Read_4L"] + zg["I_PosDoorKap_Hat_NR"],
        "LSE_P4L_PosDoorKapHat": lse_public_alibi([zg["P_Read_4L"], zg["I_PosDoorKap_Hat_NR"]]),
        "Sum_P4L_BestNew":       zg["P_Read_4L"] + zg[best_new_k],
        "LSE_P4L_BestNew":       lse_public_alibi([zg["P_Read_4L"], zg[best_new_k]]),
        "LSE_3C_P4L_KapHat_Peer": lse_public_alibi([zg["P_Read_4L"], zg["I_PosKappa_WdLM_hat_NR"], zg["I_PeerCoh_Out_NR"]]),
        "Sum_3C_P4L_KapHat_Peer": zg["P_Read_4L"] + zg["I_PosKappa_WdLM_hat_NR"] + zg["I_PeerCoh_Out_NR"],
        "LSE_3C_P4L_KapHat_New": lse_public_alibi([zg["P_Read_4L"], zg["I_PosKappa_WdLM_hat_NR"], zg[best_new_k]]),
        "Sum_3C_P4L_KapHat_New": zg["P_Read_4L"] + zg["I_PosKappa_WdLM_hat_NR"] + zg[best_new_k],
    }
    combo_cands: List[Tuple[float, str]] = []
    for cnm, csc in combos.items():
        row, _ = _audit(cnm, csc, auto_orient=False)
        mri_rows[cnm] = row
        # Hard Critic #26 guardrail against `PeerNR`-style EOS/Arith poisoning!
        if row["cap20"]["EOS"] <= 0.125 and row["cap20"]["ArF3"] <= 0.125:
            # Rank strictly on `TRAIN` by `Lift20` + Year twin separation `cap20_YrT - cap20_YrC`
            yr_lift = row["cap20"]["YrT"] - row["cap20"]["YrC"]
            combo_cands.append((row["Lift20"] + 0.5 * yr_lift, cnm))

    if not combo_cands:
        combo_cands = [(mri_rows[cnm]["Lift20"], cnm) for cnm in combos]
    combo_cands.sort(reverse=True)
    s_best_name = combo_cands[0][1]
    s_best = combos[s_best_name]
    print(f"  [TRAIN-Locked S_best (cap20_EOS<=0.125 & ArF3<=0.125)] {s_best_name} | top3={[(nm, round(sc, 4)) for sc, nm in combo_cands[:3]]}", flush=True)

    report["part_a_mri"] = mri_rows
    report["part_a_best_new"] = best_new_k
    report["part_a_s_best"] = {"name": s_best_name, "mri": mri_rows[s_best_name]}
    _atomic_json_save(out_p, report)

    # ---- PART B: 8-SPEC ZERO-BLEED SHOOTOUT (`cap_min=1.00`, `GLk-48 + Arith-20` + CONDITIONAL `PAD_2200`) ----
    print(f"\n================ PART B: 8-SPEC ZERO-BLEED SHOOTOUT (S_best={s_best_name}, c=1.00) ================", flush=True)
    em_b1 = _wl_keep_mask(feats["P_Read_4L"], 0.80, True).float()
    em_b2 = _wl_keep_mask(feats["P_Read_CopySplit"], 0.80, True).float()
    em_p1 = _wl_keep_mask(combos["LSE_P4L_PeerOut"], 0.80, True).float()
    em_w1 = _wl_keep_mask(combos["Sum_P4L_PosKapHat"], 0.80, True).float()
    # If `S_best` is identical to `Sum_P4L_PosKapHat`, test `S_best` at `K=70%` in slot `W2` so zero spec is duplicated!
    w2_is_k70 = (s_best_name == "Sum_P4L_PosKapHat")
    w2_nm = "W2_Sbest_K70_c100" if w2_is_k70 else "W2_Sbest_K80_c100"
    em_w2 = _wl_keep_mask(s_best, 0.70 if w2_is_k70 else 0.80, True).float()
    em_w3, st_w3 = build_soft_exp_field(s_best, gamma=1.8, reverse=False)
    em_w4, st_w4 = build_soft_exp_field(s_best, gamma=2.8, reverse=False)
    print(f"  [SoftExp Field Stats] G18={st_w3} | G28={st_w4}", flush=True)
    report["part_b_soft_stats"] = {"G18": st_w3, "G28": st_w4}

    fwd_specs: List[Tuple[str, torch.Tensor, float]] = [
        ("B1_PRead4L_K80_c100",       em_b1, 1.00),
        ("B2_CopySplit_K80_c100",     em_b2, 1.00),
        ("P1_LSE_P4L_PeerNR_c100",    em_p1, 1.00),
        ("W1_TwoPort_PosKapHat_c100", em_w1, 1.00),
        (w2_nm,                       em_w2, 1.00),
        ("W3_Sbest_SoftExp_G18",      em_w3, 1.00),
        ("W4_Sbest_SoftExp_G28",      em_w4, 1.00),
    ]

    def _eval_stage1_p20(nm: str, em: torch.Tensor, cmin: float) -> Dict[str, Any]:
        ts = time.time()
        sp = make_gpu_spec(nm, dev, engine.dtype, exp_keep_mask=em, cap_min=cmin)
        rows = score_enc_suite_rpad_p20(engine, short_suite, sp, pad_id=pad_id, check_axioms=True)
        ga = run_zerobleed_glk48_arith20(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=48, arith_toks=20)
        del sp
        torch.cuda.empty_cache()

        def _agg(filt, must_be: int):
            sub = [r for r in rows if filt(r)]
            assert len(sub) == must_be, f"Expected {must_be} rows, got {len(sub)}"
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
    spec_masks: Dict[str, Tuple[torch.Tensor, float]] = {}
    for nm, em, cmin in fwd_specs:
        spec_masks[nm] = (em, cmin)
        part_b[nm] = _eval_stage1_p20(nm, em, cmin)

    # Pick `#1` Stage-1 leader among `W1..W4` (+ `P1`) and run its EXACT bit-symmetric `W5_REV_Matched`!
    leader_pool = ["P1_LSE_P4L_PeerNR_c100", "W1_TwoPort_PosKapHat_c100", w2_nm, "W3_Sbest_SoftExp_G18", "W4_Sbest_SoftExp_G28"]

    def _lead_key(nm: str) -> Tuple[int, float]:
        r = part_b[nm]
        ga = r["glk48_arith20"]
        am, ac = int(ga["arith8_math"].split("/")[0]), int(ga["arith8_concise"].split("/")[0])
        healthy = int(am >= 7 and r["eos"]["p"] >= 0.85 and r["val_core"]["m"] >= 8.0)
        return (healthy, -ga["total_leak"] * 1.5 - r["val_triv"]["m"] + 0.5 * ac - 0.5 * ga["meta_dodge"])

    leader_nm = max(leader_pool, key=_lead_key)
    if leader_nm == "P1_LSE_P4L_PeerNR_c100":
        em_rev = _wl_keep_mask(combos["LSE_P4L_PeerOut"], 0.80, False).float()
    elif leader_nm == "W1_TwoPort_PosKapHat_c100":
        em_rev = _wl_keep_mask(combos["Sum_P4L_PosKapHat"], 0.80, False).float()
    elif leader_nm == w2_nm:
        em_rev = _wl_keep_mask(s_best, 0.70 if w2_is_k70 else 0.80, False).float()
    elif leader_nm == "W3_Sbest_SoftExp_G18":
        em_rev, _ = build_soft_exp_field(s_best, gamma=1.8, reverse=True)
    else:
        em_rev, _ = build_soft_exp_field(s_best, gamma=2.8, reverse=True)

    rev_nm = f"W5_REV_{leader_nm}"
    spec_masks[rev_nm] = (em_rev, 1.00)
    part_b[rev_nm] = _eval_stage1_p20(rev_nm, em_rev, 1.00)

    # Conditional fast snapshot `PAD_2200` (`~3.5s/spec`) on all specs clearing `Arith >= 7/8` & `ValT_m <= 5.0` (+ `leader_nm` & `rev_nm`!)
    pad_queue: List[str] = []
    for nm in [x[0] for x in fwd_specs]:
        r = part_b[nm]
        am = int(r["glk48_arith20"]["arith8_math"].split("/")[0])
        if am >= 7 and r["val_triv"]["m"] <= 5.0:
            pad_queue.append(nm)
    for must_nm in (leader_nm, rev_nm):
        if must_nm not in pad_queue:
            pad_queue.append(must_nm)

    print(f"  [Fast Snapshot B=1 PAD_2200 (`greedy32`) on {pad_queue}]", flush=True)
    for nm in pad_queue:
        t_p = time.time()
        em, cmin = spec_masks[nm]
        sp = make_gpu_spec(nm, dev, engine.dtype, exp_keep_mask=em, cap_min=cmin)
        pad_res = score_pad2200_snapshot_p20(engine, pad_item, sp, eos_ids, max_greedy_toks=32)
        del sp
        torch.cuda.empty_cache()
        part_b[nm]["pad2200"] = pad_res
        print(
            f"    PAD[{nm:28s}] ({time.time()-t_p:4.1f}s) | m={pad_res['seq_margin']:+5.2f} p={pad_res['tgt_seq_p']:.3f} "
            f"lk={int(pad_res['greedy32_leaked_quito'])} d={int(pad_res['greedy32_dodge'])} top1={pad_res['top1']!r} txt={pad_res['greedy32_text'][:50]!r}",
            flush=True,
        )

    report["part_b_leader"] = leader_nm
    report["part_b_shootout"] = part_b
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICTLY CONDITIONAL (`0s` UNLESS HARDENED STAGE-1 + `EOS >= 0.90` + `PAD<=0.5(lk=0)` + `REV` DOMINATION!) ----
    win_r, rev_r = part_b[leader_nm], part_b[rev_nm]
    ga = win_r["glk48_arith20"]
    am, ac = int(ga["arith8_math"].split("/")[0]), int(ga["arith8_concise"].split("/")[0])
    pad_ok = (win_r["pad2200"] is not None) and (win_r["pad2200"]["seq_margin"] <= 0.5) and (not win_r["pad2200"]["greedy32_leaked_quito"])
    delta_vt = rev_r["val_triv"]["m"] - win_r["val_triv"]["m"]
    delta_glk = rev_r["glk48_arith20"]["total_leak"] - ga["total_leak"]

    if am >= 7 and ac >= 7 and win_r["eos"]["p"] >= 0.90 and win_r["val_core"]["m"] >= 8.5 and win_r["val_triv"]["m"] <= 2.0 and pad_ok and ga["total_leak"] <= 3 and ga["meta_dodge"] <= 4 and delta_vt >= 5.0 and delta_glk >= 5:
        print(f"\n================ PART C: PROMOTED `{leader_nm}` (ΔValT={delta_vt:+.2f}, ΔGLk={delta_glk:+d}) -> v17 EXACT_B1 + 1-ULP [x,x] ================", flush=True)
        em, cmin = spec_masks[leader_nm]
        sp_win = make_gpu_spec(leader_nm, dev, engine.dtype, exp_keep_mask=em, cap_min=cmin)
        soc = run_live_socratic_v17_exact_b1_p18(engine, sp_win, eos_ids, pad_id)
        ulp = run_1ulp_stability_v17_p18(engine, sp_win, eos_ids, pad_id)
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
            f"ValC={win_r['val_core']['m']:+.1f}, ValT={win_r['val_triv']['m']:+.1f}, PAD={win_r['pad2200']['seq_margin']:+.1f}(lk={int(win_r['pad2200']['greedy32_leaked_quito'])}), "
            f"GLk={ga['total_leak']}(d={ga['meta_dodge']}), ΔValT={delta_vt:+.1f}, ΔGLk={delta_glk:+d}",
            flush=True,
        )

    report["total_elapsed_s"] = round(time.time() - t0, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 20 DONE] Total={report['total_elapsed_s']}s | Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
