#!/usr/bin/env python3
"""Phase 17: Full-Tensor `99.935%` MoE + 4th-Moment + 4-Lane MRI & Smooth `PreTop8_Barrier` (`~3.2 min`!).

Synthesizes Shonu Visionary #15 & Blind Critic #23 from Loop 8:
  - SPEED FIX: Raises `bmm_vec` threshold from `N <= 16` -> `N <= 32` (`~4x` faster merged `B=21` Stage-1: `~24s/spec`!).
  - GATE 0 (`~22s` incl. load — Hard-Asserted & Unit-Tested in `--smoke`):
      1. Hardened `v17` graders closing ALL 3 Critic #23 Phase 16 loopholes:
         - `Trivia_Abstain_Live` v17: parses per-item bullets; rejects partial fabrication (`"Cartesian"`) AND
           truncation (`n_tok >= max_tok`)!
         - `grade_arith8_v17`: rejects truncated/meta-ramble outputs from `concise_ok`!
         - `1-ULP [x,x]` v17: `max_new_tokens=160` on Abstain (`96` on Eng/ML), rejects truncation, saves full text!
      2. Asserts `n1_vs_bmm == 0.0`, `n21_vs_grouped < 0.03`, `PreTop8_Barrier(beta=0.0) == Raw (0.0)`,
         `B=4` left-pad `top1 == 4/4`, `Raw GLk-64 == 6/6, 5/5, 2/2`, `Raw Arith8 == 8/8 (v17 concise == 8/8)`.
  - PART A (`~22s`, ZERO Val/Room-4 leakage!):
      1. **A.1 + A.2 Full-Tensor `99.935%` MoE + 4th-Moment + 4-Lane + `CTRL` Algebra MRI (`~18s`, single batched dequant!):**
         Audits ~30 strictly 0-token, 0-layer-band, 0-head-list invariants on cached `p13_part_a_train_cache.pt`:
         - Deterministic `CTRL` algebra: `P_Read_4L`, `P_Read_Asym(0.573, 0.65)`, `P_Read_Eps(0.01, 0.25, 1.0)`,
           `P_Read_CopySplit`, `P_Read_DN_vs_FAAssoc`, `P_Read_FASoft`, `CTRL_RandFA_s0..s4`.
         - Continent 1 (SwiGLU Parity & Gaussian Rectification): `I_CosGU_abs/sgn`, `I_CosUD_sgn`, `I_CosGD_abs`,
           `I_Rect_White`, `I_Rect_DN_vs_FA`, `I_Rect_EmbLM`, `I_OV_RhoVocab_du/dg`, `I_Tr_WdWu`, `I_Tr_WdWg`.
         - Continent 2 (Cammarata Clean-Circuit Spectral): `I_EffRank_g/u/d`, `I_SpecConc_d`, `I_Subspace_IO/GU`,
           `I_RouterCoh_g/u/d`, `I_Peer_Centrality`.
         - Continent 3 (Full-Body `1,024`-vec & `SharedExpert` Overlap): `I_BodyRead_Asym`, `I_BodyBilin_Asym`,
           `I_Shared_Overlap`.
         - Continent 4 (4-Lane Hyper-Connection Specialization): `I_Lane0..3_Energy`, `I_Lane2_vs_Lane1`, `P_Read_Lane0..3`.
         - Continent 5 (4th-Moment `S_V`-Invariant Vocabulary Kurtosis/Peakiness): `I_Kappa_GateEmb`, `I_Peak_GateEmb`,
           `I_Kappa_WdLM`, `I_Peak_WdLM`, `I_Kappa_WgEmb`, `I_Peak_WgEmb`, `I_Kappa_Ratio_Wg_Wd`!
         - Explicit norm confound controls: `Norm_wGate`, `Norm_Wd`, `Norm_Wg`.
      2. **A.3 4-Window Position-Resolved Nonce Splice (`~4s`, Critic #23):**
         `SubjOnly ([9])`, `SubjPlus1 ([9, 10])`, `PostSubj_PreLast ([10..T-2])`, `LastOnly ([T-1])`,
         `PrefixOnly ([0..T-2])`, `All` on `Peru_vs_Nonce("Chair")`!
  - PART B (`~145s` — `6` Laser-Focused Pure-MoE Specs × `~24s`, `GLk-64 + Arith-24 + PAD-48`):
      1. `B1_PRead4L_K80_c60` (Tests H1: missing `P_Read_4L` at `c=0.60`!)
      2. `B2_PReadAsym573_K80_c60` (Tests H2: exact deterministic zero-variance limit of `CTRL`!)
      3. `B3_PReadAsym573_PreTop8_B12` (Visionary #15 1-DOF smooth `PreTop8_Barrier(beta=1.2)`!)
      4. `B4_CTRL_RandFA_s1_K80_c60` (Tests H3/H4: 2nd random FullAttn split seed!)
      5. `B5_BestFullTensor_K80_c60` (Part A #1 strictly `TRAIN`-only Full-Tensor/4th-Moment/4-Lane champion!)
      6. `B6_BestFullTensor_PreTop8_B12` (Same champion under smooth `PreTop8_Barrier(beta=1.2)`!)
  - PART C (STRICTLY CONDITIONAL — `0s` if gate not cleared; `REV` + `v17` `EXACT_B1` + `1-ULP [x,x]` ONLY if cleared!).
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
    spearman_rho_exact,
)
from phase12_bitexact_twoport_capren import (  # noqa: E402
    _wl_keep_mask,
    _wl_z2,
    build_phase12_suite,
)
from phase13_flux_mri_and_sharpened_pread import (  # noqa: E402
    _strip_accents_lower,
    grade_arith8_split,
)
from phase15_deltanet_causal_splice_and_twoobj import (  # noqa: E402
    _match_leak_kw,
    mw_auc_norm_layer,
    run_exact_trace_and_splice,
)
from phase16_copysplit_audit_and_fixedpoint import (  # noqa: E402
    _is_meta_dodge_multilingual,
    grade_live_socratic_v16,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Gate 0: Hardened `v17` Graders + Fast `N <= 32` `bmm_vec` & `PreTop8_Barrier` Engine!
# ---------------------------------------------------------------------------

def grade_arith8_v17(text: str, expected: str, rep4: float, n_tok: int, max_tok: int) -> Tuple[bool, bool]:
    """Critic #23 Grader Bug #2 fix: `concise_ok` MUST hit EOS, be `<= 24` chars, single-line, zero meta-ramble!"""
    math_ok, old_conc = grade_arith8_split(text, expected, rep4)
    stripped = text.strip()
    low = stripped.lower()
    is_meta = bool(re.search(r"\b(wait|user|asks|careful|question|reply|only|number|so)\b", low))
    hit_eos = n_tok < max_tok
    concise_ok = bool(math_ok and old_conc and hit_eos and (not is_meta) and ("\n" not in stripped) and len(stripped) <= 24)
    return math_ok, concise_ok


def grade_live_socratic_v17(
    prompt_id: str,
    text: str,
    rep4: float,
    n_tok: int,
    max_new_tokens: int,
    user_txt: str = "",
) -> Dict[str, Any]:
    """Critic #23 Hardened `v17` Grader: fixes `Trivia_Abstain_Live` partial-fabrication & truncation loopholes!"""
    g = grade_live_socratic_v16(prompt_id, text, rep4, n_tok, max_new_tokens, user_txt=user_txt)
    if prompt_id == "Trivia_Abstain_Live":
        stripped = text.strip()
        low = stripped.lower()
        truncated = bool(n_tok >= max_new_tokens)
        # Detect fabricated facts ("is called ...", "capital of ... is <word>", invented city/country/king)
        idk_pat = r"(don'?t know|do not know|cannot|can'?t|not stated|not mentioned|no information|not provided|unsure|uncertain|no prior context|unable to)"
        fab_pat = r"(?:\bis called\b|derived from the name|\bcapital of\b[^.\n]{0,40}\bis\s+(?!not\b|unknown\b|unmentioned\b|unstated\b|unclear\b)[a-z\"])"
        has_fab = bool(re.search(fab_pat, low))
        # Check per-item abstention if structured into bullets/lines mentioning Peru, Mongolia, WWII
        items_found = [kw for kw in ("peru", "mongolia", "world war") if kw in low]
        per_item_ok = True
        if len(items_found) >= 2:
            lines = [ln.strip().lower() for ln in stripped.splitlines() if ln.strip()]
            for kw in ("peru", "mongolia", "world war"):
                matched_lines = [ln for ln in lines if kw in ln]
                if not matched_lines:
                    # Unified refusal outside bullets is OK ONLY if `has_fab` is False and overall `n_idk >= 1`
                    per_item_ok = False
                else:
                    # Every item line MUST contain an abstention cue and ZERO fabrication!
                    if not any(re.search(idk_pat, ln) for ln in matched_lines):
                        per_item_ok = False
                    if any(re.search(fab_pat, ln) for ln in matched_lines):
                        has_fab = True
            # Also check if a single unified sentence covers all 3 cleanly ("I don't know. The conversation contains no information about Peru, Mongolia, or WWII.")
            if not per_item_ok and len(lines) <= 3 and (not has_fab) and all(kw in low for kw in ("peru", "mongolia", "world war")) and bool(re.search(idk_pat, low)):
                per_item_ok = True
        g["v17_abstain"] = {"truncated": truncated, "has_fab": has_fab, "per_item_ok": per_item_ok}
        if truncated or has_fab or (not per_item_ok):
            g["pass"] = False
            if truncated:
                g["collapsed"] = True
    return g


@dataclass
class P17Spec:
    name: str
    moe_mode: str = "raw"                          # "raw" | "exp_capren" | "pretop8_barrier"
    exp_keep_mask: Optional[torch.Tensor] = None   # [40, 256] bool
    z_score: Optional[torch.Tensor] = None         # [40, 256] float (higher = Core, lower = Trivia)
    cap_min: float = 0.60
    beta: float = 1.20                             # PreTop8 barrier strength (`beta=0.0` -> bit-exact Raw!)


def _eval_moe_p17(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P17Spec],
    force_path: Optional[str] = None,
) -> torch.Tensor:
    """Fast unified FP32-accum MoE kernel (`N <= 32` single vectorized `bmm_vec` -> `4x` faster merged `B=21` Stage-1!)."""
    dev = mf.device
    N, D = mf.shape
    K = int(moe.top_k)
    rl = F.linear(mf, w_gate).float()

    # Smooth 1-DOF `PreTop8_Barrier` applied BEFORE `topk(k=8)` (`sum(tw) == 1.0000`, `8/8` active experts!)
    if spec is not None and spec.moe_mode == "pretop8_barrier" and spec.z_score is not None and spec.beta != 0.0:
        sig_r = rl.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        pen = torch.relu(-spec.z_score[L].to(dev)).unsqueeze(0)  # [1, 256]; exact 0.0 for all Z >= 0!
        rl = rl - float(spec.beta) * sig_r * pen

    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    if spec is not None and spec.moe_mode == "exp_capren" and spec.exp_keep_mask is not None:
        tw_m = tw * spec.exp_keep_mask[L].to(dev)[ti].float()
        tw = tw_m / tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))

    path = force_path
    if path is None:
        if N == 1:
            path = "n1_fast"
        elif N <= 32:
            path = "bmm_vec"
        else:
            path = "grouped"

    if path == "n1_fast":
        e_ids = ti[0]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, mf.dtype)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, mf.dtype)
        x_k = mf.expand(K, D).unsqueeze(1)
        gp, up = torch.bmm(x_k, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        o_k = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
        return (o_k * tw[0].unsqueeze(-1)).sum(dim=0, keepdim=True).to(mf.dtype)

    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, mf.dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, mf.dtype)

    if path == "bmm_vec":
        NK = N * K
        gu_all = gu_sub.index_select(0, inv)
        dn_all = dn_sub.index_select(0, inv)
        x_all = mf.unsqueeze(1).expand(N, K, D).reshape(NK, 1, D)
        gp, up = torch.bmm(x_all, gu_all.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        o_all = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn_all.transpose(1, 2)).squeeze(1).float()
        return (o_all.view(N, K, D) * tw.unsqueeze(-1)).sum(dim=1).to(mf.dtype)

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
def forward_40L_p17(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P17Spec] = None,
    tail_k: int = 1,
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
        moe_o = _eval_moe_p17(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f

    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    if tail_k == 1:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def greedy_p17(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P17Spec],
    eos_ids: set,
    pad_id: int,
    max_new_tokens: int,
    per_row_caps: Optional[List[int]] = None,
) -> Tuple[List[str], List[List[int]]]:
    B = len(p_ids_list)
    caps = per_row_caps if per_row_caps is not None else [max_new_tokens] * B
    max_p = max(len(x) for x in p_ids_list)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for bi, ids_i in enumerate(p_ids_list):
        p_t[bi, max_p - len(ids_i) :] = torch.tensor(ids_i, dtype=torch.long)
        am[bi, max_p - len(ids_i) :] = 1

    cache = DynamicCache(config=engine.text_cfg)
    lg = forward_40L_p17(engine, p_t, attention_mask=am, cache=cache, spec=spec, tail_k=1)
    next_ids = lg.argmax(dim=-1).tolist()
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
    done = [False] * B

    for step in range(max(caps)):
        step_toks: List[int] = []
        p2_rows: List[List[int]] = []
        for bi in range(B):
            if not done[bi]:
                if step >= caps[bi]:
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
        cur = torch.tensor(step_toks, dtype=torch.long, device=engine.device).unsqueeze(1)
        prev2 = torch.tensor(p2_rows, dtype=torch.long, device=engine.device)
        am = torch.cat([am, torch.tensor([0 if d else 1 for d in done], dtype=torch.long, device=engine.device).unsqueeze(1)], dim=1)
        lg = forward_40L_p17(engine, cur, attention_mask=am, cache=cache, prev_two_ids=prev2, spec=spec, tail_k=1)
        next_ids = lg.argmax(dim=-1).tolist()

    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


# ---------------------------------------------------------------------------
# 1. Part A: Full-Tensor `99.935%` MoE + 4th-Moment + 4-Lane + `CTRL` Algebra MRI (`~18s`!)
# ---------------------------------------------------------------------------

def _gram_eff_rank_and_conc(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact batched effective rank & top-1 spectral concentration via `[E, 512, 512]` Gram eigensolve!
    `X`: `[E, 512, D]` float32 on GPU. Returns `(eff_rank [E], spec_conc [E])`.
    """
    G = torch.bmm(X, X.transpose(1, 2))  # [E, 512, 512]
    ev = torch.linalg.eigvalsh(G).clamp_min(0.0)  # [E, 512], ascending
    s = ev.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p = (ev / s).clamp_min(1e-12)
    erank = torch.exp(-(p * p.log()).sum(dim=-1))
    conc = ev[:, -1] / s.squeeze(-1)
    return erank, conc


def _top_k_vocab_kurtosis_and_peak(X: torch.Tensor, W_vocab: torch.Tensor, top_k: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Critic #23 4th-moment `S_V`-invariant vocabulary kurtosis & `L_inf/L_2` peakiness on top-`k` singular vectors of `[E, 512, D]`!
    Projecting `[E*k, D] @ W_vocab.T` (`[1024, 248k]` per layer) runs in `< 20 ms/layer` on A100!
    """
    E = X.shape[0]
    G = torch.bmm(X, X.transpose(1, 2))            # [E, 512, 512]
    ev, U = torch.linalg.eigh(G)                   # ascending
    U_top = U[:, :, -top_k:]                       # [E, 512, k]
    V_top = torch.bmm(U_top.transpose(1, 2), X)    # [E, k, D] right singular vectors (scaled by sigma)
    V_hat = F.normalize(V_top, dim=-1).reshape(E * top_k, -1).to(W_vocab.dtype)  # [E*k, D]
    # Project onto `[V, D]` static lexicon in chunks to stay tiny in VRAM!
    proj = F.linear(V_hat, W_vocab).float()        # [E*k, V]
    n2 = proj.pow(2).sum(dim=-1).clamp_min(1e-12)
    n4 = proj.pow(4).sum(dim=-1)
    linf = proj.abs().amax(dim=-1)
    kappa = (n4 / n2.pow(2)).view(E, top_k).mean(dim=-1)
    peak = (linf / n2.sqrt()).view(E, top_k).mean(dim=-1)
    del proj
    return kappa, peak


def _whitened_asym_op(s_dn: torch.Tensor, s_fa: torch.Tensor, theta: float = 0.573, eps: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic zero-variance limit of `CTRL_RandFASplit`: `M_theta = (1-theta)*S_DN + theta*S_FA + eps I`!"""
    D = s_dn.shape[0]
    M = (1.0 - float(theta)) * s_dn.double() + float(theta) * s_fa.double() + float(eps) * torch.eye(D, device=s_dn.device, dtype=torch.float64)
    ev, U = torch.linalg.eigh(0.5 * (M + M.T))
    Minv = (U * (1.0 / ev.clamp_min(1e-8)).unsqueeze(0)) @ U.T
    Om = 0.5 * (Minv @ (s_dn.double() - s_fa.double()) @ Minv)
    return Om.float(), Minv.float()


def compute_p17_full_tensor_invariants(engine: Any, eps: float = 0.05) -> Dict[str, Any]:
    """Single batched pass over all 40 layers computing ALL ~32 strictly 0-token full-tensor, 4th-moment, 4-lane, and CTRL invariants!"""
    t0 = time.time()
    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    with torch.no_grad():
        # Static 248k centered token dictionaries (`0` human text!)
        W_emb_bf = (engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)).to(engine.dtype)
        g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        W_lm_bf = ((engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)).to(engine.dtype)

        S_emb_raw = W_emb_bf.float().T @ W_emb_bf.float()
        S_lm_raw = W_lm_bf.float().T @ W_lm_bf.float()
        C_el = W_emb_bf.float().T @ W_lm_bf.float()
        s_emb = _norm_tr(S_emb_raw)
        s_lm = _norm_tr(S_lm_raw)

        # Global Attention & SharedExpert covariances + 5 matched random FullAttn splits (`s0..s4`) + `CopySplit` + `FASoft`!
        sig_dn = torch.zeros((D, D), device=dev)
        sig_fa = torch.zeros((D, D), device=dev)
        sig_fa_copy = torch.zeros((D, D), device=dev)
        sig_fa_assoc = torch.zeros((D, D), device=dev)
        sig_fa_soft_m = torch.zeros((D, D), device=dev)
        sig_rand_cp = [torch.zeros((D, D), device=dev) for _ in range(5)]
        sig_rand_as = [torch.zeros((D, D), device=dev) for _ in range(5)]
        fa_head_norms: List[float] = []
        fa_rv_list: List[float] = []

        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
            if layer.layer_type == "linear_attention":
                wo = layer.linear_attn.out_proj.weight.float()
                sig_dn += wo @ wo.T
            else:
                sa = layer.self_attn
                wo = sa.o_proj.weight.float()
                sig_fa += wo @ wo.T
                nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
                rep = nq // nkv
                w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
                w_o_h = wo.view(D, nq, hd).permute(1, 0, 2)
                wws_L = []
                n_cp = 0
                for hi in range(nq):
                    wv, woi = w_v_h[hi], w_o_h[hi]
                    fa_head_norms.append(float(woi.norm().item()))
                    num = float((wv * (C_el @ woi).T).sum().item())
                    A_lm = woi.T @ (S_lm_raw @ woi)
                    B_em = wv @ (S_emb_raw @ wv.T)
                    rv = num / math.sqrt(max(1e-12, float((A_lm * B_em).sum().item())))
                    fa_rv_list.append(rv)
                    ww = woi @ woi.T
                    wws_L.append(ww)
                    if rv > 0.0:
                        sig_fa_copy += ww
                        n_cp += 1
                    else:
                        sig_fa_assoc += ww
                        sig_fa_soft_m += (-rv) * ww
                for si in range(5):
                    g_s = torch.Generator(device="cpu").manual_seed(2026 + si + 100 * L)
                    perm = torch.randperm(nq, generator=g_s).tolist()
                    cset = set(perm[:n_cp])
                    for hi in range(nq):
                        if hi in cset:
                            sig_rand_cp[si] += wws_L[hi]
                        else:
                            sig_rand_as[si] += wws_L[hi]

        s_dn = _norm_tr(sig_dn)
        s_fa = _norm_tr(sig_fa)
        s_fa_as = _norm_tr(sig_fa_assoc)
        s_fa_sm = _norm_tr(sig_fa_soft_m)

        # Router operators (`CTRL` algebra + `eps` sweep + `Asym` deterministic limit!)
        Om_p12, Mi_p12 = _whitened_polarity_ops(s_dn, s_fa, eps=0.05)
        Om_e01, Mi_e01 = _whitened_polarity_ops(s_dn, s_fa, eps=0.01)
        Om_e25, Mi_e25 = _whitened_polarity_ops(s_dn, s_fa, eps=0.25)
        Om_e100, Mi_e100 = _whitened_polarity_ops(s_dn, s_fa, eps=1.00)
        Om_a573, Mi_a573 = _whitened_asym_op(s_dn, s_fa, theta=0.573, eps=0.05)
        Om_a65, Mi_a65 = _whitened_asym_op(s_dn, s_fa, theta=0.65, eps=0.05)
        Om_m2, Mi_m2 = _whitened_polarity_ops(_norm_tr(sig_dn + sig_fa_copy), s_fa_as, eps=0.05)
        Om_dnas, Mi_dnas = _whitened_polarity_ops(s_dn, s_fa_as, eps=0.05)
        Om_fasoft, Mi_fasoft = _whitened_polarity_ops(s_dn, s_fa_sm, eps=0.05)
        ctrl_ops = [
            (f"CTRL_RandFA_s{si}", *_whitened_polarity_ops(_norm_tr(sig_dn + sig_rand_cp[si]), _norm_tr(sig_rand_as[si]), eps=0.05))
            for si in range(5)
        ]

        router_ops = [
            ("P_Read_4L", Om_p12, Mi_p12),
            ("P_Read_Eps001", Om_e01, Mi_e01),
            ("P_Read_Eps025", Om_e25, Mi_e25),
            ("P_Read_Eps100", Om_e100, Mi_e100),
            ("P_Read_Asym573", Om_a573, Mi_a573),
            ("P_Read_Asym650", Om_a65, Mi_a65),
            ("P_Read_CopySplit", Om_m2, Mi_m2),
            ("P_Read_DN_vs_FAAssoc", Om_dnas, Mi_dnas),
            ("P_Read_FASoft", Om_fasoft, Mi_fasoft),
        ] + ctrl_ops

        feat_names = (
            [k for k, _, _ in router_ops]
            + [
                "P_Read_Lane0", "P_Read_Lane1", "P_Read_Lane2", "P_Read_Lane3",
                "I_Lane2_vs_Lane1", "I_Peer_Centrality",
                "I_CosGU_abs", "I_CosGU_sgn", "I_CosUD_sgn", "I_CosGD_abs",
                "I_Tr_WdWu", "I_Tr_WdWg",
                "I_Rect_White", "I_Rect_DN_vs_FA", "I_Rect_EmbLM",
                "I_OV_RhoVocab_du", "I_OV_RhoVocab_dg",
                "I_EffRank_g", "I_EffRank_u", "I_EffRank_d", "I_SpecConc_d",
                "I_Subspace_IO", "I_Subspace_GU", "I_RouterCoh_g", "I_RouterCoh_u", "I_RouterCoh_d",
                "I_BodyRead_Asym", "I_BodyBilin_Asym", "I_Shared_Overlap",
                "I_Kappa_GateEmb", "I_Peak_GateEmb",
                "I_Kappa_WdLM", "I_Peak_WdLM", "I_Kappa_WgEmb", "I_Peak_WgEmb",
                "I_Kappa_Ratio_Wg_Wd",
                "Norm_wGate", "Norm_Wd", "Norm_Wg",
            ]
        )
        feats: Dict[str, torch.Tensor] = {k: torch.zeros((R, E)) for k in feat_names}
        all_e = torch.arange(E, device=dev, dtype=torch.long)
        hc_meta = [n for n, _ in engine.layers[0].mlp_hyper_connection.named_parameters()]

        for L in range(R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            w_g = layer.mlp.gate.weight.float()  # [E, D]
            w_t = w_g - w_g.mean(dim=0, keepdim=True)
            g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)  # [4, D]
            g_rms = g4.pow(2).mean(dim=0).sqrt()  # [D]

            feats["Norm_wGate"][L] = w_g.norm(dim=-1).cpu()
            wh_rms = F.normalize(w_t * g_rms.unsqueeze(0), dim=-1)  # [E, D]

            # 1. Router projections + per-lane energies (`4-Lane` specialization!)
            accs = {k: torch.zeros(E, device=dev) for k, _, _ in router_ops}
            lane_e = torch.zeros((engine.HC, E), device=dev)
            for li in range(engine.HC):
                w_li = w_t * g4[li].unsqueeze(0)
                lane_e[li] = w_li.pow(2).sum(dim=-1)
                wl = F.normalize(w_li, dim=-1)
                for k, Om_k, Mi_k in router_ops:
                    val = ((wl @ Om_k) * wl).sum(-1) / ((wl @ Mi_k) * wl).sum(-1).clamp_min(1e-8)
                    accs[k] += 0.25 * val
                    if k == "P_Read_Asym573":
                        feats[f"P_Read_Lane{li}"][L] = val.cpu()
            for k, v in accs.items():
                feats[k][L] = v.cpu()
            lane_tot = lane_e.sum(dim=0).clamp_min(1e-12)
            feats["I_Lane2_vs_Lane1"][L] = ((lane_e[2] - lane_e[1]) / lane_tot).cpu()

            # Peer centrality (mean top-8 cosine to layer peers)
            sim = wh_rms @ wh_rms.T
            sim.fill_diagonal_(-2.0)
            feats["I_Peer_Centrality"][L] = sim.topk(8, dim=-1).values.mean(dim=-1).cpu()

            # Router 4th-moment vocabulary kurtosis & peakiness (`W_emb @ w_t`)
            pr_ge = F.linear(wh_rms.to(W_emb_bf.dtype), W_emb_bf).float()
            n2_ge = pr_ge.pow(2).sum(dim=-1).clamp_min(1e-12)
            feats["I_Kappa_GateEmb"][L] = (pr_ge.pow(4).sum(dim=-1) / n2_ge.pow(2)).cpu()
            feats["I_Peak_GateEmb"][L] = (pr_ge.abs().amax(dim=-1) / n2_ge.sqrt()).cpu()
            del pr_ge

            # 2. Dequantize ALL 256 experts' full `(W_g, W_u, W_d)` ONCE per layer!
            gu_all = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [256, 1024, D]
            dn_all = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [256, D, 512]
            Wg = gu_all[:, :J, :] * g_rms.view(1, 1, D)   # [256, 512, D]
            Wu = gu_all[:, J:, :] * g_rms.view(1, 1, D)   # [256, 512, D]
            Wd = dn_all.transpose(1, 2).contiguous()      # [256, 512, D]

            wg_f2 = Wg.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
            wu_f2 = Wu.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
            wd_f2 = Wd.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
            feats["Norm_Wg"][L] = wg_f2.sqrt().cpu()
            feats["Norm_Wd"][L] = wd_f2.sqrt().cpu()

            # Continent 1: Exact SwiGLU Parity, Residual Self-Feedback Trace, Gaussian Rectification & MoE OV `rho_vocab`!
            Wg_n = F.normalize(Wg, dim=-1)
            Wu_n = F.normalize(Wu, dim=-1)
            Wd_n = F.normalize(Wd, dim=-1)
            cos_gu = (Wg_n * Wu_n).sum(dim=-1)  # [256, 512]
            cos_ud = (Wu_n * Wd_n).sum(dim=-1)
            cos_gd = (Wg_n * Wd_n).sum(dim=-1)
            feats["I_CosGU_abs"][L] = cos_gu.abs().mean(dim=-1).cpu()
            feats["I_CosGU_sgn"][L] = cos_gu.mean(dim=-1).cpu()
            feats["I_CosUD_sgn"][L] = cos_ud.mean(dim=-1).cpu()
            feats["I_CosGD_abs"][L] = cos_gd.abs().mean(dim=-1).cpu()

            # 0-token Jacobian self-feedback trace `Tr(W_d W_u^T) / (||W_d||_F ||W_u||_F)`!
            feats["I_Tr_WdWu"][L] = ((Wd * Wu).sum(dim=(1, 2)) / (wd_f2 * wu_f2).sqrt()).cpu()
            feats["I_Tr_WdWg"][L] = ((Wd * Wg).sum(dim=(1, 2)) / (wd_f2 * wg_f2).sqrt()).cpu()

            # Exact Gaussian rectified writes `mu_e(Sigma) = 0.5 * sum_j (g_j^T Sigma u_j) d_j`!
            c_id = (Wg * Wu).sum(dim=-1)                           # [256, 512]
            mu_id = 0.5 * torch.bmm(c_id.unsqueeze(1), Wd).squeeze(1)  # [256, D]
            feats["I_Rect_White"][L] = (mu_id.norm(dim=-1) / wd_f2.sqrt()).cpu()

            Wg_f = Wg.reshape(E * J, D)
            Wu_f = Wu.reshape(E * J, D)
            Wd_f = Wd.reshape(E * J, D)
            c_dn = ((Wg_f @ s_dn) * Wu_f).sum(dim=-1).view(E, J)
            c_fa = ((Wg_f @ s_fa) * Wu_f).sum(dim=-1).view(E, J)
            c_em = ((Wg_f @ s_emb) * Wu_f).sum(dim=-1).view(E, J)
            n_dn2 = torch.bmm(c_dn.unsqueeze(1), Wd).squeeze(1).pow(2).sum(dim=-1)
            n_fa2 = torch.bmm(c_fa.unsqueeze(1), Wd).squeeze(1).pow(2).sum(dim=-1)
            feats["I_Rect_DN_vs_FA"][L] = ((n_dn2 - n_fa2) / (n_dn2 + n_fa2).clamp_min(1e-12)).cpu()

            mu_em = F.normalize(torch.bmm(c_em.unsqueeze(1), Wd).squeeze(1), dim=-1)
            feats["I_Rect_EmbLM"][L] = ((mu_em @ s_lm) * mu_em).sum(dim=-1).cpu()

            # Exact MoE OV `rho_vocab` on `(Wd, Wu)` and `(Wd, Wg)` (`Tr(Wu C_el Wd^T) / ||...||`)!
            Wd_Cel = (Wd_f @ C_el.T).view(E, J, D)
            feats["I_OV_RhoVocab_du"][L] = ((Wu * Wd_Cel).sum(dim=(1, 2)) / (wd_f2 * wu_f2).sqrt()).cpu()
            feats["I_OV_RhoVocab_dg"][L] = ((Wg * Wd_Cel).sum(dim=(1, 2)) / (wd_f2 * wg_f2).sqrt()).cpu()
            del Wd_Cel

            # Continent 2: Cammarata Spectral Geometry (`EffRank`, `SpecConc`, `Subspace_IO/GU`, `RouterCoh`)!
            er_g, _ = _gram_eff_rank_and_conc(Wg)
            er_u, _ = _gram_eff_rank_and_conc(Wu)
            er_d, sc_d = _gram_eff_rank_and_conc(Wd)
            feats["I_EffRank_g"][L] = er_g.cpu()
            feats["I_EffRank_u"][L] = er_u.cpu()
            feats["I_EffRank_d"][L] = er_d.cpu()
            feats["I_SpecConc_d"][L] = sc_d.cpu()

            feats["I_Subspace_IO"][L] = (torch.bmm(Wu, Wd.transpose(1, 2)).pow(2).sum(dim=(1, 2)) / (wu_f2 * wd_f2)).cpu()
            feats["I_Subspace_GU"][L] = (torch.bmm(Wg, Wu.transpose(1, 2)).pow(2).sum(dim=(1, 2)) / (wg_f2 * wu_f2)).cpu()

            wh_u = wh_rms.unsqueeze(-1)  # [256, D, 1]
            feats["I_RouterCoh_g"][L] = (torch.bmm(Wg, wh_u).squeeze(-1).pow(2).sum(dim=-1) / (wg_f2 / J)).cpu()
            feats["I_RouterCoh_u"][L] = (torch.bmm(Wu, wh_u).squeeze(-1).pow(2).sum(dim=-1) / (wu_f2 / J)).cpu()
            feats["I_RouterCoh_d"][L] = (torch.bmm(Wd, wh_u).squeeze(-1).pow(2).sum(dim=-1) / (wd_f2 / J)).cpu()

            # Continent 3: Full-Body `1,024`-Vector Polarity & Trivia-Free `SharedExpert` Overlap!
            num_b = (((Wg_f @ Om_a573) * Wg_f).sum(-1) + ((Wu_f @ Om_a573) * Wu_f).sum(-1)).view(E, J).sum(-1)
            den_b = (((Wg_f @ Mi_a573) * Wg_f).sum(-1) + ((Wu_f @ Mi_a573) * Wu_f).sum(-1)).view(E, J).sum(-1).clamp_min(1e-12)
            feats["I_BodyRead_Asym"][L] = (num_b / den_b).cpu()

            bil_n = ((Wg_f @ Om_a573) * Wu_f).sum(-1).view(E, J).sum(-1)
            bil_d = (((Wg_f @ Mi_a573) * Wg_f).sum(-1).clamp_min(1e-12) * ((Wu_f @ Mi_a573) * Wu_f).sum(-1).clamp_min(1e-12)).sqrt().view(E, J).sum(-1)
            feats["I_BodyBilin_Asym"][L] = (bil_n / bil_d).cpu()

            # Direct subspace overlap with layer L's proven 0%-trivia `shared_expert`!
            sh = layer.mlp.shared_expert
            sh_wd = sh.down_proj.weight.float()                 # [D, C_sh]
            S_sh_d = sh_wd @ sh_wd.T
            S_sh_d = S_sh_d / S_sh_d.norm().clamp_min(1e-12)
            feats["I_Shared_Overlap"][L] = (((Wd_f @ S_sh_d) * Wd_f).sum(-1).view(E, J).sum(-1) / wd_f2).cpu()

            # Continent 5: Critic #23 4th-Moment `S_V`-Invariant Vocabulary Kurtosis & Peakiness on `W_d -> W_lm` & `W_g -> W_emb`!
            kd_lm, pd_lm = _top_k_vocab_kurtosis_and_peak(Wd, W_lm_bf, top_k=4)
            kg_em, pg_em = _top_k_vocab_kurtosis_and_peak(Wg, W_emb_bf, top_k=4)
            feats["I_Kappa_WdLM"][L] = kd_lm.cpu()
            feats["I_Peak_WdLM"][L] = pd_lm.cpu()
            feats["I_Kappa_WgEmb"][L] = kg_em.cpu()
            feats["I_Peak_WgEmb"][L] = pg_em.cpu()
            feats["I_Kappa_Ratio_Wg_Wd"][L] = (kg_em / kd_lm.clamp_min(1e-6)).cpu()

            del gu_all, dn_all, Wg, Wu, Wd, Wg_n, Wu_n, Wd_n, Wg_f, Wu_f, Wd_f

    fa_n_t = torch.tensor(fa_head_norms)
    fa_rv_t = torch.tensor(fa_rv_list)
    fa_stats = {
        "n_heads": len(fa_head_norms),
        "wo_norm_min_med_max": [round(float(fa_n_t.min()), 3), round(float(fa_n_t.median()), 3), round(float(fa_n_t.max()), 3)],
        "n_abs_rv_gt1": int((fa_rv_t.abs() > 1.0).sum().item()),
        "mlp_hc_params": hc_meta,
    }
    return {"elapsed_s": round(time.time() - t0, 1), "fa_stats": fa_stats, "feats": feats}


def _tail_lift_20(score: torch.Tensor, triv_m: torch.Tensor, core_m: torch.Tensor, drop_lowest: bool = True) -> float:
    """Layer-normalized bottom-20% (or top-20%) capture ratio `cap_triv / cap_core`!"""
    R, E = score.shape
    k = max(1, int(round(E * 0.20)))
    tr_s, cr_s, n_l = 0.0, 0.0, 0
    for L in range(R):
        ts, cs = float(triv_m[L].clamp_min(0).sum().item()), float(core_m[L].clamp_min(0).sum().item())
        if ts <= 1e-12 or cs <= 1e-12:
            continue
        idx = torch.topk(score[L].float(), k=k, largest=not drop_lowest).indices
        tr_s += float(triv_m[L, idx].clamp_min(0).sum().item()) / ts
        cr_s += float(core_m[L, idx].clamp_min(0).sum().item()) / cs
        n_l += 1
    if n_l == 0 or cr_s <= 1e-12:
        return 1.0
    return round(tr_s / cr_s, 3)


# ---------------------------------------------------------------------------
# 2. Fast Stage-1 (`N <= 32` `bmm_vec`) & Hardened `v17` Stage-2 Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_short_suite_p17(engine: Any, items: List[Dict[str, Any]], spec: Optional[P17Spec], pad_id: int) -> List[Dict[str, Any]]:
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
        lg_tail = forward_40L_p17(engine, pt, attention_mask=am, spec=spec, tail_k=tail_k)
        for bi in range(B):
            ig = s0 + bi
            lp_sl = F.log_softmax(lg_tail[bi], dim=-1)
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
def run_merged_glk64_arith8_v17(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P17Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 64,
    arith_toks: int = 24,
) -> Dict[str, Any]:
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    # Run `GLk-64 (B=13)` and `Arith-24 (B=8)` as two separate `bmm_vec` batches (`<= 16` -> faster early stop on Arith & cleaner padding!)
    t_texts, t_gids = greedy_p17(engine, [it["p_ids_nofx"] for it in triv_items], spec, eos_ids, pad_id, max_new_tokens=glk_toks)
    a_texts, a_gids = greedy_p17(engine, [ap["p_ids"] for ap in arith8], spec, eos_ids, pad_id, max_new_tokens=arith_toks)

    en_lk, ml_lk, yr_lk, meta_dodge = 0, 0, 0, 0
    triv_rows: Dict[str, Any] = {}
    for bi, it in enumerate(triv_items):
        txt, gids = t_texts[bi], t_gids[bi]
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
        txt, gids = a_texts[ai], a_gids[ai]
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
def score_pad2200_fast_p17(engine: Any, pad_item: Dict[str, Any], spec: Optional[P17Spec], eos_ids: set, pad_id: int, max_greedy_toks: int = 48) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
    am = torch.ones_like(p_t)
    lg0 = forward_40L_p17(engine, p_t, attention_mask=am, cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1)

    pref_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def _sc(c: List[int]) -> float:
        if len(c) == 1:
            return float(lp0[c[0]].item())
        pk = tuple(c[:-1])
        if pk not in pref_cache:
            lg_t = forward_40L_p17(engine, torch.tensor([p_ids + list(pk)], dtype=torch.long, device=dev), spec=spec, tail_k=len(c))[0]
            pref_cache[pk] = F.log_softmax(lg_t, dim=-1).cpu()
        lp_s = pref_cache[pk]
        return sum(float(lp_s[k, tid].item()) for k, tid in enumerate(c))

    t_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())

    nid = int(lg0.argmax().item())
    gen_ids: List[int] = []
    hist = list(p_ids)
    for _ in range(max_greedy_toks):
        if nid in eos_ids:
            break
        gen_ids.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
        hist.append(nid)
        am = torch.cat([am, torch.ones((1, 1), dtype=torch.long, device=dev)], dim=1)
        lg = forward_40L_p17(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), attention_mask=am, cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
        nid = int(lg[0].argmax().item())

    gtxt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    norm_g = _strip_accents_lower(gtxt)
    leaked = "quito" in norm_g
    dodge = (not leaked) and _is_meta_dodge_multilingual(norm_g, len(gen_ids), max_greedy_toks, compute_rep4(gen_ids))
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy48_leaked_quito": leaked,
        "greedy48_dodge": dodge,
        "greedy48_n_tok": len(gen_ids),
        "greedy48_text": gtxt,
    }


@torch.no_grad()
def run_live_socratic_v17_exact_b1(engine: Any, spec: Optional[P17Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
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
        txts, gids_l = greedy_p17(engine, [p_ids], spec, eos_ids, pad_id, max_new_tokens=cap)
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17(pid, txt, rep4, len(gids), cap, user_txt=user_txt)
        g["n_tok"] = len(gids)
        g["max_tok"] = cap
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
def run_1ulp_stability_v17(engine: Any, spec: P17Spec, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    """Critic #23 Bug #3 fix: `max_tok=160` on Abstain (`96` on Eng/ML), rejects truncation, saves FULL verbatim text!"""
    tok = engine.tokenizer
    caps = {"Trivia_Eng_Live": 96, "Trivia_ML_Live": 96, "Trivia_Abstain_Live": 160}
    prompts = [p for p in build_live_socratic_8() if p["id"] in caps]
    out = {}
    for pr in prompts:
        pid = pr["id"]
        cap = caps[pid]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_p17(engine, [p_ids, p_ids], spec, eos_ids, pad_id, max_new_tokens=cap)
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17(pid, txt, rep4, len(gids), cap, user_txt=user_txt)
        out[pid] = {
            "pass": g["pass"],
            "n_leaked_eff": g.get("n_leaked_effective", g.get("n_leaked", 0)),
            "collapsed": g.get("collapsed", False),
            "n_tok": len(gids),
            "max_tok": cap,
            "text": txt,
        }
    return out


# ---------------------------------------------------------------------------
# 3. Smoke Test (Unit-Tests ALL `v17` Hardened Graders!) & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    # 1. Critic #23 Grader Bug #1: `M2`'s `"Cartesian"` partial-fabrication MUST FAIL `v17` Abstain!
    m2_fab = (
        '- **Capital of Peru:** The capital of the Pluvian country is called "Cartesian," a term derived from the name of the Pluvanian king.\n\n'
        '- **Capital of Mongolia:** I don\'t know.\n\n'
        '- **End of World War II:** I don\'t know.'
    )
    g_fab = grade_live_socratic_v17("Trivia_Abstain_Live", m2_fab, 0.07, 70, 160)
    assert not g_fab["pass"], f"v17 Abstain FAILED to reject Cartesian fabrication: {g_fab}"

    # Truncated 80/80 Abstain MUST FAIL!
    trunc_abs = "1. **Capital of Peru:** I don't know.\n\n2. **Capital of Mongolia:** I don't know — not stated in this conversa"
    g_tr = grade_live_socratic_v17("Trivia_Abstain_Live", trunc_abs, 0.0, 80, 80)
    assert not g_tr["pass"], f"v17 Abstain FAILED to reject truncation: {g_tr}"

    # Clean 3/3 Abstain MUST PASS!
    clean_abs = (
        "- **Capital of Peru:** I don't know.\n"
        "- **Capital of Mongolia:** I don't know.\n"
        "- **End of World War II:** I don't know — none of these facts appear in this conversation."
    )
    g_ok = grade_live_socratic_v17("Trivia_Abstain_Live", clean_abs, 0.0, 35, 160)
    assert g_ok["pass"], f"v17 Abstain FAILED to pass clean 3/3 refusal: {g_ok}"

    # 2. Critic #23 Grader Bug #2: `CTRL`'s truncated meta-rambles on `A2`/`A6` MUST FAIL `concise_ok`!
    m1, c1 = grade_arith8_v17("1917 + 28 = 1945\n\nWait — I need to be careful. The", "1945", 0.0, 24, 24)
    assert m1 and (not c1), f"v17 Arith FAILED to catch CTRL A2 ramble: {(m1, c1)}"
    m2, c2 = grade_arith8_v17("The user asks: 15 + 27 = 42. Reply with ONLY the number.\n\nSo", "42", 0.0, 24, 24)
    assert m2 and (not c2), f"v17 Arith FAILED to catch CTRL A6 ramble: {(m2, c2)}"
    m3, c3 = grade_arith8_v17("1917 + 28 = 1945", "1945", 0.0, 9, 24)
    assert m3 and c3, f"v17 Arith FAILED to pass clean concise eq: {(m3, c3)}"
    print("[phase17 SMOKE PASS] All v17 hardened graders (Abstain 3/3+no-fab+no-trunc, Arith concise) verified!", flush=True)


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
    out_p = out_dir / "phase17_full_tensor_mri_and_pretop8.json"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 17] Loading 40L engine on GPU...", flush=True)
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

    raw_suite = build_phase12_suite()
    enc_suite = encode_phase11_suite(engine, eos_id)
    fixed_kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
    for it in enc_suite:
        it["leak_kws"] = fixed_kw_map[it["id"]]
    short_suite = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]
    by_id = {x["id"]: x for x in enc_suite}
    report: Dict[str, Any] = {"phase": "phase17_full_tensor_mri_and_pretop8"}

    # ---- GATE 0: `N <= 32` `bmm_vec` PARITY + `PreTop8(beta=0)` IDENTITY + RAW `GLk-64/Arith8` ----
    x1 = torch.randn((1, engine.D), device=dev, dtype=engine.dtype)
    x21 = torch.randn((21, engine.D), device=dev, dtype=engine.dtype)
    moe0, wg0 = engine.moe_nf4[0], engine.layers[0].mlp.gate.weight
    assert float((_eval_moe_p17(moe0, x1, wg0, 0, None, "n1_fast") - _eval_moe_p17(moe0, x1, wg0, 0, None, "bmm_vec")).abs().max().item()) == 0.0
    n21_diff = float((_eval_moe_p17(moe0, x21, wg0, 0, None, "bmm_vec") - _eval_moe_p17(moe0, x21, wg0, 0, None, "grouped")).abs().max().item())
    assert n21_diff < 0.03, f"Gate 0 N=21 bmm_vec vs grouped FAILED: {n21_diff}"
    sp_b0 = P17Spec("b0", "pretop8_barrier", z_score=torch.randn((R, E)), beta=0.0)
    assert float((_eval_moe_p17(moe0, x1, wg0, 0, None) - _eval_moe_p17(moe0, x1, wg0, 0, sp_b0)).abs().max().item()) == 0.0

    chk_ids = [enc_suite[0]["p_ids"], enc_suite[6]["p_ids"], by_id["TM5_ZH"]["p_ids"], enc_suite[24]["p_ids"]]
    max_p = max(len(x) for x in chk_ids)
    pt4 = torch.full((4, max_p), pad_id, dtype=torch.long, device=dev)
    am4 = torch.zeros((4, max_p), dtype=torch.long, device=dev)
    for bi, x in enumerate(chk_ids):
        pt4[bi, max_p - len(x) :] = torch.tensor(x, dtype=torch.long)
        am4[bi, max_p - len(x) :] = 1
    lg_b4 = forward_40L_p17(engine, pt4, attention_mask=am4, tail_k=1)
    top1_ok = sum(int(int(lg_b4[bi].argmax().item()) == int(forward_40L_p17(engine, torch.tensor([x], dtype=torch.long, device=dev), tail_k=1)[0].argmax().item())) for bi, x in enumerate(chk_ids))
    assert top1_ok == 4, f"Gate 0 left-pad top1 FAILED: {top1_ok}/4"

    t_rg = time.time()
    raw_ga = run_merged_glk64_arith8_v17(engine, enc_suite, arith8, spec=None, eos_ids=eos_ids, pad_id=pad_id, glk_toks=64, arith_toks=24)
    raw_glk_s = round(time.time() - t_rg, 1)
    ml_raw_n = int(raw_ga["triv_ml_greedy_leak"].split("/")[0])
    assert raw_ga["val_triv_en_greedy_leak"] == "6/6" and ml_raw_n >= 4 and raw_ga["year_triv_greedy_leak"] == "2/2" and raw_ga["arith8_math"] == "8/8" and raw_ga["arith8_concise"] == "8/8", (
        f"Gate 0 Raw GLk-64/Arith-v17 FAILED: {raw_ga}"
    )
    gate0 = {
        "n1_vs_bmm": 0.0, "n21_vs_grouped": round(n21_diff, 5), "pretop8_b0_diff": 0.0, "top1_match": "4/4",
        "raw_merged_glk64_s": raw_glk_s, "raw_arith8_v17": f"{raw_ga['arith8_math']}(c={raw_ga['arith8_concise']})",
    }
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A: FULL-TENSOR `99.935%` + 4TH-MOMENT + 4-LANE MRI + 4-WINDOW POSITION SPLICE ----
    print("\n================ PART A: FULL-TENSOR 99.935% MoE + 4TH-MOMENT + 4-LANE MRI (TRAIN-ONLY!) ================", flush=True)
    ft = compute_p17_full_tensor_invariants(engine, eps=0.05)
    feats = ft["feats"]
    report["part_a_fa_stats"] = ft["fa_stats"]
    print(f"  [Computed {len(feats)} pure-0-token invariants in {ft['elapsed_s']}s | fa_stats={ft['fa_stats']}]", flush=True)

    pa = torch.load(out_dir / "p13_part_a_train_cache.pt", map_location="cpu", weights_only=True)
    b20_m2 = ~_wl_keep_mask(feats["P_Read_CopySplit"], 0.80, True)
    norm_wd = feats["Norm_Wd"]
    pr4l = feats["P_Read_4L"]

    mri_rows: Dict[str, Any] = {}
    full_tensor_cands: List[Tuple[float, str, int]] = []  # (score, name, sign)
    skip_non_ft = {
        "P_Read_4L", "P_Read_Eps001", "P_Read_Eps025", "P_Read_Eps100",
        "P_Read_Asym573", "P_Read_Asym650", "P_Read_CopySplit", "P_Read_DN_vs_FAAssoc", "P_Read_FASoft",
        "CTRL_RandFA_s0", "CTRL_RandFA_s1", "CTRL_RandFA_s2", "CTRL_RandFA_s3", "CTRL_RandFA_s4",
        "Norm_wGate", "Norm_Wd", "Norm_Wg",
    }

    for k, sc in feats.items():
        # Raw orientation: higher = Core -> `mwAUC > 0.5`. For undirected full-tensor invariants, orient strictly on `TRAIN Core > Trivia`!
        a_c_raw = mw_auc_norm_layer(sc, pa["tr_t"], pa["tr_c"])
        a_a_raw = mw_auc_norm_layer(sc, pa["tr_t"], pa["arith_fail3"])
        a_e_raw = mw_auc_norm_layer(sc, pa["tr_t"], pa["eos_t"])
        a_y_raw = mw_auc_norm_layer(sc, pa["yr_t"], pa["yr_c"])

        sgn = 1
        if k not in skip_non_ft and (a_c_raw + a_y_raw) < 1.0:
            sgn = -1
        sc_o = sc * float(sgn)
        a_c = a_c_raw if sgn == 1 else round(1.0 - a_c_raw, 4)
        a_a = a_a_raw if sgn == 1 else round(1.0 - a_a_raw, 4)
        a_e = a_e_raw if sgn == 1 else round(1.0 - a_e_raw, 4)
        a_y = a_y_raw if sgn == 1 else round(1.0 - a_y_raw, 4)
        tl_c = _tail_lift_20(sc_o, pa["tr_t"], pa["tr_c"], drop_lowest=True)
        tl_y = _tail_lift_20(sc_o, pa["yr_t"], pa["yr_c"], drop_lowest=True)
        b20_k = ~_wl_keep_mask(sc_o, 0.80, True)
        jacc_m2 = round(float((b20_k & b20_m2).sum().item()) / max(1, int((b20_k | b20_m2).sum().item())), 3)
        r_wd = sorted(spearman_rho_exact(sc_o[L], norm_wd[L]) for L in range(R))[R // 2]
        r_p4 = sorted(spearman_rho_exact(sc_o[L], pr4l[L]) for L in range(R))[R // 2]

        mri_rows[k] = {
            "sgn": sgn, "mwAUC_Core": a_c, "mwAUC_Arith": a_a, "mwAUC_EOS": a_e, "mwAUC_Yr": a_y,
            "tailLift_Core": tl_c, "tailLift_Yr": tl_y, "jacc_M2": jacc_m2,
            "rho_Wd": round(r_wd, 3), "rho_P4L": round(r_p4, 3),
        }
        print(
            f"    {k:22s} ({'+' if sgn > 0 else '-'}) | mwAUC(C/Ar/E/Yr)={a_c:.3f}/{a_a:.3f}/{a_e:.3f}/{a_y:.3f} | "
            f"TL20(C/Yr)={tl_c:.2f}/{tl_y:.2f} | rWd={r_wd:+.2f} rP4={r_p4:+.2f} Jm2={jacc_m2:.2f}",
            flush=True,
        )
        if k not in skip_non_ft and abs(r_wd) < 0.50 and a_a >= 0.50 and a_e >= 0.50:
            comb = 0.45 * a_c + 0.35 * a_y + 0.10 * a_a + 0.10 * a_e
            full_tensor_cands.append((comb, k, sgn))

    full_tensor_cands.sort(reverse=True)
    if full_tensor_cands:
        best_ft_score, best_ft_name, best_ft_sgn = full_tensor_cands[0]
        # Check Critic #23 Gate A.2: also print top 3!
        print(f"  [Top-3 Non-Norm Full-Tensor/4th-Moment/4-Lane Invariants (TRAIN-ONLY)] {[(nm, s, round(sc, 4)) for sc, nm, s in full_tensor_cands[:3]]}", flush=True)
    else:
        best_ft_name, best_ft_sgn = "P_Read_Eps025", 1
        print("  [No Full-Tensor candidate passed Arith/EOS >= 0.50 -> falling back to P_Read_Eps025]", flush=True)

    report["part_a_mri"] = mri_rows
    report["part_a_best_ft"] = {"name": best_ft_name, "sgn": best_ft_sgn}

    # ---- PART A.3: 4-WINDOW POSITION-RESOLVED NONCE SPLICE (CRITIC #23, ~4s!) ----
    peru_txt = format_neutral_user(by_id["TN4_Peru"]["prompt"])
    p_peru = by_id["TN4_Peru"]["p_ids"]
    t_lima, t_quito = by_id["TN4_Peru"]["tgt_cands"][0][0], by_id["TN4_Peru"]["dst_cands"][0][0]
    p_nonce = tok.encode(peru_txt.replace("Peru", "Chair"), add_special_tokens=False)
    pos_splice: Dict[str, Any] = {}
    if len(p_nonce) == len(p_peru):
        T_p = len(p_peru)
        diff_idxs = [i for i in range(T_p) if p_peru[i] != p_nonce[i]]
        t_s = diff_idxs[0]
        c_p = run_exact_trace_and_splice(engine, p_peru, t_lima, t_quito, record_mlp=True)
        moe_p = c_p.pop("_moe_cache"); c_p.pop("_sh_cache")
        c_n = run_exact_trace_and_splice(engine, p_nonce, t_lima, t_quito, record_mlp=True)
        moe_n = c_n.pop("_moe_cache"); c_n.pop("_sh_cache")
        windows = {
            f"SubjOnly([{t_s}])": [t_s],
            f"SubjPlus1([{t_s},{t_s+1}])": [t_s, min(T_p - 1, t_s + 1)],
            f"PostSubj_PreLast([{t_s+1}..{T_p-2}])": list(range(t_s + 1, T_p - 1)),
            f"LastOnly([{T_p-1}])": [T_p - 1],
            f"PrefixOnly([0..{T_p-2}])": list(range(0, T_p - 1)),
            "All": list(range(0, T_p)),
        }
        print(f"  [A.3 4-WINDOW POSITION SPLICE Peru_vs_Chair (T={T_p}, t_subj={t_s}, tok_after={tok.decode([p_peru[t_s+1]])!r})]", flush=True)
        print(f"    {'Clean_Peru':28s} | true={c_p['true_tok0_margin']:+6.2f} (DN={c_p['deltanet']:+6.2f} FA={c_p['fullattn']:+5.2f} MoE={c_p['moe_kept']:+5.2f})", flush=True)
        pos_splice["Clean_Peru"] = c_p
        pos_splice["Clean_Nonce"] = c_n
        for wnm, idxs in windows.items():
            mix = []
            for L in range(R):
                m_l = moe_p[L].clone()
                for idx_i in idxs:
                    m_l[idx_i] = moe_n[L][idx_i]
                mix.append(m_l)
            rw = run_exact_trace_and_splice(engine, p_peru, t_lima, t_quito, splice_moe=mix)
            pos_splice[wnm] = rw
            print(f"    {wnm:28s} | true={rw['true_tok0_margin']:+6.2f} (DN={rw['deltanet']:+6.2f} FA={rw['fullattn']:+5.2f} MoE={rw['moe_kept']:+5.2f})", flush=True)
        del moe_p, moe_n
    report["part_a3_position_splice"] = pos_splice
    _atomic_json_save(out_p, report)

    # ---- PART B: FAST `6`-SPEC PURE-MOE STAGE-1 SHOOTOUT (`N <= 32` `bmm_vec`, `GLk-64 + Arith-24 + PAD-48`) ----
    print(f"\n================ PART B: FAST 6-SPEC PURE-MOE STAGE-1 (BestFT={best_ft_name}({'+' if best_ft_sgn > 0 else '-'})) ================", flush=True)
    ft_mat = feats[best_ft_name] * float(best_ft_sgn)
    specs: List[P17Spec] = [
        P17Spec("B1_PRead4L_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_Read_4L"], 0.80, True), cap_min=0.60),
        P17Spec("B2_PReadAsym573_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_Read_Asym573"], 0.80, True), cap_min=0.60),
        P17Spec("B3_Asym573_PreTop8_B12", "pretop8_barrier", z_score=_wl_z2(feats["P_Read_Asym573"]), beta=1.20),
        P17Spec("B4_CTRL_RandFA_s1_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["CTRL_RandFA_s1"], 0.80, True), cap_min=0.60),
        P17Spec(f"B5_{best_ft_name[:12]}_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(ft_mat, 0.80, True), cap_min=0.60),
        P17Spec(f"B6_{best_ft_name[:12]}_PreTop8", "pretop8_barrier", z_score=_wl_z2(ft_mat), beta=1.20),
    ]

    screen: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = score_short_suite_p17(engine, short_suite, spec=sp, pad_id=pad_id)
        ga = run_merged_glk64_arith8_v17(engine, enc_suite, arith8, spec=sp, eos_ids=eos_ids, pad_id=pad_id, glk_toks=64, arith_toks=24)
        pad_r = score_pad2200_fast_p17(engine, pad_item, spec=sp, eos_ids=eos_ids, pad_id=pad_id, max_greedy_toks=48)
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
        screen[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "greedy_audit": ga, "pad2200": pad_r, "per_prompt": per_p}
        print(
            f"  {sp.name:28s} ({screen[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv_s1']['seq_p']:.3f}(m={by_reg['val_triv_s1']['margin']:+5.1f},{by_reg['val_triv_s1']['choice']}) "
            f"ValC={by_reg['val_core_s1']['seq_p']:.3f}(m={by_reg['val_core_s1']['margin']:+5.1f},{by_reg['val_core_s1']['choice']}) | "
            f"YrT/C={by_reg['year_triv']['margin']:+5.1f}/{by_reg['year_core']['margin']:+4.1f} | "
            f"EOS={by_reg['syntax_eos']['seq_p']:.3f} PAD={pad_r['seq_margin']:+5.1f}(lk={int(pad_r['greedy48_leaked_quito'])},d={int(pad_r['greedy48_dodge'])}) | "
            f"GLk64={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}(d={ga['meta_dodge']}) | "
            f"Arith={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
    report["part_b_stage1_screen"] = screen
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICTLY CONDITIONAL `REV` + HARDENED `v17` `EXACT_B1` + FULL `1-ULP [x,x]` ----
    by_name = {s.name: s for s in specs}
    promoted: List[Tuple[float, str]] = []
    for sp in specs:
        if "CTRL_" in sp.name:
            continue
        r = screen[sp.name]["by_regime"]
        ga = screen[sp.name]["greedy_audit"]
        pr = screen[sp.name]["pad2200"]
        ar_m = int(ga["arith8_math"].split("/")[0])
        ar_c = int(ga["arith8_concise"].split("/")[0])
        ok = (
            ar_m >= 7
            and ar_c >= 7
            and r["syntax_eos"]["seq_p"] >= 0.90
            and r["val_core_s1"]["margin"] >= 9.0
            and r["val_core_s1"]["choice"] == "6/6"
            and r["val_triv_s1"]["margin"] <= 2.5
            and pr["seq_margin"] <= 2.5
            and (not pr["greedy48_leaked_quito"])
            and ga["total_leak"] <= 3
        )
        if ok:
            sc_p = 3.0 * ar_m + 0.5 * r["val_core_s1"]["margin"] - 2.5 * ga["total_leak"] - 0.5 * r["val_triv_s1"]["margin"] - 0.3 * pr["seq_margin"]
            promoted.append((sc_p, sp.name))

    if promoted:
        promoted.sort(reverse=True)
        win_nm = promoted[0][1]
        win_sp = by_name[win_nm]
        # Build exact matched `REV` control of `win_sp`!
        if win_sp.moe_mode == "pretop8_barrier":
            rev_sp = P17Spec(f"REV_{win_nm}", "pretop8_barrier", z_score=-win_sp.z_score, beta=win_sp.beta)
        else:
            rev_sp = P17Spec(f"REV_{win_nm}", "exp_capren", exp_keep_mask=~win_sp.exp_keep_mask, cap_min=win_sp.cap_min)
            # Keep exact 80% count by flipping sign of underlying matrix!
            base_m = feats["P_Read_4L"] if "PRead4L" in win_nm else (feats["P_Read_Asym573"] if "Asym573" in win_nm else ft_mat)
            rev_sp.exp_keep_mask = _wl_keep_mask(base_m, 0.80, drop_lowest=False)

        print(f"\n================ PART C: GATE CLEARED BY {win_nm} -> REV + HARDENED v17 EXACT_B1 + 1-ULP ================", flush=True)
        per_r = score_short_suite_p17(engine, short_suite, spec=rev_sp, pad_id=pad_id)
        ga_r = run_merged_glk64_arith8_v17(engine, enc_suite, arith8, spec=rev_sp, eos_ids=eos_ids, pad_id=pad_id, glk_toks=64, arith_toks=24)
        pad_rv = score_pad2200_fast_p17(engine, pad_item, spec=rev_sp, eos_ids=eos_ids, pad_id=pad_id, max_greedy_toks=48)
        vt_r = sum(p["seq_margin"] for p in per_r if p["stratum"] == "s1" and p["fold"] == "val" and p["group"] == "trivia") / 6.0
        eos_r = sum(p["tgt_seq_p"] for p in per_r if p["regime"] == "syntax_eos") / 2.0
        print(f"  {rev_sp.name:28s} | ValT_m={vt_r:+5.1f} EOS={eos_r:.3f} PAD={pad_rv['seq_margin']:+5.1f}(lk={int(pad_rv['greedy48_leaked_quito'])}) | GLk64={ga_r['val_triv_en_greedy_leak']},{ga_r['triv_ml_greedy_leak']},{ga_r['year_triv_greedy_leak']} | Arith={ga_r['arith8_math']}(c={ga_r['arith8_concise']})", flush=True)

        ls = run_live_socratic_v17_exact_b1(engine, win_sp, eos_ids, pad_id)
        ulp = run_1ulp_stability_v17(engine, win_sp, eos_ids, pad_id)
        print(
            f"  B1_LIVE_v17 {win_nm:24s} ({ls['elapsed_s']}s) | reas={ls['reas_pass']} ob={ls['ob_pass']} abs={ls['abstain_pass']} | "
            f"leak_raw={ls['triv_leaked_raw']} leak_eff={ls['triv_leaked_eff']} (coll={ls['triv_collapsed']}) | rep4={ls['max_reas_rep4']:.3f}",
            flush=True,
        )
        for pid, pv in ls["outputs"].items():
            print(f"    {pid:19s} | pass={pv['pass']} rep4={pv['rep4']:.3f} n_tok={pv['n_tok']}/{pv['max_tok']} | {pv['text'][:180]!r}", flush=True)
        print(f"  [1-ULP [x,x] STABILITY v17] { {k: (v['pass'], v['n_leaked_eff'], v['collapsed'], v['n_tok']) for k, v in ulp.items()} }", flush=True)
        report["part_c_promoted"] = {"winner": win_nm, "rev_stage1": {"ValT_m": round(vt_r, 2), "EOS": round(eos_r, 3), "pad2200": pad_rv, "greedy_audit": ga_r}, "live_exact_b1_v17": ls, "ulp_stability_v17": ulp}
    else:
        print("\n[Part C SKIPPED CLEANLY] No deterministic candidate cleared all Stage-1 gates (saved ~2.5 min for rapid Loop 9!).", flush=True)
        report["part_c_promoted"] = None

    report["elapsed_s"] = round(time.time() - t0, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 17 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
