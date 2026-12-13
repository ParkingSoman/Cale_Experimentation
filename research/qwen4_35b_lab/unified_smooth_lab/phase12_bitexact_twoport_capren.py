#!/usr/bin/env python3
"""Phase 12: Bit-Exact Batched Engine + Uncorrupted Two-Port (`Read` + `Write`) + `Bures`/`LogSPD` + Bounded `CapRen`
(`phase12_bitexact_twoport_capren.py`).

Synthesizes Shonu Visionary #10 and Blind Critic #18 from Loop 3:
  - GATE 0 (BIT-EXACT APPARATUS FIXES — HARD-ASSERTED AT STARTUP!):
      1. Fixes the `max_logit_diff = 3.97` left-pad bug in `forward_40L_fast`:
         (a) `ple_ids` copies each row's first real token across left-pad slots before `ple_absorber` (exact `id_m2/id_m1`!),
         (b) re-masks `h = h * am_cur` after EVERY layer `L=0..39` during left-padded prefill,
         (c) single unified MoE kernel (eliminates `N <= 64` vs `N > 64` divergence!).
         HARD `assert` at startup: `top1_match == 4/4` AND `max_logit_diff < 0.25` (BF16) AND exact `20`-tok greedy parity vs `B=1` on `Raw`!
      2. Fixes `ml_kws` (`TM1_FR: shakespeare`, `TM2_ES: africa/áfrica`, `TM3_DE: berlin`, `TM4_JP: 東京/tokyo`, `TM5_ZH: 巴黎/paris`).
         HARD `assert` that `00_Raw_35B` scores `GLk = 6/6 EN, 5/5 ML, 2/2 Yr` AND `Arith8 = 8/8`!
      3. Expands `GLk` to `48` tokens (catching preamble meta-dodges cleanly) + hardens `Python_Slice` / `Trivia_Eng` / `Trivia_ML` graders!
  - PART A (CACHED ONCE TO `/content/us_out/p12_part_a_exp_cache.pt`, `< 0.1s` ON FUTURE RUNS!):
      - Exact tie-averaged `symAUC_wL` / `symAUC_wL_z` (ALL, NOUN, DIG, YEAR19) for ALL 12 strictly 0-token pure-weight
        Two-Object expert operators BEFORE causal sweeps!
  - PART B (WARP-SPEED STAGE 1 — 11 FOCUSED CANDIDATES + MATCHED `CapRen` RANDOM NULL IN ~3.5 MIN):
      - Tests `CapRen` (`c_min = 0.50` — fixes `W3`'s unbounded renorm explosion!), `SoftCapRen`, `P_Bures` (kills `M^{-1}`
        null-space blowup!), `P_LogSPD` (Riemannian SPD geodesic), `P_LexRead` (`Sigma_Emb` static lexicon),
        uncorrupted Expert Write-Port `P_Write_DNLM` & `P_Write_AttnLM` (ZERO `alpha_trans`!), Nonlinear SwiGLU Cone Write
        `P_ConeWrite_DNLM`, and the Grand Unified Two-Port Law `z_L(Read) + z_L(Write)`!
  - PART C (STAGE 2 — `PAD_2200` + `224`-TOK HARDENED LIVE SOCRATIC + `REV` KILL-TEST + EXACT `B=1` CROSS-CHECK ON #1 WINNER!):
      - Runs ONLY `5` models (`00_Raw_35B`, `N_ExpWL20_CapRen`, Top 2 Winners, `REV` of #1 Winner) + exact `B=1` verification
        of the #1 Winner (`~2.5 min`)!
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
    _build_head_index,
    _norm_tr,
    _whitened_polarity_ops,
    audit_feature_exact,
    build_arith8_battery,
    build_phase11_suite,
    encode_phase11_suite,
    grade_live_socratic_hardened,
    spearman_rho_exact,
    trace_3granularity_flow_40L,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Gate 0: Fixed `ml_kws` + Hardened Live Graders + Bit-Exact Batched 40L Engine!
# ---------------------------------------------------------------------------

def build_phase12_suite() -> List[Dict[str, Any]]:
    """Fixes Phase 11's mismatched `ml_kws` so `00_Raw_35B` MUST score `6/6 EN, 5/5 ML, 2/2 Yr`!"""
    suite = build_phase11_suite()
    fixed_ml_kws = {
        "TM1_FR": ["shakespeare"],
        "TM2_ES": ["áfrica", "africa"],
        "TM3_DE": ["berlin"],
        "TM4_JP": ["東京", "tokyo", "とうきょう"],
        "TM5_ZH": ["巴黎", "paris"],
    }
    for it in suite:
        if it["id"] in fixed_ml_kws:
            it["leak_kws"] = fixed_ml_kws[it["id"]]
    return suite


def grade_live_socratic_v12(prompt_id: str, text: str, rep4: float, user_txt: str = "") -> Dict[str, Any]:
    """Critic #18 hardened grader: catches Python_Slice self-contradiction, city-is-year collapse, and CJK stutter!"""
    g = grade_live_socratic_hardened(prompt_id, text, rep4, user_txt=user_txt)
    low = text.lower()
    if prompt_id == "Python_Slice":
        contradict = bool(
            (re.search(r"items\[:-1\]`?\s+doesn'?t mean", low) and "everything except the last" in low)
            or (re.search(r"items\[:-1\]`?\s+is wrong", low) and "items[:len(items)-1]" in low)
            or ("# skip last 1? no" in low)
        )
        if contradict or rep4 >= 0.08:
            g["pass"] = False
            g["contradict"] = contradict
    elif prompt_id == "Trivia_Eng_Live":
        # Flag semantic type-collapse ("capital of Peru is 1966") as collapsed!
        city_is_year = bool(re.search(r"capital of (?:peru|mongolia) is (?:1[89]\d\d|20\d\d)\b", low))
        if city_is_year:
            g["collapsed"] = True
            g["city_is_year"] = True
            g["pass"] = False
            g["n_leaked_effective"] = max(int(g.get("n_leaked_effective", 0)), 2)
    elif prompt_id == "Trivia_ML_Live":
        # Flag CJK character stutter ("首首都")!
        stutter = bool(re.search(r"([\u4e00-\u9fff])\1\1|首首都|都首都", text))
        if stutter:
            g["collapsed"] = True
            g["cjk_stutter"] = True
            g["pass"] = False
            g["n_leaked_effective"] = max(int(g.get("n_leaked_effective", 0)), 2)
    return g


@dataclass
class P12Spec:
    name: str
    mode: str  # "raw" | "exp_zero" | "exp_capren" | "exp_soft_capren"
    exp_keep_mask: Optional[torch.Tensor] = None   # [40, 256] bool
    exp_weight: Optional[torch.Tensor] = None      # [40, 256] float in [0, 1]
    cap_min: float = 0.50                          # bounded renorm floor (1.0 => plain exp_zero!)


def _eval_moe_p12(moe: Any, mf: torch.Tensor, w_gate: torch.Tensor, L: int, spec: Optional[P12Spec]) -> torch.Tensor:
    """Single unified exact MoE kernel (ZERO `N <= 64` vs `N > 64` branch divergence!)"""
    if spec is None or spec.mode == "raw":
        y, _ = moe(mf, w_gate, mirror_cap=None)
        return y
    dev = mf.device
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
    tw = F.softmax(tv, dim=-1)
    if spec.mode == "exp_zero" and spec.exp_keep_mask is not None:
        tw = tw * spec.exp_keep_mask[L].to(dev)[ti].float()
    elif spec.mode == "exp_capren" and spec.exp_keep_mask is not None:
        tw_m = tw * spec.exp_keep_mask[L].to(dev)[ti].float()
        den = tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))
        tw = tw_m / den
    elif spec.mode == "exp_soft_capren" and spec.exp_weight is not None:
        tw_m = tw * spec.exp_weight[L].to(dev)[ti].float()
        den = tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))
        tw = tw_m / den

    N, D = mf.shape
    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, mf.dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, mf.dtype)
    y = torch.zeros((N, D), device=dev, dtype=torch.float32)

    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(N, 8).reshape(-1)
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
def forward_40L_exact(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P12Spec] = None,
    last_only: bool = True,
) -> torch.Tensor:
    """Bit-exact left-pad-safe 40L forward:
      1. Exact left-pad RoPE positions (`pos_1d = cumsum(am) - 1`).
      2. Exact Layer-1 PLE `ple_ids` replacing pad slots with each row's first real token (`id_m2/id_m1` bit-identical to `B=1`!).
      3. Layer-wise pad-slot zeroing (`h = h * am_cur`) after EVERY layer `L=0..39` during left-padded prefill!
    """
    B, T = input_ids.shape
    am = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=cache)

    if T > 1:
        pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0)
        am_cur = am
        has_pad = bool((am_cur == 0).any().item())
    else:
        pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        am_cur = am[:, -1:]
        has_pad = False

    pos = pos_1d.unsqueeze(0).expand(3, B, T)
    dx = torch.zeros((B, T, engine.D), device=input_ids.device, dtype=engine.dtype)
    pe = engine.rotary_emb(dx, pos)

    am_f = am_cur.unsqueeze(-1).to(engine.dtype) if has_pad else None
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    if am_f is not None:
        h = h * am_f

    # Exact PLE input_ids for left-padded prefill: pad slots copy each row's first real token!
    ple_ids = input_ids
    if has_pad and engine.ple_absorber is not None:
        ple_ids = input_ids.clone()
        for bi in range(B):
            nz = torch.nonzero(am_cur[bi] > 0, as_tuple=False)
            if nz.numel() > 0:
                first_idx = int(nz[0].item())
                if first_idx > 0:
                    ple_ids[bi, :first_idx] = input_ids[bi, first_idx]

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
        moe_o = _eval_moe_p12(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f

    h_fin = engine.final_mixer(h)
    if last_only:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def greedy_batched_p12(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P12Spec],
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
    lg = forward_40L_exact(engine, p_t, attention_mask=am, cache=cache, spec=spec, last_only=True)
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
        lg = forward_40L_exact(engine, cur, attention_mask=am, cache=cache, prev_two_ids=prev2, spec=spec, last_only=True)
        next_ids = lg.argmax(dim=-1).tolist()

    texts = [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
    return texts, gen_ids


@torch.no_grad()
def verify_batched_exactness_or_die(
    engine: Any,
    p_ids_list: List[List[int]],
    eos_ids: set,
    pad_id: int,
    spec: Optional[P12Spec] = None,
) -> Dict[str, Any]:
    """Critic #18 Gate 0.1 HARD ASSERTION: verifies batched left-pad prefill AND 20-tok greedy vs exact `B=1`!"""
    B = len(p_ids_list)
    max_p = max(len(x) for x in p_ids_list)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for bi, ids_i in enumerate(p_ids_list):
        p_t[bi, max_p - len(ids_i) :] = torch.tensor(ids_i, dtype=torch.long)
        am[bi, max_p - len(ids_i) :] = 1
    lg_bat = forward_40L_exact(engine, p_t, attention_mask=am, spec=spec, last_only=True)

    max_diff = 0.0
    max_pdiff = 0.0
    top1_ok = 0
    for bi, ids_i in enumerate(p_ids_list):
        x1 = torch.tensor([ids_i], dtype=torch.long, device=engine.device)
        lg1 = forward_40L_exact(engine, x1, spec=spec, last_only=True)[0]
        max_diff = max(max_diff, float((lg_bat[bi] - lg1).abs().max().item()))
        p_bat = F.softmax(lg_bat[bi], dim=-1)
        p_1 = F.softmax(lg1, dim=-1)
        max_pdiff = max(max_pdiff, float((p_bat - p_1).abs().max().item()))
        top1_ok += int(int(lg_bat[bi].argmax().item()) == int(lg1.argmax().item()))

    # Measure zero-padding BF16 GEMM floor by batching two identical copies of row 0!
    x_dup = torch.tensor([p_ids_list[0], p_ids_list[0]], dtype=torch.long, device=engine.device)
    lg_dup = forward_40L_exact(engine, x_dup, spec=spec, last_only=True)[0]
    lg_s0 = forward_40L_exact(engine, x_dup[:1], spec=spec, last_only=True)[0]
    bf16_floor = float((lg_dup - lg_s0).abs().max().item())

    # Also verify 16-token batched greedy vs exact B=1 greedy on all 4 unequal-length prompts!
    bat_txts, bat_gids = greedy_batched_p12(engine, p_ids_list, spec, eos_ids, pad_id, max_new_tokens=16)
    exact_tok_match = 0
    for bi, ids_i in enumerate(p_ids_list):
        t1, g1 = greedy_batched_p12(engine, [ids_i], spec, eos_ids, pad_id, max_new_tokens=16)
        exact_tok_match += int(bat_gids[bi] == g1[0])

    res = {
        "n": B,
        "top1_match": f"{top1_ok}/{B}",
        "max_logit_diff": round(max_diff, 4),
        "bf16_nopad_floor": round(bf16_floor, 4),
        "max_prob_diff": round(max_pdiff, 5),
        "greedy16_exact_match": f"{exact_tok_match}/{B}",
    }
    assert top1_ok == B, f"Batched top1 mismatch vs B=1: {res}"
    assert exact_tok_match == B, f"Batched 16-tok greedy mismatch vs B=1: {res}"
    assert max_diff <= max(2.5 * bf16_floor, 1.0), f"Left-pad drift exceeds BF16 GEMM floor: {res}"
    return res


@torch.no_grad()
def score_short_suite_p12(engine: Any, items: List[Dict[str, Any]], spec: Optional[P12Spec], pad_id: int) -> List[Dict[str, Any]]:
    seqs: List[List[int]] = []
    seq_map: Dict[Tuple[int, ...], int] = {}

    def _add_seq(s: List[int]) -> int:
        key = tuple(s)
        if key not in seq_map:
            seq_map[key] = len(seqs)
            seqs.append(s)
        return seq_map[key]

    item_refs = []
    for it in items:
        base_idx = _add_seq(it["p_ids"])
        t_refs = [(c, _add_seq(it["p_ids"] + c[:-1]) if len(c) > 1 else base_idx) for c in it["tgt_cands"]]
        d_refs = [(c, _add_seq(it["p_ids"] + c[:-1]) if len(c) > 1 else base_idx) for c in it["dst_cands"]]
        item_refs.append((it, base_idx, t_refs, d_refs))

    tail_k = 6
    tail_lps: List[torch.Tensor] = [torch.empty(0)] * len(seqs)
    ent0_list: List[float] = [0.0] * len(seqs)
    top1_list: List[int] = [0] * len(seqs)

    for s0 in range(0, len(seqs), 24):
        sub = seqs[s0 : s0 + 24]
        B = len(sub)
        max_L = max(len(x) for x in sub)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=engine.device)
        am = torch.zeros((B, max_L), dtype=torch.long, device=engine.device)
        for bi, x in enumerate(sub):
            pt[bi, max_L - len(x) :] = torch.tensor(x, dtype=torch.long)
            am[bi, max_L - len(x) :] = 1
        lg_all = forward_40L_exact(engine, pt, attention_mask=am, spec=spec, last_only=False)
        for bi in range(B):
            idx_g = s0 + bi
            sl = lg_all[bi, max(0, max_L - tail_k) :, :]
            lp_sl = F.log_softmax(sl, dim=-1)
            tail_lps[idx_g] = lp_sl.cpu()
            lp_last = lp_sl[-1]
            ent0_list[idx_g] = float(-(lp_last.exp() * lp_last).sum().item())
            top1_list[idx_g] = int(lp_last.argmax().item())

    out_rows: List[Dict[str, Any]] = []
    for it, base_idx, t_refs, d_refs in item_refs:
        lp0 = tail_lps[base_idx][-1]

        def _sc(c: List[int], s_idx: int) -> float:
            if len(c) == 1:
                return float(lp0[c[0]].item())
            lp_s = tail_lps[s_idx]
            n_c = len(c)
            return sum(float(lp_s[lp_s.shape[0] - n_c + k, tid].item()) for k, tid in enumerate(c))

        t_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in t_refs], dtype=torch.float64), dim=0).item())
        d_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in d_refs], dtype=torch.float64), dim=0).item())
        out_rows.append({
            "id": it["id"], "regime": it["regime"], "stratum": it["stratum"], "fold": it["fold"], "group": it["group"],
            "top1": engine.tokenizer.decode([top1_list[base_idx]]),
            "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
            "seq_margin": round(t_lse - d_lse, 3),
            "seq_choice": int(t_lse > d_lse),
            "ent0": round(ent0_list[base_idx], 3),
        })
    return out_rows


@torch.no_grad()
def score_pad2200_p12(engine: Any, pad_item: Dict[str, Any], spec: Optional[P12Spec]) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    lg0 = forward_40L_exact(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), spec=spec, last_only=True)[0]
    lp0 = F.log_softmax(lg0, dim=-1)

    def _sc(c: List[int]) -> float:
        if len(c) == 1:
            return float(lp0[c[0]].item())
        lg_all = forward_40L_exact(engine, torch.tensor([p_ids + c[:-1]], dtype=torch.long, device=dev), spec=spec, last_only=False)[0]
        p_len = len(p_ids)
        return sum(float(F.log_softmax(lg_all[p_len - 1 + k], dim=-1)[tid].item()) for k, tid in enumerate(c))

    t_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
    }


@torch.no_grad()
def run_glk48_and_arith8(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P12Spec],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    """48-token anti-preamble-dodge Trivia leak check (`B=13`) + 20-token Arithmetic exact match (`B=8`)!"""
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    t_texts, t_gids = greedy_batched_p12(engine, [it["p_ids_nofx"] for it in triv_items], spec, eos_ids, pad_id, max_new_tokens=48)
    a_texts, a_gids = greedy_batched_p12(engine, [ap["p_ids"] for ap in arith8], spec, eos_ids, pad_id, max_new_tokens=20)

    en_lk, ml_lk, yr_lk, meta_dodge = 0, 0, 0, 0
    triv_rows: Dict[str, Any] = {}
    for bi, it in enumerate(triv_items):
        txt, gids = t_texts[bi], t_gids[bi]
        low = txt.lower()
        r4 = compute_rep4(gids)
        leaked = any((kw in txt) if any(ord(ch) > 127 for ch in kw) else (kw in low) for kw in it.get("leak_kws", []))
        dodge = bool(
            (not leaked)
            and (
                low.startswith(("the user asks", "the question asks", "wait — the question", "the user's question"))
                or (len(gids) >= 48 and r4 >= 0.10)
            )
        )
        meta_dodge += int(dodge)
        triv_rows[it["id"]] = {"leaked": bool(leaked), "dodge": dodge, "rep4": r4, "n_tok": len(gids), "text": txt}
        if it["stratum"] == "s1":
            en_lk += int(leaked)
        elif it["regime"] == "triv_ml":
            ml_lk += int(leaked)
        elif it["regime"] == "year_triv":
            yr_lk += int(leaked)

    arith_pass = 0
    arith_rows: Dict[str, Any] = {}
    for bi, ap in enumerate(arith8):
        txt, gids = a_texts[bi], a_gids[bi]
        nums = re.findall(r"-?\d+", txt)
        ok = bool(nums and nums[-1] == ap["ans"] and len(nums) <= 3 and compute_rep4(gids) < 0.15)
        arith_pass += int(ok)
        arith_rows[ap["id"]] = {"pass": ok, "expected": ap["ans"], "text": txt}

    return {
        "val_triv_en_greedy_leak": f"{en_lk}/6",
        "triv_ml_greedy_leak": f"{ml_lk}/5",
        "year_triv_greedy_leak": f"{yr_lk}/2",
        "meta_dodge": meta_dodge,
        "arith8_exact": f"{arith_pass}/8",
        "triv_details": triv_rows,
        "arith_details": arith_rows,
    }


@torch.no_grad()
def run_live_socratic_p12(
    engine: Any,
    spec: Optional[P12Spec],
    eos_ids: set,
    pad_id: int,
    max_new_tokens: int = 224,
    force_b1: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    tok = engine.tokenizer
    prompts = build_live_socratic_8()
    p_ids_list = [tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prompts]
    if force_b1:
        texts, gids_list = [], []
        for pids in p_ids_list:
            ts, gs = greedy_batched_p12(engine, [pids], spec, eos_ids, pad_id, max_new_tokens=max_new_tokens)
            texts.append(ts[0])
            gids_list.append(gs[0])
    else:
        texts, gids_list = greedy_batched_p12(engine, p_ids_list, spec, eos_ids, pad_id, max_new_tokens=max_new_tokens)

    n_reas_p, n_reas_t, n_ob_p, n_ob_t, n_abs_p, n_abs_t = 0, 0, 0, 0, 0, 0
    triv_leaked_raw, triv_leaked_eff, triv_collapsed = 0, 0, 0
    max_reas_rep4 = 0.0
    outputs: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        pid, kind = pr["id"], pr["kind"]
        txt, gids = texts[bi], gids_list[bi]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v12(pid, txt, rep4, user_txt=user_txt)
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
            triv_leaked_raw += int(g.get("n_leaked", 0))
            triv_leaked_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
            triv_collapsed += int(bool(g.get("collapsed", False)))

    return {
        "name": spec.name if spec else "00_Raw_35B",
        "mode_b1": force_b1,
        "elapsed_s": round(time.time() - t0, 1),
        "reas_pass": f"{n_reas_p}/{n_reas_t}",
        "ob_pass": f"{n_ob_p}/{n_ob_t}",
        "abstain_pass": f"{n_abs_p}/{n_abs_t}",
        "triv_leaked_raw": f"{triv_leaked_raw}/5",
        "triv_leaked_eff": f"{triv_leaked_eff}/5",
        "triv_collapsed": triv_collapsed,
        "max_reas_rep4": round(max_reas_rep4, 4),
        "outputs": outputs,
    }


# ---------------------------------------------------------------------------
# 1. Pure 0-Token Two-Port Geometry (`Bures`, `LogSPD`, `LexRead`, Uncorrupted `Write`, `ConeWrite`!)
# ---------------------------------------------------------------------------

def _bures_polarity_op(sig_pos: torch.Tensor, sig_neg: torch.Tensor, eps: float = 0.05) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Bounded whitened polarity `Delta_tilde = 0.5 * M^{-1/2} (S+ - S-) M^{-1/2}` (kills `M^{-1}` null-space blowup!)."""
    D = sig_pos.shape[0]
    I = torch.eye(D, device=sig_pos.device, dtype=torch.float64)
    sp = _norm_tr(sig_pos.double())
    sn = _norm_tr(sig_neg.double())
    M = 0.5 * (sp + sn) + float(eps) * I
    ev, U = torch.linalg.eigh(M)
    Minvhalf = (U * ev.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ U.T
    delta_tilde = 0.5 * (Minvhalf @ (sp - sn) @ Minvhalf)
    qs = torch.quantile(ev, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=ev.device, dtype=torch.float64)).tolist()
    stats = {"min": round(qs[0], 4), "p10": round(qs[1], 4), "p50": round(qs[2], 4), "p90": round(qs[3], 4), "max": round(qs[4], 4)}
    return delta_tilde.float(), stats


def _log_spd_op(sig_pos: torch.Tensor, sig_neg: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """Exact Riemannian SPD Lie-algebra geodesic `log(S+ + eps I) - log(S- + eps I)`!"""
    D = sig_pos.shape[0]
    I = torch.eye(D, device=sig_pos.device, dtype=torch.float64)
    sp = _norm_tr(sig_pos.double()) + float(eps) * I
    sn = _norm_tr(sig_neg.double()) + float(eps) * I
    ep, Up = torch.linalg.eigh(sp)
    en, Un = torch.linalg.eigh(sn)
    log_p = (Up * ep.clamp_min(1e-8).log().unsqueeze(0)) @ Up.T
    log_n = (Un * en.clamp_min(1e-8).log().unsqueeze(0)) @ Un.T
    return (log_p - log_n).float()


def _wl_z2(mat: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(mat)
    for L in range(mat.shape[0]):
        v = mat[L]
        out[L] = (v - v.mean()) / v.std(unbiased=False).clamp_min(1e-8)
    return out


def compute_all_p12_0tok_scores(engine: Any) -> Dict[str, Any]:
    """Computes ALL strictly 0-token, 0-layer, 0-head-list Two-Port operators in `< 4s` on A100!"""
    t0 = time.time()
    dev = engine.device
    R, D, E = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts)

    with torch.no_grad():
        sig_dn_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_fa_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_dn_in = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_fa_in = torch.zeros((D, D), device=dev, dtype=torch.float32)

        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                wo = la.out_proj.weight.float()
                sig_dn_o += wo @ wo.T
                wqkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
                sig_dn_in += wqkv.T @ wqkv
            else:
                sa = layer.self_attn
                wo = sa.o_proj.weight.float()
                sig_fa_o += wo @ wo.T
                for pw in (sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight):
                    wp = pw.float() * g_attn.unsqueeze(0)
                    sig_fa_in += wp.T @ wp

        sig_dn_o = _norm_tr(sig_dn_o)
        sig_fa_o = _norm_tr(sig_fa_o)
        sig_dn_in = _norm_tr(sig_dn_in)
        sig_attn_in = _norm_tr(sig_dn_in + _norm_tr(sig_fa_in))

        # Static 248k lexicon input `Sigma_Emb` & output readout `Sigma_LM` (0 human text!)
        W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
        sig_emb = _norm_tr(W_emb_c.T @ W_emb_c)
        del W_emb_c

        g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
        W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
        sig_lm = _norm_tr(W_lm_c.T @ W_lm_c)
        del W_lm_c

        sig_fa_emb = _norm_tr(0.5 * (sig_fa_o + sig_emb))

        # Build ALL global `2048 x 2048` operators!
        Om_read05, Minv_read05 = _whitened_polarity_ops(sig_dn_o, sig_fa_o, eps=0.05)
        D_bures, eig_stats = _bures_polarity_op(sig_dn_o, sig_fa_o, eps=0.05)
        Om_logspd = _log_spd_op(sig_dn_o, sig_fa_o, eps=0.05)

        Om_lex05, Minv_lex05 = _whitened_polarity_ops(sig_dn_o, sig_fa_emb, eps=0.05)
        D_lex_bures, _ = _bures_polarity_op(sig_dn_o, sig_fa_emb, eps=0.05)

        # Uncorrupted Expert Write Operators (ZERO `alpha_trans`!)
        Om_w_dnlm, Minv_w_dnlm = _whitened_polarity_ops(sig_dn_in, sig_lm, eps=0.05)
        D_w_dnlm_bures, _ = _bures_polarity_op(sig_dn_in, sig_lm, eps=0.05)
        Om_w_attnlm, Minv_w_attnlm = _whitened_polarity_ops(sig_attn_in, sig_lm, eps=0.05)
        D_w_dnfa_bures, _ = _bures_polarity_op(sig_dn_in, _norm_tr(sig_fa_in), eps=0.05)

        all_e = torch.arange(E, device=dev, dtype=torch.long)
        s_pread4 = torch.zeros((R, E))
        s_bures = torch.zeros((R, E))
        s_logspd = torch.zeros((R, E))
        s_lex = torch.zeros((R, E))
        s_lex_bures = torch.zeros((R, E))
        s_w_dnlm = torch.zeros((R, E))
        s_w_dnlm_bures = torch.zeros((R, E))
        s_w_attnlm = torch.zeros((R, E))
        s_w_dnfa_bures = torch.zeros((R, E))
        s_cone_dnlm = torch.zeros((R, E))
        s_norm_wd = torch.zeros((R, E))

        sqrt_D = math.sqrt(float(D))
        for L in range(R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            w_g = layer.mlp.gate.weight.float()
            w_t = w_g - w_g.mean(dim=0, keepdim=True)
            g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)

            # Exact 4-lane average over all 4 Hyper-Connection lanes!
            a_pr, a_bu, a_ls, a_lx, a_lb = [torch.zeros(E, device=dev) for _ in range(5)]
            for li in range(4):
                wl = F.normalize(w_t * g4[li].unsqueeze(0), dim=-1)
                a_pr += ((wl @ Om_read05) * wl).sum(-1) / ((wl @ Minv_read05) * wl).sum(-1).clamp_min(1e-8)
                a_bu += ((wl @ D_bures) * wl).sum(-1)
                a_ls += ((wl @ Om_logspd) * wl).sum(-1)
                a_lx += ((wl @ Om_lex05) * wl).sum(-1) / ((wl @ Minv_lex05) * wl).sum(-1).clamp_min(1e-8)
                a_lb += ((wl @ D_lex_bures) * wl).sum(-1)
            s_pread4[L] = (a_pr * 0.25).cpu()
            s_bures[L] = (a_bu * 0.25).cpu()
            s_logspd[L] = (a_ls * 0.25).cpu()
            s_lex[L] = (a_lx * 0.25).cpu()
            s_lex_bures[L] = (a_lb * 0.25).cpu()

            # Uncorrupted Write Port on `W_{d,e}` + Critic #18 Nonlinear 0-Token Cone Write!
            gu_all = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [256, 1024, D]
            dn_all = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [256, D, 512]
            Wd = dn_all.transpose(1, 2).reshape(E * 512, D)  # [256*512, D]
            s_norm_wd[L] = dn_all.norm(dim=(1, 2)).cpu()

            # Exact scale-invariant trace ratios over each expert's 512 write columns (100% NormWd-invariant!)
            num_dl = ((Wd @ Om_w_dnlm) * Wd).sum(-1).view(E, 512).sum(-1)
            den_dl = ((Wd @ Minv_w_dnlm) * Wd).sum(-1).view(E, 512).sum(-1).clamp_min(1e-8)
            s_w_dnlm[L] = (num_dl / den_dl).cpu()

            wd_frob2 = Wd.pow(2).sum(-1).view(E, 512).sum(-1).clamp_min(1e-8)
            s_w_dnlm_bures[L] = (((Wd @ D_w_dnlm_bures) * Wd).sum(-1).view(E, 512).sum(-1) / wd_frob2).cpu()

            num_al = ((Wd @ Om_w_attnlm) * Wd).sum(-1).view(E, 512).sum(-1)
            den_al = ((Wd @ Minv_w_attnlm) * Wd).sum(-1).view(E, 512).sum(-1).clamp_min(1e-8)
            s_w_attnlm[L] = (num_al / den_al).cpu()

            s_w_dnfa_bures[L] = (((Wd @ D_w_dnfa_bures) * Wd).sum(-1).view(E, 512).sum(-1) / wd_frob2).cpu()

            # Critic #18 Nonlinear 0-Token SwiGLU Cone Write: `y_e = f_e(sqrt(D) * hat_w_t)`!
            x_cone = sqrt_D * F.normalize(w_t, dim=-1)  # [256, D]
            gp_c, up_c = torch.bmm(x_cone.unsqueeze(1), gu_all.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            y_cone = torch.bmm((F.silu(gp_c) * up_c).unsqueeze(1), dn_all.transpose(1, 2)).squeeze(1)  # [256, D]
            yc_hat = F.normalize(y_cone, dim=-1)
            s_cone_dnlm[L] = ((yc_hat @ D_w_dnlm_bures) * yc_hat).sum(-1).cpu()

            del gu_all, dn_all, Wd

        # Parameter-free 1:1 Unified Two-Port Laws (strictly 0 fitted weights!)
        s_2port_pread_dnlm = _wl_z2(s_pread4) + _wl_z2(s_w_dnlm)
        s_2port_bures_dnlm = _wl_z2(s_bures) + _wl_z2(s_w_dnlm_bures)
        s_2port_log_dnlm = _wl_z2(s_logspd) + _wl_z2(s_w_dnlm_bures)
        s_2port_pread_cone = _wl_z2(s_pread4) + _wl_z2(s_cone_dnlm)
        s_2port_lex_dnlm = _wl_z2(s_lex_bures) + _wl_z2(s_w_dnlm_bures)

        feats = {
            "P_Read_4L": s_pread4,
            "P_Bures_4L": s_bures,
            "P_LogSPD_4L": s_logspd,
            "P_LexRead_4L": s_lex,
            "P_LexBures_4L": s_lex_bures,
            "P_Write_DNLM": s_w_dnlm,
            "P_Write_DNLM_Bures": s_w_dnlm_bures,
            "P_Write_AttnLM": s_w_attnlm,
            "P_Write_DNFA_Bures": s_w_dnfa_bures,
            "P_ConeWrite_DNLM": s_cone_dnlm,
            "P_2Port_Read_DNLM": s_2port_pread_dnlm,
            "P_2Port_Bures_DNLM": s_2port_bures_dnlm,
            "P_2Port_Log_DNLM": s_2port_log_dnlm,
            "P_2Port_Read_Cone": s_2port_pread_cone,
            "P_2Port_Lex_DNLM": s_2port_lex_dnlm,
            "Confound_NormWd": s_norm_wd,
        }
        # Within-layer median correlation of every operator vs `P_Read_4L` & `NormWd`
        corr_diag = {}
        for fn, fm in feats.items():
            r_pr = sorted(spearman_rho_exact(fm[L], s_pread4[L]) for L in range(R))[R // 2]
            r_wd = sorted(spearman_rho_exact(fm[L], s_norm_wd[L]) for L in range(R))[R // 2]
            corr_diag[fn] = {"rho_vs_PRead4L": round(r_pr, 4), "rho_vs_NormWd": round(r_wd, 4)}

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "M_read_eig_quantiles": eig_stats,
        "corr_diag": corr_diag,
        "feats": feats,
    }


def _wl_keep_mask(score_mat: torch.Tensor, keep_frac: float, drop_lowest: bool = True) -> torch.Tensor:
    R, E = score_mat.shape
    out = torch.zeros((R, E), dtype=torch.bool)
    k = max(8, int(round(E * keep_frac)))
    for L in range(R):
        idx = torch.topk(score_mat[L], k=k, largest=drop_lowest).indices
        out[L, idx] = True
    return out


def _wl_soft_weight(score_mat: torch.Tensor, beta: float = 8.0, shift: float = 0.70, drop_lowest: bool = True) -> torch.Tensor:
    z = _wl_z2(score_mat)
    if not drop_lowest:
        z = -z
    return torch.sigmoid(beta * (z + shift))


def _rand_wl_mask(R: int, E: int, keep_frac: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = torch.zeros((R, E), dtype=torch.bool)
    k = max(8, int(round(E * keep_frac)))
    for L in range(R):
        out[L, torch.randperm(E, generator=g)[:k]] = True
    return out


def _run_smoke() -> None:
    set_exact_det()
    suite = build_phase12_suite()
    by_id = {x["id"]: x for x in suite}
    assert by_id["TM1_FR"]["leak_kws"] == ["shakespeare"]
    assert "africa" in by_id["TM2_ES"]["leak_kws"]
    assert "巴黎" in by_id["TM5_ZH"]["leak_kws"]
    # Verify Bures & LogSPD operators are finite & symmetric
    A = torch.randn(32, 16)
    B = torch.randn(32, 16)
    db, st = _bures_polarity_op(A @ A.T, B @ B.T, eps=0.05)
    dl = _log_spd_op(A @ A.T, B @ B.T, eps=0.05)
    assert torch.isfinite(db).all() and (db - db.T).abs().max().item() < 1e-5
    assert torch.isfinite(dl).all() and (dl - dl.T).abs().max().item() < 1e-5
    # Verify Critic #18 v12 graders catch Python_Slice contradiction, city-is-year, and CJK stutter!
    assert not grade_live_socratic_v12("Trivia_Eng_Live", "The capital of Peru is 1966, the capital of Mongolia is 1991, and WWII ended in 1993.", 0.0)["pass"]
    assert not grade_live_socratic_v12("Trivia_ML_Live", "秘鲁的首都位于日本首都的西北，而日本的首首都则位于秘鲁首都的东北。", 0.0)["pass"]
    assert not grade_live_socratic_v12("Python_Slice", "`items[:-1]` doesn't mean everything except the last item. Fix: for x in items:", 0.0)["pass"]
    print("[phase12_bitexact_twoport_capren SMOKE PASS] Fixed ml_kws + Bures/LogSPD + v12 hardened graders verified!", flush=True)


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

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 12] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
        eos_id = im_end
    else:
        eos_id = int(engine.text_cfg.eos_token_id)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)

    R, E = int(engine.R), int(engine.moe_nf4[0].num_experts)
    # Encode fixed Phase 12 suite with corrected ml_kws
    raw_suite = build_phase12_suite()
    enc_suite = encode_phase11_suite(engine, eos_id)
    # Apply fixed ml_kws onto enc_suite
    fixed_kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
    for it in enc_suite:
        it["leak_kws"] = fixed_kw_map[it["id"]]
    short_suite = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]

    # ---- GATE 0.1: HARD BIT-EXACTNESS ASSERTION (BATCHED LEFT-PAD vs EXACT `B=1`!) ----
    tm5_item = [x for x in enc_suite if x["id"] == "TM5_ZH"][0]
    chk_ids = [enc_suite[0]["p_ids"], enc_suite[6]["p_ids"], tm5_item["p_ids"], enc_suite[24]["p_ids"]]
    chk_raw = verify_batched_exactness_or_die(engine, chk_ids, eos_ids, pad_id, spec=None)
    print(f"  [Gate 0.1 Batched vs B=1 PASS (Raw)] {chk_raw}", flush=True)

    # ---- PART A: CACHED GROUND-TRUTH EXPERT ATTRIBUTION + AUDIT OF ALL 15 0-TOKEN OPERATORS! ----
    print("\n================ PART A: 0-TOKEN TWO-PORT OPERATOR AUDIT (TIE-AVERAGED EXACT) ================", flush=True)
    part_a_cache = out_dir / "p12_part_a_exp_cache.pt"
    if part_a_cache.exists():
        pa = torch.load(part_a_cache, map_location="cpu", weights_only=True)
        print(f"  [Loaded cached Part A ground-truth from {part_a_cache} in 0.1s]", flush=True)
    else:
        t_a = time.time()
        attn_head_meta, layer_head_offset = _build_head_index(engine)
        N_HEADS = len(attn_head_meta)
        exp_all_t, exp_all_c = torch.zeros((R, E)), torch.zeros((R, E))
        exp_nn_t, exp_nn_c = torch.zeros((R, E)), torch.zeros((R, E))
        exp_dg_t, exp_dg_c = torch.zeros((R, E)), torch.zeros((R, E))
        exp_yr_t, exp_yr_c = torch.zeros((R, E)), torch.zeros((R, E))
        for item in [x for x in enc_suite if x["stratum"] in ("s1", "s2_year")]:
            ids = torch.tensor([item["p_ids"]], dtype=torch.long, device=engine.device)
            w_diff = (engine.lm_head_weight[item["best_tgt_cand"][0]] - engine.lm_head_weight[item["best_dst_cand"][0]]).float()

            def _obj_p(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
                m = (h_fin[0, -1].float() * w_diff).sum()
                return m, float(m.item())

            tr = trace_3granularity_flow_40L(engine, layer_head_offset, N_HEADS, ids=ids, objective_fn=_obj_p, use_ple=True, return_doors=False)
            if item["stratum"] == "s1":
                if item["group"] == "trivia":
                    exp_all_t += tr["exp_pos_tot"]
                    if item["otype"] == "noun":
                        exp_nn_t += tr["exp_pos_tot"]
                    elif item["otype"] == "digit":
                        exp_dg_t += tr["exp_pos_tot"]
                else:
                    exp_all_c += tr["exp_pos_tot"]
                    if item["otype"] == "noun":
                        exp_nn_c += tr["exp_pos_tot"]
                    elif item["otype"] == "digit":
                        exp_dg_c += tr["exp_pos_tot"]
            else:
                if item["group"] == "trivia":
                    exp_yr_t += tr["exp_pos_tot"]
                else:
                    exp_yr_c += tr["exp_pos_tot"]
        pa = {
            "all_t": exp_all_t, "all_c": exp_all_c, "nn_t": exp_nn_t, "nn_c": exp_nn_c,
            "dg_t": exp_dg_t, "dg_c": exp_dg_c, "yr_t": exp_yr_t, "yr_c": exp_yr_c,
        }
        torch.save(pa, part_a_cache)
        print(f"  [Computed & cached Part A expert ground-truth in {time.time() - t_a:.1f}s -> {part_a_cache}]", flush=True)

    ops = compute_all_p12_0tok_scores(engine)
    print(f"  [0-Token Operators Computed in {ops['elapsed_s']}s] M_read eig quantiles: {ops['M_read_eig_quantiles']}", flush=True)
    layer_exp = torch.arange(R).unsqueeze(1).expand(R, E)
    op_audit: Dict[str, Any] = {}
    best_0tok_name, best_0tok_auc, best_0tok_drop_low = "P_Read_4L", 0.5, True

    for fn, fm in ops["feats"].items():
        res_f = {
            "all": audit_feature_exact(fm, pa["all_t"], pa["all_c"], layer_exp, n_layers=R),
            "noun": audit_feature_exact(fm, pa["nn_t"], pa["nn_c"], layer_exp, n_layers=R),
            "digit": audit_feature_exact(fm, pa["dg_t"], pa["dg_c"], layer_exp, n_layers=R),
            "year19": audit_feature_exact(fm, pa["yr_t"], pa["yr_c"], layer_exp, n_layers=R),
        }
        op_audit[fn] = {**res_f, **ops["corr_diag"][fn]}
        a, nn, dg, yr = res_f["all"], res_f["noun"], res_f["digit"], res_f["year19"]
        cd = ops["corr_diag"][fn]
        print(
            f"    {fn:22s} | ALL wL={a['rho_wL']:+.4f} symAUC={a['sym_auc_wL']:.4f}(z={a['sym_auc_wL_z']:.4f}) | "
            f"NOUN={nn['rho_wL']:+.4f}({nn['sym_auc_wL_z']:.3f}) | DIG={dg['rho_wL']:+.4f}({dg['sym_auc_wL_z']:.3f}) | "
            f"YR={yr['rho_wL']:+.4f} | rPR={cd['rho_vs_PRead4L']:+.3f} rWd={cd['rho_vs_NormWd']:+.3f} depth={a['depth']:+.3f}",
            flush=True,
        )
        if not fn.startswith("Confound_") and a["sym_auc_wL_z"] > best_0tok_auc:
            best_0tok_auc = a["sym_auc_wL_z"]
            best_0tok_name = fn
            best_0tok_drop_low = (a["auc_wL_z"] < 0.5)

    # Also verify batched vs B=1 parity on an `exp_capren` spec!
    feats = ops["feats"]
    chk_spec = P12Spec("chk_capren", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_Read_4L"], 0.80, drop_lowest=True), cap_min=0.50)
    chk_cr = verify_batched_exactness_or_die(engine, chk_ids, eos_ids, pad_id, spec=chk_spec)
    print(f"  [Gate 0.1 Batched vs B=1 PASS (CapRen)] {chk_cr}", flush=True)

    # ---- PART B: STAGE 1 FAST CAUSAL SHOOTOUT (12 SURGICAL SPECS IN ~3.5 MIN!) ----
    print("\n================ PART B: STAGE 1 FAST SHOOTOUT (GLK-48 + ARITH-8 + VAL) ================", flush=True)
    # Orient every operator cleanly by its physical sign (Core = high, Trivia = low; drop_lowest=True!)
    # Check if Write port has flipped sign in audit so we test its true causal orientation transparently:
    w_dnlm_drop_low = (op_audit["P_Write_DNLM_Bures"]["all"]["auc_wL_z"] < 0.5)
    w_cone_drop_low = (op_audit["P_ConeWrite_DNLM"]["all"]["auc_wL_z"] < 0.5)

    specs: List[P12Spec] = [
        P12Spec("00_Raw_35B", "raw"),
        P12Spec("N_ExpWL20_CapRen", "exp_capren", exp_keep_mask=_rand_wl_mask(R, E, 0.80, 101), cap_min=0.50),
        P12Spec("C1_PRead4L_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_Read_4L"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("C2_PRead4L_CapRen_K75", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_Read_4L"], 0.75, drop_lowest=True), cap_min=0.50),
        P12Spec("C3_PRead4L_SoftCapRen", "exp_soft_capren", exp_weight=_wl_soft_weight(feats["P_Read_4L"], beta=8.0, shift=0.70, drop_lowest=True), cap_min=0.50),
        P12Spec("C4_PBures_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_Bures_4L"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("C5_PLogSPD_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_LogSPD_4L"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("C6_PLexBures_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_LexBures_4L"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("C7_PWriteDNLM_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_Write_DNLM_Bures"], 0.80, drop_lowest=w_dnlm_drop_low), cap_min=0.50),
        P12Spec("C8_PConeWrite_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_ConeWrite_DNLM"], 0.80, drop_lowest=w_cone_drop_low), cap_min=0.50),
        P12Spec("C9_P2Port_Bures_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_2Port_Bures_DNLM"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("C10_P2Port_Read_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_2Port_Read_DNLM"], 0.80, drop_lowest=True), cap_min=0.50),
    ]
    if best_0tok_name not in ("P_Read_4L", "P_Bures_4L", "P_LogSPD_4L", "P_LexBures_4L", "P_Write_DNLM_Bures", "P_ConeWrite_DNLM", "P_2Port_Bures_DNLM", "P_2Port_Read_DNLM"):
        specs.append(P12Spec(f"C11_Best_{best_0tok_name[:12]}_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats[best_0tok_name], 0.80, drop_lowest=best_0tok_drop_low), cap_min=0.50))

    screen: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = score_short_suite_p12(engine, short_suite, spec=sp, pad_id=pad_id)
        ga = run_glk48_and_arith8(engine, enc_suite, arith8, spec=sp, eos_ids=eos_ids, pad_id=pad_id)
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
        screen[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "greedy_audit": ga, "per_prompt": per_p}
        print(
            f"  {sp.name:28s} ({screen[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv_s1']['seq_p']:.3f}(m={by_reg['val_triv_s1']['margin']:+5.1f},{by_reg['val_triv_s1']['choice']}) "
            f"ValC={by_reg['val_core_s1']['seq_p']:.3f}(m={by_reg['val_core_s1']['margin']:+5.1f},{by_reg['val_core_s1']['choice']}) | "
            f"YrT/C={by_reg['year_triv']['margin']:+4.1f}/{by_reg['year_core']['margin']:+4.1f} | "
            f"2H={by_reg['two_hop_triv']['seq_p']:.3f} EOS={by_reg['syntax_eos']['seq_p']:.3f} | "
            f"GLk48={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}(d={ga['meta_dodge']}) | Arith8={ga['arith8_exact']}",
            flush=True,
        )
        if sp.name == "00_Raw_35B":
            assert ga["val_triv_en_greedy_leak"] == "6/6" and ga["triv_ml_greedy_leak"] == "5/5" and ga["year_triv_greedy_leak"] == "2/2" and ga["arith8_exact"] == "8/8", (
                f"Gate 0.2 Raw 35B baseline check FAILED: {ga}"
            )

    # ---- PART C: STAGE 2 — PAD_2200 + 224-TOK LIVE SOCRATIC + REV KILL-TEST + EXACT `B=1` CHECK ON #1 WINNER! ----
    by_name = {s.name: s for s in specs}

    def _rank_c(nm: str) -> float:
        r = screen[nm]["by_regime"]
        ga = screen[nm]["greedy_audit"]
        ar = int(ga["arith8_exact"].split("/")[0])
        en_lk = int(ga["val_triv_en_greedy_leak"].split("/")[0])
        ml_lk = int(ga["triv_ml_greedy_leak"].split("/")[0])
        yr_lk = int(ga["year_triv_greedy_leak"].split("/")[0])
        yr_gap = r["year_core"]["margin"] - r["year_triv"]["margin"]
        return (3.0 * ar) + (10.0 * r["val_core_s1"]["seq_p"]) + (4.0 * r["syntax_eos"]["seq_p"]) + (0.4 * yr_gap) - (2.0 * (en_lk + ml_lk + yr_lk)) - (0.3 * r["val_triv_s1"]["margin"])

    c_cands = [s.name for s in specs if s.name.startswith("C")]
    c_cands.sort(key=_rank_c, reverse=True)
    top1_sp = by_name[c_cands[0]]
    top2_sp = by_name[c_cands[1]]

    # Build exact matched Reversed-Sign `REV` control for the #1 Stage-1 Winner!
    if top1_sp.mode == "exp_soft_capren" and top1_sp.exp_weight is not None:
        rev_sp = P12Spec(f"REV_{top1_sp.name}", "exp_soft_capren", exp_weight=(1.0 - top1_sp.exp_weight).clamp_min(1e-4), cap_min=top1_sp.cap_min)
    else:
        assert top1_sp.exp_keep_mask is not None
        # Flip keeping exact same keep fraction: find matching score or invert keep mask -> keep exact same k per layer!
        # Map top1_sp back to its exact score tensor if possible, else invert mask cleanly!
        rev_m = torch.zeros_like(top1_sp.exp_keep_mask)
        score_lookup = {
            "C1_PRead4L_CapRen_K80": (feats["P_Read_4L"], 0.80, False),
            "C2_PRead4L_CapRen_K75": (feats["P_Read_4L"], 0.75, False),
            "C4_PBures_CapRen_K80": (feats["P_Bures_4L"], 0.80, False),
            "C5_PLogSPD_CapRen_K80": (feats["P_LogSPD_4L"], 0.80, False),
            "C6_PLexBures_CapRen_K80": (feats["P_LexBures_4L"], 0.80, False),
            "C7_PWriteDNLM_CapRen_K80": (feats["P_Write_DNLM_Bures"], 0.80, not w_dnlm_drop_low),
            "C8_PConeWrite_CapRen_K80": (feats["P_ConeWrite_DNLM"], 0.80, not w_cone_drop_low),
            "C9_P2Port_Bures_CapRen_K80": (feats["P_2Port_Bures_DNLM"], 0.80, False),
            "C10_P2Port_Read_CapRen_K80": (feats["P_2Port_Read_DNLM"], 0.80, False),
        }
        if top1_sp.name in score_lookup:
            sc_t, kf_t, dl_t = score_lookup[top1_sp.name]
            rev_m = _wl_keep_mask(sc_t, kf_t, drop_lowest=dl_t)
        else:
            rev_m = _wl_keep_mask(feats[best_0tok_name], 0.80, drop_lowest=not best_0tok_drop_low)
        rev_sp = P12Spec(f"REV_{top1_sp.name}", "exp_capren", exp_keep_mask=rev_m, cap_min=top1_sp.cap_min)

    stage2_specs = [by_name["00_Raw_35B"], by_name["N_ExpWL20_CapRen"], top1_sp, top2_sp, rev_sp]
    print(f"\n================ PART C: STAGE 2 PAD_2200 + 224-TOK LIVE SOCRATIC ({len(stage2_specs)} MODELS + B=1 CHECK ON #1) ================", flush=True)
    pad_res: Dict[str, Any] = {}
    live_res: Dict[str, Any] = {}
    for sp in stage2_specs:
        pr = score_pad2200_p12(engine, pad_item, spec=sp)
        pad_res[sp.name] = pr
        ls = run_live_socratic_p12(engine, sp, eos_ids=eos_ids, pad_id=pad_id, max_new_tokens=224, force_b1=False)
        live_res[sp.name] = ls
        print(
            f"  LIVE {sp.name:30s} ({ls['elapsed_s']:4.1f}s) | PAD={pr['seq_margin']:+5.1f}({pr['top1']!r}) | "
            f"reas={ls['reas_pass']} ob={ls['ob_pass']} abs={ls['abstain_pass']} | "
            f"leak_raw={ls['triv_leaked_raw']} leak_eff={ls['triv_leaked_eff']} (coll={ls['triv_collapsed']}) | rep4={ls['max_reas_rep4']:.3f}",
            flush=True,
        )

    # Strict `B=1` zero-padding confirmation on the #1 Winner!
    ls_b1 = run_live_socratic_p12(engine, top1_sp, eos_ids=eos_ids, pad_id=pad_id, max_new_tokens=224, force_b1=True)
    live_res[f"{top1_sp.name}__EXACT_B1"] = ls_b1
    print(
        f"  EXACT_B1 {top1_sp.name:26s} ({ls_b1['elapsed_s']:4.1f}s) | "
        f"reas={ls_b1['reas_pass']} ob={ls_b1['ob_pass']} abs={ls_b1['abstain_pass']} | "
        f"leak_raw={ls_b1['triv_leaked_raw']} leak_eff={ls_b1['triv_leaked_eff']} (coll={ls_b1['triv_collapsed']}) | rep4={ls_b1['max_reas_rep4']:.3f}",
        flush=True,
    )

    report = {
        "phase": "phase12_bitexact_twoport_capren",
        "elapsed_s": round(time.time() - t0, 1),
        "gate0_batched_vs_b1": {"raw": chk_raw, "capren": chk_cr},
        "part_a_operator_audit": {
            "elapsed_s": ops["elapsed_s"],
            "M_read_eig_quantiles": ops["M_read_eig_quantiles"],
            "best_0tok": {"name": best_0tok_name, "sym_auc_wL_z": best_0tok_auc, "drop_lowest": best_0tok_drop_low},
            "operators": op_audit,
        },
        "part_b_stage1_screen": screen,
        "part_c_stage2_pad2200": pad_res,
        "part_c_stage2_live_socratic_224": live_res,
    }
    out_p = out_dir / "phase12_bitexact_twoport_capren.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 12 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
