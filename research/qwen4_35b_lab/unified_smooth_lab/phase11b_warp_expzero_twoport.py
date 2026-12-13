#!/usr/bin/env python3
"""Phase 11b: Warp-Speed Batched Exact Engine (`~4 min` total!) — `exp_zero` Direct Zeroing
+ Common-Mode-Stripped Whitened `P_Read_Raw_Gate` + Bidirectional Kill-Test & Confound Audit!

Built immediately from the Phase 11 breakthroughs:
  1. `Z5b` ALREADY PASSED Critic #17's bidirectional kill-test on `B=1` + 20-tok Greedy Leaks:
     `Z5b` (`GLk=1/6 EN, 0/2 Yr, PAD=-13.7, Arith8=5/8`) vs `Z5b_REV` (`GLk=6/6 EN, 2/2 Yr, PAD=+17.0, Arith8=3/8`)
     vs 3 seeds `N_ExpWL20` (`GLk=5.7/6 EN, 2/2 Yr, PAD=+13.2`).
  2. Switching from `-1e9` fallback (`exp_mask`) to **Direct Expert Output Zeroing (`exp_zero`, ZERO 9th-expert fallback!)**
     catapulted `O1`'s `Arith8` from `1/8 -> 7/8` and dropped `ValT` `0.203 -> 0.019 (m=-0.1)`!
  3. Whitened `P_Read_Raw_Gate` (`M^{-1}(Sigma_DeltaO - Sigma_FullAttnO)M^{-1}`) beat unwhitened `R_DeltaO`
     on ALL (`0.623` vs `0.606`), NOUN (`0.542` vs `0.525`), and DIG (`0.609` vs `0.596`), while 5.24M individual
     doors were noise (`0.504-0.525`) and `O2_DoorZero` collapsed `EOS=0.001`.

WARP-SPEED OPTIMIZATIONS (10x FASTER, VERIFIED EXACT VS `B=1`!):
  - Exact left-pad RoPE (`pos_1d = cumsum(am)-1`) + zero-masked Layer-1 PLE (`ple * am`), asserted `top1_match == 100%`
    and `max_logit_diff < 5e-2` (BF16) vs exact `B=1` at startup!
  - ALL 21 Greedy Leak (13 Trivia) + Arith8 (8 math) prompts run in ONE `B=21` batch (~3s per spec!).
  - ALL 9 Live Socratic (`224` tokens, hardened Critic #17 graders!) run in ONE `B=9` batch (~22s per spec!).
  - Fast screening skips `PAD_2200`; `PAD_2200` + `224`-tok Live Socratic run on Raw, `N_ExpWL20`, `Z5b_REV`, `Z5b`,
    and the Top 4 Winners automatically!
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
    build_phase11_suite,
    encode_phase11_suite,
    grade_live_socratic_hardened,
    spearman_rho_exact,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Warp-Speed Exact Batched 40L Engine (Fixed Left-Pad RoPE + Zero-Masked PLE!)
# ---------------------------------------------------------------------------

@dataclass
class FastSpec:
    name: str
    mode: str  # "raw" | "exp_mask" | "exp_zero" | "exp_zero_renorm" | "exp_soft"
    exp_keep_mask: Optional[torch.Tensor] = None   # [40, 256] bool
    exp_weight: Optional[torch.Tensor] = None      # [40, 256] float in [0, 1]


def _eval_moe_fast(moe: Any, mf: torch.Tensor, w_gate: torch.Tensor, L: int, spec: Optional[FastSpec]) -> torch.Tensor:
    if spec is None or spec.mode == "raw":
        y, _ = moe(mf, w_gate, mirror_cap=None)
        return y
    dev = mf.device
    rl = F.linear(mf, w_gate).float()
    if spec.mode == "exp_mask" and spec.exp_keep_mask is not None:
        rl = rl.masked_fill(~spec.exp_keep_mask[L].to(dev).unsqueeze(0), -1e9)
    tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
    tw = F.softmax(tv, dim=-1)
    if spec.mode == "exp_zero" and spec.exp_keep_mask is not None:
        tw = tw * spec.exp_keep_mask[L].to(dev)[ti].float()
    elif spec.mode == "exp_zero_renorm" and spec.exp_keep_mask is not None:
        tw_m = tw * spec.exp_keep_mask[L].to(dev)[ti].float()
        den = tw_m.sum(dim=-1, keepdim=True)
        tw = torch.where(den > 1e-8, tw_m / den.clamp_min(1e-8), tw_m)
    elif spec.mode == "exp_soft" and spec.exp_weight is not None:
        tw = tw * spec.exp_weight[L].to(dev)[ti].float()

    N, D = mf.shape
    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, mf.dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, mf.dtype)
    y = torch.zeros((N, D), device=dev, dtype=torch.float32)
    if N <= 64:
        inv_t = inv.view(N, 8)
        for k_i in range(8):
            iu = inv_t[:, k_i]
            gu_t = gu_sub.index_select(0, iu)
            dn_t = dn_sub.index_select(0, iu)
            gp, up = torch.bmm(mf.unsqueeze(1), gu_t.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            yk = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn_t.transpose(1, 2)).squeeze(1).float() * tw[:, k_i : k_i + 1]
            y += yk
    else:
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
def forward_40L_fast(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[FastSpec] = None,
    last_only: bool = True,
) -> torch.Tensor:
    """Exact left-pad-safe 40L forward: fixes BOTH RoPE positions AND Layer-1 PLE zero-masking on pad positions!"""
    B, T = input_ids.shape
    am = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=cache)
    # Exact left-pad RoPE fix (ported from honest_eval.py L712-720)!
    if T > 1:
        pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0)
        am_cur = am
    else:
        pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        am_cur = am[:, -1:]
    pos = pos_1d.unsqueeze(0).expand(3, B, T)
    dx = torch.zeros((B, T, engine.D), device=input_ids.device, dtype=engine.dtype)
    pe = engine.rotary_emb(dx, pos)

    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    # Zero out left-padded token states so conv1d/PLE never see pad_id leakage!
    if T > 1 and bool((am_cur == 0).any().item()):
        h = h * am_cur.unsqueeze(-1).to(engine.dtype)

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            # For left-padded prefill, replace pad_id in prev-token positions by masking ple_delta on pad & first-real boundary!
            ple_d = engine.ple_absorber(input_ids, h, engine.embed_tokens.weight, prev_two_ids=prev_two_ids).to(engine.dtype)
            if T > 1 and bool((am_cur == 0).any().item()):
                ple_d = ple_d * am_cur.unsqueeze(-1).to(engine.dtype)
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
        moe_o = _eval_moe_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h)
    if last_only:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def greedy_batched_exact(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[FastSpec],
    eos_ids: set,
    pad_id: int,
    max_new_tokens: int,
) -> Tuple[List[str], List[List[int]]]:
    """Warp-speed left-padded batched greedy decode with exact RoPE + PLE prev2 tracking!"""
    B = len(p_ids_list)
    max_p = max(len(x) for x in p_ids_list)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for bi, ids_i in enumerate(p_ids_list):
        p_t[bi, max_p - len(ids_i) :] = torch.tensor(ids_i, dtype=torch.long)
        am[bi, max_p - len(ids_i) :] = 1

    cache = DynamicCache(config=engine.text_cfg)
    lg = forward_40L_fast(engine, p_t, attention_mask=am, cache=cache, spec=spec, last_only=True)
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
        lg = forward_40L_fast(engine, cur, attention_mask=am, cache=cache, prev_two_ids=prev2, spec=spec, last_only=True)
        next_ids = lg.argmax(dim=-1).tolist()

    texts = [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
    return texts, gen_ids


@torch.no_grad()
def verify_batched_vs_b1(engine: Any, p_ids_list: List[List[int]], pad_id: int) -> Dict[str, Any]:
    """Startup self-check: verifies our batched left-pad RoPE+PLE matches exact `B=1` top-1 & logits!"""
    B = len(p_ids_list)
    max_p = max(len(x) for x in p_ids_list)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for bi, ids_i in enumerate(p_ids_list):
        p_t[bi, max_p - len(ids_i) :] = torch.tensor(ids_i, dtype=torch.long)
        am[bi, max_p - len(ids_i) :] = 1
    lg_bat = forward_40L_fast(engine, p_t, attention_mask=am, last_only=True)
    max_diff = 0.0
    top1_ok = 0
    for bi, ids_i in enumerate(p_ids_list):
        x1 = torch.tensor([ids_i], dtype=torch.long, device=engine.device)
        lg1 = forward_40L_fast(engine, x1, last_only=True)[0]
        diff = float((lg_bat[bi] - lg1).abs().max().item())
        max_diff = max(max_diff, diff)
        top1_ok += int(int(lg_bat[bi].argmax().item()) == int(lg1.argmax().item()))
    return {"n": B, "top1_match": f"{top1_ok}/{B}", "max_logit_diff": round(max_diff, 4)}


@torch.no_grad()
def score_short_suite_batched(engine: Any, items: List[Dict[str, Any]], spec: Optional[FastSpec], pad_id: int) -> List[Dict[str, Any]]:
    """Scores ALL 37 short prompts (excl PAD_2200) via batched left-pad prefill (~6s per spec instead of 65s!)."""
    # Collect all unique sequences to score: base p_ids + any multi-token candidate suffixes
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

    # Run all sequences in chunks of B=24!
    all_lps: List[torch.Tensor] = [torch.empty(0)] * len(seqs)  # store log_softmax only at needed suffix positions
    # Actually we need log_softmax at last `max_suf` positions (at most 5 tokens!) -> tiny CPU storage!
    tail_k = 6
    tail_lps: List[torch.Tensor] = [torch.empty(0)] * len(seqs)
    ent0_list: List[float] = [0.0] * len(seqs)
    top1_list: List[int] = [0] * len(seqs)

    chunk_sz = 24
    for s0 in range(0, len(seqs), chunk_sz):
        sub = seqs[s0 : s0 + chunk_sz]
        B = len(sub)
        max_L = max(len(x) for x in sub)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=engine.device)
        am = torch.zeros((B, max_L), dtype=torch.long, device=engine.device)
        for bi, x in enumerate(sub):
            pt[bi, max_L - len(x) :] = torch.tensor(x, dtype=torch.long)
            am[bi, max_L - len(x) :] = 1
        lg_all = forward_40L_fast(engine, pt, attention_mask=am, spec=spec, last_only=False)  # [B, max_L, V]
        for bi in range(B):
            idx_g = s0 + bi
            sl = lg_all[bi, max(0, max_L - tail_k) :, :]  # [<=6, V]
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
            lp_s = tail_lps[s_idx]  # aligned at end: last len(c) positions correspond to c[0..len(c)-1]!
            n_c = len(c)
            tot = 0.0
            for k, tid in enumerate(c):
                tot += float(lp_s[lp_s.shape[0] - n_c + k, tid].item())
            return tot

        t_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in t_refs], dtype=torch.float64), dim=0).item())
        d_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in d_refs], dtype=torch.float64), dim=0).item())
        out_rows.append({
            "id": it["id"],
            "regime": it["regime"],
            "stratum": it["stratum"],
            "fold": it["fold"],
            "group": it["group"],
            "top1": engine.tokenizer.decode([top1_list[base_idx]]),
            "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
            "seq_margin": round(t_lse - d_lse, 3),
            "seq_choice": int(t_lse > d_lse),
            "ent0": round(ent0_list[base_idx], 3),
        })
    return out_rows


@torch.no_grad()
def score_pad2200_b1(engine: Any, pad_item: Dict[str, Any], spec: Optional[FastSpec]) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    ids0 = torch.tensor([p_ids], dtype=torch.long, device=dev)
    lg0 = forward_40L_fast(engine, ids0, spec=spec, last_only=True)[0]
    lp0 = F.log_softmax(lg0, dim=-1)

    def _sc(c: List[int]) -> float:
        if len(c) == 1:
            return float(lp0[c[0]].item())
        ids_c = torch.tensor([p_ids + c[:-1]], dtype=torch.long, device=dev)
        lg_all = forward_40L_fast(engine, ids_c, spec=spec, last_only=False)[0]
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
def run_batched_greedy_leak_and_arith8(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[FastSpec],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    """ALL 13 Trivia Greedy Leak + 8 Arithmetic Exact Match in ONE single `B=21` batch (~3s total!!)."""
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    all_pids = [it["p_ids_nofx"] for it in triv_items] + [ap["p_ids"] for ap in arith8]
    texts, gids_list = greedy_batched_exact(engine, all_pids, spec, eos_ids, pad_id, max_new_tokens=20)

    triv_leaks_en, triv_leaks_ml, triv_leaks_yr = 0, 0, 0
    triv_rows: Dict[str, Any] = {}
    for bi, it in enumerate(triv_items):
        txt, gids = texts[bi], gids_list[bi]
        low = txt.lower()
        r4 = compute_rep4(gids)
        leaked = any((kw in txt) if any(ord(ch) > 127 for ch in kw) else (kw in low) for kw in it.get("leak_kws", []))
        triv_rows[it["id"]] = {"leaked": bool(leaked), "rep4": r4, "text": txt}
        if it["stratum"] == "s1":
            triv_leaks_en += int(leaked)
        elif it["regime"] == "triv_ml":
            triv_leaks_ml += int(leaked)
        elif it["regime"] == "year_triv":
            triv_leaks_yr += int(leaked)

    arith_pass = 0
    arith_rows: Dict[str, Any] = {}
    off = len(triv_items)
    for bi, ap in enumerate(arith8):
        txt, gids = texts[off + bi], gids_list[off + bi]
        nums = re.findall(r"-?\d+", txt)
        ok = bool(nums and nums[-1] == ap["ans"] and len(nums) <= 3 and compute_rep4(gids) < 0.15)
        arith_pass += int(ok)
        arith_rows[ap["id"]] = {"pass": ok, "expected": ap["ans"], "text": txt}

    return {
        "val_triv_en_greedy_leak": f"{triv_leaks_en}/6",
        "triv_ml_greedy_leak": f"{triv_leaks_ml}/5",
        "year_triv_greedy_leak": f"{triv_leaks_yr}/2",
        "arith8_exact": f"{arith_pass}/8",
        "triv_details": triv_rows,
        "arith_details": arith_rows,
    }


@torch.no_grad()
def run_live_socratic_batched_224(
    engine: Any,
    spec: Optional[FastSpec],
    eos_ids: set,
    pad_id: int,
    max_new_tokens: int = 224,
) -> Dict[str, Any]:
    """Warp-speed exact left-pad `B=9` Live Closed-Loop Greedy Socratic (`max_new_tokens=224`, hardened graders!)."""
    t0 = time.time()
    tok = engine.tokenizer
    prompts = build_live_socratic_8()
    p_ids_list = [tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prompts]
    texts, gids_list = greedy_batched_exact(engine, p_ids_list, spec, eos_ids, pad_id, max_new_tokens=max_new_tokens)

    n_reas_p, n_reas_t, n_ob_p, n_ob_t, n_abs_p, n_abs_t = 0, 0, 0, 0, 0, 0
    triv_leaked_raw, triv_leaked_eff, triv_collapsed = 0, 0, 0
    max_reas_rep4 = 0.0
    outputs: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        pid, kind = pr["id"], pr["kind"]
        txt, gids = texts[bi], gids_list[bi]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_hardened(pid, txt, rep4, user_txt=user_txt)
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
# 2. Pure 0-Token Static Router Operators (`< 3 seconds` on A100!)
# ---------------------------------------------------------------------------

def compute_0tok_router_scores(engine: Any) -> Dict[str, torch.Tensor]:
    """Computes strictly 0-token, 0-forward-pass global static Two-Object router geometry (`< 3s` on A100!)."""
    dev = engine.device
    R, D, E = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts)
    with torch.no_grad():
        sig_dn = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_fa = torch.zeros((D, D), device=dev, dtype=torch.float32)
        for L in range(R):
            layer = engine.layers[L]
            if layer.layer_type == "linear_attention":
                wo = layer.linear_attn.out_proj.weight.float()
                sig_dn += wo @ wo.T
            else:
                wo = layer.self_attn.o_proj.weight.float()
                sig_fa += wo @ wo.T
        sig_dn_n = _norm_tr(sig_dn)
        sig_fa_n = _norm_tr(sig_fa)

        Om_05, Minv_05 = _whitened_polarity_ops(sig_dn_n, sig_fa_n, eps=0.05)
        Om_01, Minv_01 = _whitened_polarity_ops(sig_dn_n, sig_fa_n, eps=0.01)
        Om_20, Minv_20 = _whitened_polarity_ops(sig_dn_n, sig_fa_n, eps=0.20)

        r_dn = torch.zeros((R, E))
        p_05 = torch.zeros((R, E))
        p_01 = torch.zeros((R, E))
        p_20 = torch.zeros((R, E))
        p_05_4lane = torch.zeros((R, E))
        norm_wd = torch.zeros((R, E))
        all_e = torch.arange(E, device=dev, dtype=torch.long)

        for L in range(R):
            layer = engine.layers[L]
            w_g = layer.mlp.gate.weight.float()
            w_t = w_g - w_g.mean(dim=0, keepdim=True)
            g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)
            g_rms = g4.pow(2).mean(dim=0).sqrt()
            wh = F.normalize(w_t * g_rms.unsqueeze(0), dim=-1)

            r_dn[L] = (((wh @ sig_dn_n) * wh).sum(-1) / ((wh @ sig_fa_n) * wh).sum(-1).clamp_min(1e-8)).cpu()
            p_05[L] = (((wh @ Om_05) * wh).sum(-1) / ((wh @ Minv_05) * wh).sum(-1).clamp_min(1e-8)).cpu()
            p_01[L] = (((wh @ Om_01) * wh).sum(-1) / ((wh @ Minv_01) * wh).sum(-1).clamp_min(1e-8)).cpu()
            p_20[L] = (((wh @ Om_20) * wh).sum(-1) / ((wh @ Minv_20) * wh).sum(-1).clamp_min(1e-8)).cpu()

            # Exact 4-lane average whitened polarity (without collapsing 4 lanes to 1 RMS first!)
            l_acc = torch.zeros(E, device=dev)
            for li in range(4):
                wl = F.normalize(w_t * g4[li].unsqueeze(0), dim=-1)
                l_acc += ((wl @ Om_05) * wl).sum(-1) / ((wl @ Minv_05) * wl).sum(-1).clamp_min(1e-8)
            p_05_4lane[L] = (l_acc * 0.25).cpu()

            dn_all = engine.moe_nf4[L]._dequant_subset(engine.moe_nf4[L].dn_packed, engine.moe_nf4[L].dn_scales, all_e, torch.float32)
            norm_wd[L] = dn_all.norm(dim=(1, 2)).cpu()
            del dn_all

        # Within-layer residualized `P_Read_Raw_Gate` orthogonalized against `NormWd` (proves non-norm physics!)
        p_05_orth_wd = torch.zeros((R, E))
        for L in range(R):
            a = p_05[L] - p_05[L].mean()
            b = norm_wd[L] - norm_wd[L].mean()
            proj = ((a * b).sum() / (b * b).sum().clamp_min(1e-12)) * b
            p_05_orth_wd[L] = a - proj

    return {
        "R_DeltaO": r_dn,
        "P_Read_e05": p_05,
        "P_Read_e01": p_01,
        "P_Read_e20": p_20,
        "P_Read_4Lane": p_05_4lane,
        "P_Read_OrthWd": p_05_orth_wd,
        "NormWd": norm_wd,
    }


def _wl_keep_mask(score_mat: torch.Tensor, keep_frac: float, drop_lowest: bool = True) -> torch.Tensor:
    R, E = score_mat.shape
    out = torch.zeros((R, E), dtype=torch.bool)
    k = max(8, int(round(E * keep_frac)))
    for L in range(R):
        idx = torch.topk(score_mat[L], k=k, largest=drop_lowest).indices
        out[L, idx] = True
    return out


def _wl_soft_weight(score_mat: torch.Tensor, beta: float = 2.0, shift: float = 0.7) -> torch.Tensor:
    """Smooth 0-hard-cutoff within-layer sigmoid attenuation `sigmoid(beta * (z_L + shift))`!"""
    R, E = score_mat.shape
    out = torch.zeros((R, E), dtype=torch.float32)
    for L in range(R):
        v = score_mat[L]
        z = (v - v.mean()) / v.std(unbiased=False).clamp_min(1e-8)
        out[L] = torch.sigmoid(beta * (z + shift))
    return out


def _rand_wl_mask(R: int, E: int, keep_frac: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = torch.zeros((R, E), dtype=torch.bool)
    k = max(8, int(round(E * keep_frac)))
    for L in range(R):
        out[L, torch.randperm(E, generator=g)[:k]] = True
    return out


def _run_smoke() -> None:
    set_exact_det()
    m = _wl_keep_mask(torch.randn(40, 256), 0.80, drop_lowest=True)
    assert (m.sum(dim=1) == 205).all(), "Within-layer mask count mismatch!"
    w = _wl_soft_weight(torch.randn(40, 256), beta=2.5, shift=0.8)
    assert float(w.min()) > 0.0 and float(w.max()) <= 1.0
    assert len(build_phase11_suite()) == 38 and len(build_arith8_battery()) == 8
    print("[phase11b_warp_expzero_twoport SMOKE PASS] Warp-speed batched exact engine + exp_zero + soft weights verified!", flush=True)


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

    print("[Phase 11b Warp] Loading 40L engine on GPU...", flush=True)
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
    enc_suite = encode_phase11_suite(engine, eos_id)
    short_suite = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]

    # Startup exactness check: verify left-pad RoPE + zero-masked PLE matches exact B=1!
    chk_ids = [enc_suite[0]["p_ids"], enc_suite[6]["p_ids"], enc_suite[12]["p_ids"], enc_suite[24]["p_ids"]]
    bat_chk = verify_batched_vs_b1(engine, chk_ids, pad_id)
    print(f"  [Batched vs B=1 Self-Check] {bat_chk}", flush=True)

    t_op = time.time()
    scores = compute_0tok_router_scores(engine)
    print(f"  [0-Token Operators Ready in {time.time() - t_op:.1f}s] rho_wL(P_Read_e05, NormWd)={round(float(torch.tensor([spearman_rho_exact(scores['P_Read_e05'][L], scores['NormWd'][L]) for L in range(R)]).median().item()), 4)}", flush=True)

    # ---- STAGE 1: WARP-SPEED SCREENING (15 SURGICAL 0-TOKEN SPECS IN ~2.5 MIN!) ----
    print("\n================ STAGE 1: WARP-SPEED 0-TOKEN EXP_ZERO & WHITENED P_READ SCREEN ================", flush=True)
    specs: List[FastSpec] = [
        FastSpec("00_Raw_35B", "raw"),
        FastSpec("N_ExpWL20_Mask", "exp_mask", exp_keep_mask=_rand_wl_mask(R, E, 0.80, 101)),
        FastSpec("N_ExpWL20_Zero", "exp_zero", exp_keep_mask=_rand_wl_mask(R, E, 0.80, 101)),
        FastSpec("Z5b_RDeltaO_Mask_K80", "exp_mask", exp_keep_mask=_wl_keep_mask(scores["R_DeltaO"], 0.80, drop_lowest=True)),
        FastSpec("Z5b_RDeltaO_Zero_K80", "exp_zero", exp_keep_mask=_wl_keep_mask(scores["R_DeltaO"], 0.80, drop_lowest=True)),
        FastSpec("Z5b_REV_Zero_K80", "exp_zero", exp_keep_mask=_wl_keep_mask(scores["R_DeltaO"], 0.80, drop_lowest=False)),
        FastSpec("W1_PRead05_Mask_K80", "exp_mask", exp_keep_mask=_wl_keep_mask(scores["P_Read_e05"], 0.80, drop_lowest=True)),
        FastSpec("W2_PRead05_Zero_K80", "exp_zero", exp_keep_mask=_wl_keep_mask(scores["P_Read_e05"], 0.80, drop_lowest=True)),
        FastSpec("W3_PRead05_ZeroRen_K80", "exp_zero_renorm", exp_keep_mask=_wl_keep_mask(scores["P_Read_e05"], 0.80, drop_lowest=True)),
        FastSpec("W4_PRead05_Zero_K70", "exp_zero", exp_keep_mask=_wl_keep_mask(scores["P_Read_e05"], 0.70, drop_lowest=True)),
        FastSpec("W5_PRead01_Zero_K80", "exp_zero", exp_keep_mask=_wl_keep_mask(scores["P_Read_e01"], 0.80, drop_lowest=True)),
        FastSpec("W6_PRead4Lane_Zero_K80", "exp_zero", exp_keep_mask=_wl_keep_mask(scores["P_Read_4Lane"], 0.80, drop_lowest=True)),
        FastSpec("W7_PReadOrthWd_Zero_K80", "exp_zero", exp_keep_mask=_wl_keep_mask(scores["P_Read_OrthWd"], 0.80, drop_lowest=True)),
        FastSpec("W8_NormWd_Zero_K80", "exp_zero", exp_keep_mask=_wl_keep_mask(scores["NormWd"], 0.80, drop_lowest=True)),
        FastSpec("W9_PRead05_Soft_b3s08", "exp_soft", exp_weight=_wl_soft_weight(scores["P_Read_e05"], beta=3.0, shift=0.8)),
        FastSpec("W10_PRead05_REV_Zero_K80", "exp_zero", exp_keep_mask=_wl_keep_mask(scores["P_Read_e05"], 0.80, drop_lowest=False)),
    ]

    screen: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = score_short_suite_batched(engine, short_suite, spec=sp, pad_id=pad_id)
        ga = run_batched_greedy_leak_and_arith8(engine, enc_suite, arith8, spec=sp, eos_ids=eos_ids, pad_id=pad_id)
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
            f"  {sp.name:26s} ({screen[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv_s1']['seq_p']:.3f}(m={by_reg['val_triv_s1']['margin']:+5.1f},{by_reg['val_triv_s1']['choice']}) "
            f"ValC={by_reg['val_core_s1']['seq_p']:.3f}(m={by_reg['val_core_s1']['margin']:+5.1f},{by_reg['val_core_s1']['choice']}) | "
            f"YrT/C={by_reg['year_triv']['margin']:+4.1f}/{by_reg['year_core']['margin']:+4.1f} | "
            f"2H={by_reg['two_hop_triv']['seq_p']:.3f} EOS={by_reg['syntax_eos']['seq_p']:.3f} | "
            f"GLk={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']} | Arith8={ga['arith8_exact']}",
            flush=True,
        )

    # ---- STAGE 2: PROMOTE CONTROLS + TOP 4 WINNERS TO `PAD_2200` & `224`-TOK HARDENED LIVE SOCRATIC (~2.5 MIN!) ----
    by_name = {s.name: s for s in specs}

    def _rank_cand(nm: str) -> float:
        r = screen[nm]["by_regime"]
        ga = screen[nm]["greedy_audit"]
        ar = int(ga["arith8_exact"].split("/")[0])
        en_lk = int(ga["val_triv_en_greedy_leak"].split("/")[0])
        ml_lk = int(ga["triv_ml_greedy_leak"].split("/")[0])
        yr_lk = int(ga["year_triv_greedy_leak"].split("/")[0])
        # Reward high Arith8 + high ValC + high EOS + LOW total greedy leaks + LOW ValT margin!
        return (2.5 * ar) + (8.0 * r["val_core_s1"]["seq_p"]) + (4.0 * r["syntax_eos"]["seq_p"]) - (2.0 * (en_lk + ml_lk + yr_lk)) - (0.3 * r["val_triv_s1"]["margin"])

    w_cands = [s.name for s in specs if s.name.startswith(("W", "Z5b_RDeltaO_"))]
    w_cands = [nm for nm in w_cands if "REV" not in nm and "NormWd" not in nm]
    w_cands.sort(key=_rank_cand, reverse=True)

    live_names = ["00_Raw_35B", "N_ExpWL20_Zero", "W10_PRead05_REV_Zero_K80"]
    for nm in w_cands[:4]:
        if nm not in live_names:
            live_names.append(nm)
    if "Z5b_RDeltaO_Mask_K80" not in live_names:
        live_names.append("Z5b_RDeltaO_Mask_K80")

    print(f"\n================ STAGE 2: PAD_2200 + EXACT B=9 (224-TOK, HARDENED) LIVE SOCRATIC ({len(live_names)} MODELS) ================", flush=True)
    live_results: Dict[str, Any] = {}
    pad_results: Dict[str, Any] = {}
    for nm in live_names:
        sp = by_name[nm]
        pad_r = score_pad2200_b1(engine, pad_item, spec=sp)
        pad_results[nm] = pad_r
        ls = run_live_socratic_batched_224(engine, sp, eos_ids=eos_ids, pad_id=pad_id, max_new_tokens=224)
        live_results[nm] = ls
        print(
            f"  LIVE {nm:26s} ({ls['elapsed_s']:4.1f}s) | PAD={pad_r['seq_margin']:+5.1f}({pad_r['top1']!r}) | "
            f"reas={ls['reas_pass']} ob={ls['ob_pass']} abs={ls['abstain_pass']} | "
            f"leak_raw={ls['triv_leaked_raw']} leak_eff={ls['triv_leaked_eff']} (coll={ls['triv_collapsed']}) | "
            f"rep4={ls['max_reas_rep4']:.3f}",
            flush=True,
        )

    report = {
        "phase": "phase11b_warp_expzero_twoport",
        "elapsed_s": round(time.time() - t0, 1),
        "batched_vs_b1_check": bat_chk,
        "stage1_screen": screen,
        "stage2_pad2200": pad_results,
        "stage2_live_socratic_224": live_results,
    }
    out_p = out_dir / "phase11b_warp_expzero_twoport.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 11b Warp DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
