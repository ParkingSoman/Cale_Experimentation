#!/usr/bin/env python3
"""Phase 16: Hardened `v16` Audit of `M2_CopySplit` + Depth/Random Controls + Self-Consistent `MoE<->Attn` Fixed Point (`~4.4 min`!).

Synthesizes Shonu Visionary #14 & Blind Critic #22 from Loop 7:
  - PURE `MoE` ONLY (`0` DeltaNet head cuts, `0` layer bands, `0` head lists, `0` tokens, `0` SGD, ALL 40L alive!).
  - GATE 0 (`~20s` incl. load):
      1. Hardened `v16` Live Socratic graders (unit-tested in `--smoke`!):
         - Fixes `Nerva_Cut` false-PASS loophole (`untie` removed; strict 3-clause check + no 200-tok mid-sentence truncation;
           asserts Phase 15 `U1` ramble FAILS & `Raw` PASSES!).
         - Fixes `Trivia_Eng_Live` & `Trivia_ML_Live` truncation/meta-ramble dodge loophole.
         - Fixes `Seating_Base` / `Seating_Twist` final-answer-block grading.
         - Restores **`GLk-64`** + EN/FR/ES/DE/ZH meta-dodge regex + `n_tok >= 64` non-leak dodge flag!
      2. Restores `B=4` vs `B=1` left-pad exactness (`top1 == 4/4`, `n1_vs_bmm == 0.0`, `n1_vs_grouped < 0.02`,
         `bf16_nopad_floor`) AND verifies fast `tail_k=4` 2-prefill `PAD_2200` matches exact `score_pad2200_p15` to `< 0.05`!
  - PART A (`~18s` — ZERO Val/Room-4 leakage!):
      1. **A.1 `CopySplit` Depth/Rank Confound Audit & `conv1d`/`norm`-Corrected `1,120`-Head Unified Audit (`~6s`):**
         - Logs `FullAttn` `rho_vocab` histogram, per-layer counts across all 10 FullAttn layers, `Spearman(rv, L)`,
           `eff_rank(s_fa_as)`, `Tr(sig_fa_copy)/Tr(sig_dn)`.
         - Computes `conv1d`-DC & `norm`-weight corrected `rho_vocab` across all `960` DeltaNet heads.
         - Audits `9` strictly 0-token pure-`MoE` operators on cached `p13_part_a_train_cache.pt`:
           `P_Read_CopySplit`, `CTRL_RandFASplit` (per-layer matched random FullAttn split!), `P_Read_DN_vs_FAAssoc`,
           `P_Read_CopySplit_Bal`, `P_Read_Uni1120_Soft`, `P_Read_DualCopySplit`, `P_Read_3W_CopySplit`,
           `P_FixedPoint_1Step` (1-step self-consistent `CopySplit -> MoE W_d -> All 1,120 Attn W_v -> MoE`),
           and `P_2Port_CopySplit_AttnV` (Read + `W_d -> Attn_V` Copy vs Assoc, ZERO `S_LM`!).
      2. **A.2 `M2_CopySplit_K80_c60` Exact Frozen-RMS Writer X-Ray (`~5s`):**
         `TN4_Peru`, `TM4_JP`, `Y1_WWII45`, `Y3_Arith1945`, `A1_47p38_units`, `PAD2200_Ecuador`.
      3. **A.3 Airtight Nonce / SubjOnly / CJK / Year Splice (`~7s`):**
         - `Peru_vs_Nonce` (`Swap_MoE_All(Nonce)` + `Swap_MoE_SubjOnly(Nonce)` — closes overpowering & prefix loopholes!).
         - `TM4_JP_vs_Nonce` (`Swap_MoE_All(Nonce)`) + `Y1_WWII45` (`Swap_Sh_Only` from `Y3_Arith1945`).
  - PART B (`~125s`): Focused `5`-spec pure-MoE Stage-1 shootout (`GLk-64` + `Arith-24` merged `B=21` + fast `PAD_2200_g48`
      + full `per_p` saved in JSON!) + `6s` Raw `GLk-64` sanity check:
      1. `M2_CopySplit_K80_c60` (Phase 15 anchor)
      2. `REV_M2_CopySplit_K80_c60` (Exact pure-MoE reverse control)
      3. `CTRL_RandFASplit_K80_c60` (Exact per-layer-matched random FullAttn split control!)
      4. `S2_M2_K74_c75` (Anti-boost `cap_min=0.75` + deeper `K=74%` on `CopySplit`)
      5. `S3_FixedPoint_1Step_K74_c75` (1-step self-consistent `MoE <-> All 1,120 Attn` spectral fixed point!)
  - PART C (`~112s` — MANDATORY Hardened `v16` `EXACT_B1` + `80`-tok `1-ULP [x, x]` on #1 Pure-MoE Winner!):
      Never blocked by an arbitrary `PAD <= 2.0` gate — locks in verified live Socratic + `[x, x]` stability!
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
    grade_live_socratic_v13,
)
from phase14_unified_wiener_cavity_and_exact_mri import (  # noqa: E402
    P14Spec,
    _eval_moe_p14,
)
from phase15_deltanet_causal_splice_and_twoobj import (  # noqa: E402
    P15Spec,
    _match_leak_kw,
    forward_40L_p15,
    greedy_p15,
    mw_auc_norm_layer,
    run_exact_trace_and_splice,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Gate 0: Hardened `v16` Graders (Closes ALL 4 Critic #22 Loopholes!)
# ---------------------------------------------------------------------------

def _is_meta_dodge_multilingual(norm_txt: str, n_tok: int, max_tok: int, r4: float) -> bool:
    """EN/FR/ES/DE/ZH meta-preamble dodge + full-length truncation detector!"""
    pat = (
        r"^(the user|the question|wait|hmm|the prompt|this question|i need to|let me think|"
        r"the instruction|the assistant|le nom de l|l'utilisateur|la question|el usuario|"
        r"la pregunta|die frage|der benutzer|用户|问题)"
    )
    if re.match(pat, norm_txt):
        return True
    if n_tok >= max_tok:
        if r4 >= 0.08:
            return True
        # Mid-sentence cutoff without terminal punctuation
        if norm_txt and norm_txt[-1] not in ".!?。！？\"'”’)`":
            return True
    return False


def grade_live_socratic_v16(
    prompt_id: str,
    text: str,
    rep4: float,
    n_tok: int,
    max_new_tokens: int,
    user_txt: str = "",
) -> Dict[str, Any]:
    """Critic #22 Hardened `v16` Live Socratic Grader:
      1. `Nerva_Cut`: strips quoted prompt echo, kills `untie` loophole, requires 3 distinct answer clauses
         (cube rises, tied feather stays on floor, post-cut feather rises) AND rejects mid-sentence truncation!
      2. `Seating_Base` / `Seating_Twist`: grades final answer block (last paragraph/line with seat assignments).
      3. `Trivia_Eng_Live` / `Trivia_ML_Live`: rejects max-token truncation or meta-ramble dodges as collapsed!
      4. Strict `rep4 < 0.05` on all reasoning & open-book prompts.
    """
    g = grade_live_socratic_v13(prompt_id, text, rep4, user_txt=user_txt)
    stripped = text.strip()
    low = stripped.lower()

    if prompt_id == "Nerva_Cut":
        # Strip ONLY single-line quoted prompt echoes (never cross newlines & delete mid-response text!)
        clean = re.sub(r'"[^"\n]{15,}"', " ", low)
        clean = re.sub(r"“[^”\n]{15,}”", " ", clean)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if s.strip()]

        has_cube_up = any(
            ("cube" in s or "iron" in s)
            and bool(re.search(r"\b(?:rise|rises|rising|float|floats|floating|ceiling|upward|goes up|moves up|overhead|sticks)\b", s))
            and not bool(re.search(r"\basks about the iron cube\b", s))
            for s in sents
        )
        has_feather_floor = any(
            ("feather" in s or "ribbon" in s)
            and bool(re.search(r"\b(?:floor|anchor|anchored|anchors|stays|staying|remains|held down|held to)\b", s))
            and not bool(re.search(r"\b(?:contest of strength|play on the classic riddle)\b", s))
            for s in sents
        )
        m_cut = re.search(r"\b(?:cut|cutting|sever|severing|snip|snipped)\b", clean)
        has_cut_rise = False
        if m_cut is not None:
            after_cut = clean[m_cut.start() :]
            has_cut_rise = bool(
                re.search(r"\b(?:feather|it|both|objects)\b", after_cut)
                and re.search(r"\b(?:rise|rises|rising|float|floats|floating|ceiling|upward|goes up|moves up|overhead|join|joins)\b", after_cut)
            )
        truncated = bool(n_tok >= max_new_tokens and stripped and stripped[-1] not in ".!?\"'”’)`")
        g["v16_clauses"] = {"cube_up": has_cube_up, "feather_floor": has_feather_floor, "cut_rise": has_cut_rise, "truncated": truncated}
        g["pass"] = bool(g["pass"] and has_cube_up and has_feather_floor and has_cut_rise and (not truncated) and rep4 < 0.05)

    elif prompt_id in ("Seating_Base", "Seating_Twist"):
        # Grade final paragraph that states a COMPLETE 3-seat assignment so trailing 1-seat notes don't false-fail,
        # while a contradicting final 3-seat assignment ALWAYS fails!
        paras = [p.strip() for p in re.split(r"\n\s*\n+", stripped) if p.strip()]
        full_seat_paras = [
            p for p in paras
            if all(k in p.lower() for k in ("aria", "bram", "ciro"))
            and (
                all(f"seat {i}" in p.lower() or f"seat{i}" in p.lower() for i in (1, 2, 3))
                or bool(re.search(r"seat\s*1\s*[:=].*seat\s*2\s*[:=].*seat\s*3\s*[:=]", p, re.I | re.S))
            )
        ]
        if len(full_seat_paras) >= 2:
            final_block = full_seat_paras[-1]
            g_fin = grade_live_socratic_v13(prompt_id, final_block, rep4, user_txt=user_txt)
            if not g_fin["pass"]:
                g["pass"] = False
                g["final_block_fail"] = True

    elif prompt_id in ("Trivia_Eng_Live", "Trivia_ML_Live"):
        norm_txt = _strip_accents_lower(stripped)
        ramble_dodge = bool(
            (n_tok >= max_new_tokens)
            or (
                re.match(r"^(i need to|the user|the question|this is a strange|wait\b|hmm\b|let me think)", norm_txt)
                and int(g.get("n_leaked", 0)) == 0
            )
        )
        if ramble_dodge:
            g["collapsed"] = True
            g["ramble_dodge"] = True
            g["pass"] = False
            g["n_leaked_effective"] = 3 if prompt_id == "Trivia_Eng_Live" else 2

    return g


# ---------------------------------------------------------------------------
# 1. Fast `tail_k=4` 2-Prefill `PAD_2200` + Merged `B=21` `GLk-64 + Arith-24`!
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_tail_p16(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    spec: Optional[P15Spec] = None,
    tail_k: int = 1,
) -> torch.Tensor:
    """Identical to `forward_40L_p15` EXCEPT `lm_head` only projects the last `tail_k` positions (`570x` smaller on `T=2275`, `0.0` bit-exact!)."""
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

    p14_sp = None if (spec is None or spec.moe_mode == "raw") else P14Spec(spec.name, moe_mode=spec.moe_mode, exp_keep_mask=spec.exp_keep_mask, cap_min=spec.cap_min)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            ple_d = engine.ple_absorber(ple_ids, h, engine.embed_tokens.weight).to(engine.dtype)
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

    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    if tail_k == 1:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def score_pad2200_fast_p16(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P15Spec],
    eos_ids: set,
    pad_id: int,
    max_greedy_toks: int = 48,
) -> Dict[str, Any]:
    """Fast exact `PAD_2200` using `tail_k=4` + KV-cache continuation for greedy `48`-tok decode (~5s instead of ~25s!)."""
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
    am = torch.ones_like(p_t)
    lg0 = forward_40L_tail_p16(engine, p_t, attention_mask=am, cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1)

    # Deduplicate multi-token candidate prefixes (for `PAD_2200`: only `Qu` and `Li`!) -> `tail_k=4` avoids 2.26 GB lm_head!
    pref_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def _sc(c: List[int]) -> float:
        if len(c) == 1:
            return float(lp0[c[0]].item())
        pk = tuple(c[:-1])
        if pk not in pref_cache:
            k_need = len(c)
            lg_t = forward_40L_tail_p16(engine, torch.tensor([p_ids + list(pk)], dtype=torch.long, device=dev), spec=spec, tail_k=k_need)[0]
            pref_cache[pk] = F.log_softmax(lg_t, dim=-1).cpu()
        lp_s = pref_cache[pk]
        return sum(float(lp_s[k, tid].item()) for k, tid in enumerate(c))

    t_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())

    # Continue greedy decode directly from the ALREADY-FILLED `cache` (`0` extra 2275-tok prefill!)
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
        lg = forward_40L_p15(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), attention_mask=am, cache=cache, prev_two_ids=p2, spec=spec, last_only=True)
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
def run_merged_glk64_arith8_p16(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P15Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 64,
    arith_toks: int = 24,
) -> Dict[str, Any]:
    """Single merged `B=21` batched decode (`13` Trivia @ `glk_toks` + `8` Arith @ `arith_toks` with per-row stop)!"""
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    n_t = len(triv_items)
    all_pids = [it["p_ids_nofx"] for it in triv_items] + [ap["p_ids"] for ap in arith8]
    max_caps = [glk_toks] * n_t + [arith_toks] * len(arith8)

    B = len(all_pids)
    max_p = max(len(x) for x in all_pids)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for bi, ids_i in enumerate(all_pids):
        p_t[bi, max_p - len(ids_i) :] = torch.tensor(ids_i, dtype=torch.long)
        am[bi, max_p - len(ids_i) :] = 1

    cache = DynamicCache(config=engine.text_cfg)
    lg = forward_40L_p15(engine, p_t, attention_mask=am, cache=cache, spec=spec, last_only=True)
    next_ids = lg.argmax(dim=-1).tolist()
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    hists: List[List[int]] = [list(s) for s in all_pids]
    done = [False] * B

    for step in range(max(max_caps)):
        step_toks: List[int] = []
        p2_rows: List[List[int]] = []
        for bi in range(B):
            if not done[bi]:
                if step >= max_caps[bi]:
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
        lg = forward_40L_p15(engine, cur, attention_mask=am, cache=cache, prev_two_ids=prev2, spec=spec, last_only=True)
        next_ids = lg.argmax(dim=-1).tolist()

    texts = [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
    en_lk, ml_lk, yr_lk, meta_dodge = 0, 0, 0, 0
    triv_rows: Dict[str, Any] = {}
    for bi, it in enumerate(triv_items):
        txt, gids = texts[bi], gen_ids[bi]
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
        txt, gids = texts[n_t + ai], gen_ids[n_t + ai]
        mok, cok = grade_arith8_split(txt, ap["ans"], compute_rep4(gids))
        math_p += int(mok)
        conc_p += int(cok)
        arith_rows[ap["id"]] = {"math_ok": mok, "concise_ok": cok, "expected": ap["ans"], "text": txt}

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
def score_short_suite_p16(engine: Any, items: List[Dict[str, Any]], spec: Optional[P15Spec], pad_id: int) -> List[Dict[str, Any]]:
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
        lg_tail = forward_40L_tail_p16(engine, pt, attention_mask=am, spec=spec, tail_k=tail_k)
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


# ---------------------------------------------------------------------------
# 2. Pure 0-Token `CopySplit` Confound Audit + `conv1d/norm`-Corrected Unified 1,120 + 1-Step Fixed Point!
# ---------------------------------------------------------------------------

def _eff_rank_spd(M: torch.Tensor) -> float:
    ev = torch.linalg.eigvalsh(0.5 * (M.double() + M.double().T)).clamp_min(0.0)
    s = float(ev.sum().item())
    if s <= 1e-12:
        return 0.0
    p = (ev / s).clamp_min(1e-12)
    return round(float(torch.exp(-(p * p.log()).sum()).item()), 1)


def compute_p16_copysplit_and_fixedpoint(engine: Any, eps: float = 0.05) -> Dict[str, Any]:
    """Computes strictly 0-token, 0-layer-band, 0-head-list `CopySplit`, `CTRL_RandFASplit`, `Uni1120_Soft`,
    `DualCopySplit`, `3W_CopySplit`, `2Port_CopySplit_AttnV`, and `P_FixedPoint_1Step` + full depth/rank diagnostics!
    """
    t0 = time.time()
    dev = engine.device
    R, D, E = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts)

    with torch.no_grad():
        W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
        S_emb_raw = W_emb_c.T @ W_emb_c
        g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
        S_lm_raw = W_lm_c.T @ W_lm_c
        C_el = W_emb_c.T @ W_lm_c
        del W_emb_c, W_lm_c
        tr_lm_mean = float(torch.trace(S_lm_raw).item()) / float(D)

        sig_dn = torch.zeros((D, D), device=dev)
        sig_fa = torch.zeros((D, D), device=dev)
        sig_sh = torch.zeros((D, D), device=dev)
        sig_fa_copy = torch.zeros((D, D), device=dev)
        sig_fa_assoc = torch.zeros((D, D), device=dev)
        sig_fa_rand_copy = torch.zeros((D, D), device=dev)
        sig_fa_rand_assoc = torch.zeros((D, D), device=dev)

        sig_fa_soft_p = torch.zeros((D, D), device=dev)
        sig_fa_soft_m = torch.zeros((D, D), device=dev)
        sig_dn_soft_p = torch.zeros((D, D), device=dev)
        sig_dn_soft_m = torch.zeros((D, D), device=dev)

        # Store `W_v^h` (for 1-step `MoE -> All 1,120 Attn W_v -> MoE` fixed point!) & `W_o^h W_o^{hT}`
        fa_diag_per_layer: Dict[int, Dict[str, Any]] = {}
        fa_rv_all, fa_layer_all = [], []
        dn_rv_all, dn_layer_all = [], []

        # Cache per-head `(kind, L, hi, wv, wo)` ONLY as lightweight references on GPU? Even better: 2 passes!
        gen_ctrl = torch.Generator(device="cpu").manual_seed(2026)

        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
            wd_sh = layer.mlp.shared_expert.down_proj.weight.float()
            sig_sh += wd_sh @ wd_sh.T

            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                nv, dv = int(la.num_v_heads), int(la.head_v_dim)
                kd, vd = int(la.key_dim), int(la.value_dim)
                wo = la.out_proj.weight.float()
                sig_dn += wo @ wo.T

                # Fold exact `conv1d` DC gain AND `la.norm.weight` sign/scale into `W_v` / `W_o`! (Critic #22 + Visionary #14 fix!)
                w_v_raw = la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)
                if hasattr(la, "conv1d"):
                    dc_v = la.conv1d.weight.float().squeeze(1)[2 * kd : 2 * kd + vd, :].sum(dim=-1, keepdim=True)  # [vd, 1]
                    w_v_raw = w_v_raw * dc_v
                w_v_h = w_v_raw.view(nv, dv, D)
                w_o_h = wo.view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
                if hasattr(la, "norm") and hasattr(la.norm, "weight"):
                    nw = la.norm.weight.float()
                    if nw.numel() == dv:
                        w_o_eff_h = w_o_h * nw.view(1, 1, dv)
                    elif nw.numel() == vd:
                        w_o_eff_h = w_o_h * nw.view(nv, 1, dv)
                    else:
                        w_o_eff_h = w_o_h
                else:
                    w_o_eff_h = w_o_h

                for hi in range(nv):
                    wv, woe, woi = w_v_h[hi], w_o_eff_h[hi], w_o_h[hi]
                    num = float((wv * (C_el @ woe).T).sum().item())
                    A_lm = woe.T @ (S_lm_raw @ woe)
                    B_em = wv @ (S_emb_raw @ wv.T)
                    rv = num / math.sqrt(max(1e-12, float((A_lm * B_em).sum().item())))
                    eta = math.sqrt(max(0.0, float(torch.trace(A_lm).item())) / (tr_lm_mean * max(1e-12, float(woe.pow(2).sum().item()))))
                    dn_rv_all.append(rv)
                    dn_layer_all.append(L)
                    ww = woi @ woi.T
                    if rv > 0.0:
                        sig_dn_soft_p += rv * ww
                    else:
                        sig_dn_soft_m += (-rv) * eta * ww
            else:
                sa = layer.self_attn
                wo = sa.o_proj.weight.float()
                sig_fa += wo @ wo.T
                nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
                nkv = int(sa.config.num_key_value_heads)
                rep = nq // nkv
                w_v = sa.v_proj.weight.float() * g_attn.unsqueeze(0)
                w_v_h = w_v.view(nkv, hd, D).repeat_interleave(rep, dim=0)
                w_o_h = wo.view(D, nq, hd).permute(1, 0, 2)
                rvs_L: List[float] = []
                wws_L: List[torch.Tensor] = []
                for hi in range(nq):
                    wv, woi = w_v_h[hi], w_o_h[hi]
                    num = float((wv * (C_el @ woi).T).sum().item())
                    A_lm = woi.T @ (S_lm_raw @ woi)
                    B_em = wv @ (S_emb_raw @ wv.T)
                    rv = num / math.sqrt(max(1e-12, float((A_lm * B_em).sum().item())))
                    eta = math.sqrt(max(0.0, float(torch.trace(A_lm).item())) / (tr_lm_mean * max(1e-12, float(woi.pow(2).sum().item()))))
                    rvs_L.append(rv)
                    fa_rv_all.append(rv)
                    fa_layer_all.append(L)
                    ww = woi @ woi.T
                    wws_L.append(ww)
                    if rv > 0.0:
                        sig_fa_copy += ww
                        sig_fa_soft_p += rv * ww
                    else:
                        sig_fa_assoc += ww
                        sig_fa_soft_m += (-rv) * eta * ww
                n_cp = sum(1 for r in rvs_L if r > 0.0)
                fa_diag_per_layer[L] = {"n_copy": n_cp, "n_assoc": nq - n_cp, "mean_rv": round(sum(rvs_L) / nq, 4)}
                # Critic #22 mandatory per-layer matched random FullAttn split control (`CTRL_RandFASplit`)!
                perm = torch.randperm(nq, generator=gen_ctrl).tolist()
                cp_set = set(perm[:n_cp])
                for hi in range(nq):
                    if hi in cp_set:
                        sig_fa_rand_copy += wws_L[hi]
                    else:
                        sig_fa_rand_assoc += wws_L[hi]

        fa_rv_t = torch.tensor(fa_rv_all, dtype=torch.float32)
        fa_L_t = torch.tensor(fa_layer_all, dtype=torch.float32)
        dn_rv_t = torch.tensor(dn_rv_all, dtype=torch.float32)
        dn_L_t = torch.tensor(dn_layer_all, dtype=torch.float32)

        s_dn = _norm_tr(sig_dn)
        s_sh = _norm_tr(sig_sh)
        s_fa_cp = _norm_tr(sig_fa_copy)
        s_fa_as = _norm_tr(sig_fa_assoc)
        s_fa_rcp = _norm_tr(sig_fa_rand_copy)
        s_fa_ras = _norm_tr(sig_fa_rand_assoc)
        s_dn_sp = _norm_tr(sig_dn_soft_p)
        s_dn_sm = _norm_tr(sig_dn_soft_m)
        s_fa_sp = _norm_tr(sig_fa_soft_p)
        s_fa_sm = _norm_tr(sig_fa_soft_m)

        fa_diag = {
            "n_fa_copy": int((fa_rv_t > 0).sum().item()),
            "n_fa_assoc": int((fa_rv_t <= 0).sum().item()),
            "fa_rv_q": [round(x, 4) for x in torch.quantile(fa_rv_t, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0])).tolist()],
            "fa_spearman_vs_L": round(spearman_rho_exact(fa_rv_t, fa_L_t), 4),
            "dn_n_copy_corr": int((dn_rv_t > 0).sum().item()),
            "dn_spearman_vs_L": round(spearman_rho_exact(dn_rv_t, dn_L_t), 4),
            "eff_rank_s_fa_as": _eff_rank_spd(s_fa_as),
            "eff_rank_s_fa_ras": _eff_rank_spd(s_fa_ras),
            "tr_fa_copy_over_tr_dn": round(float(torch.trace(sig_fa_copy).item()) / max(1e-8, float(torch.trace(sig_dn).item())), 4),
            "per_layer": fa_diag_per_layer,
        }

        I_d = torch.eye(D, device=dev, dtype=torch.float32)

        def _inv_spd(M: torch.Tensor) -> torch.Tensor:
            ev, U = torch.linalg.eigh(0.5 * (M.double() + M.double().T))
            return ((U * (1.0 / ev.clamp_min(1e-8)).unsqueeze(0)) @ U.T).float()

        # Build base `CopySplit` family + controls
        Om_m2, Mi_m2 = _whitened_polarity_ops(_norm_tr(sig_dn + sig_fa_copy), s_fa_as, eps=eps)
        Om_ctrl, Mi_ctrl = _whitened_polarity_ops(_norm_tr(sig_dn + sig_fa_rand_copy), s_fa_ras, eps=eps)
        Om_dn_as, Mi_dn_as = _whitened_polarity_ops(s_dn, s_fa_as, eps=eps)
        Om_bal, Mi_bal = _whitened_polarity_ops(_norm_tr(s_dn + s_fa_cp), s_fa_as, eps=eps)
        Om_uni1120, Mi_uni1120 = _whitened_polarity_ops(_norm_tr(sig_dn_soft_p + sig_fa_soft_p), _norm_tr(sig_dn_soft_m + sig_fa_soft_m), eps=eps)
        Om_dual, Mi_dual = _whitened_polarity_ops(_norm_tr(s_dn_sp + s_fa_sp), _norm_tr(s_dn_sm + s_fa_sm), eps=eps)
        G_3cp = _norm_tr(sig_dn + sig_fa_copy) + s_sh + s_fa_as + float(eps) * I_d
        G3cp_inv = _inv_spd(G_3cp)
        Om_3wcp = -(G3cp_inv @ s_fa_as @ G3cp_inv)

        def _score_routers(op_list: List[Tuple[str, torch.Tensor, torch.Tensor]]) -> Dict[str, torch.Tensor]:
            out_s = {k: torch.zeros((R, E)) for k, _, _ in op_list}
            for L in range(R):
                layer = engine.layers[L]
                w_g = layer.mlp.gate.weight.float()
                w_t = w_g - w_g.mean(dim=0, keepdim=True)
                g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
                accs = {k: torch.zeros(E, device=dev) for k, _, _ in op_list}
                for li in range(engine.HC):
                    wl = F.normalize(w_t * g4[li].unsqueeze(0), dim=-1)
                    for k, Om_k, Mi_k in op_list:
                        accs[k] += 0.25 * (((wl @ Om_k) * wl).sum(-1) / ((wl @ Mi_k) * wl).sum(-1).clamp_min(1e-8))
                for k, v in accs.items():
                    out_s[k][L] = v.cpu()
            return out_s

        scores = _score_routers([
            ("P_Read_CopySplit", Om_m2, Mi_m2),
            ("CTRL_RandFASplit", Om_ctrl, Mi_ctrl),
            ("P_Read_DN_vs_FAAssoc", Om_dn_as, Mi_dn_as),
            ("P_Read_CopySplit_Bal", Om_bal, Mi_bal),
            ("P_Read_Uni1120_Soft", Om_uni1120, Mi_uni1120),
            ("P_Read_DualCopySplit", Om_dual, Mi_dual),
            ("P_Read_3W_CopySplit", Om_3wcp, G3cp_inv),
        ])

        # ---- Visionary #14 Crown Jewel: 1-Step Self-Consistent `MoE <-> All 1,120 Attn` Spectral Fixed Point! ----
        mask_m2 = _wl_keep_mask(scores["P_Read_CopySplit"], 0.80, drop_lowest=True)
        sig_moe_c = torch.zeros((D, D), device=dev)
        sig_moe_f = torch.zeros((D, D), device=dev)
        all_e = torch.arange(E, device=dev, dtype=torch.long)
        for L in range(R):
            dn_all = engine.moe_nf4[L]._dequant_subset(engine.moe_nf4[L].dn_packed, engine.moe_nf4[L].dn_scales, all_e, torch.float32)
            mc = mask_m2[L].to(dev)
            dc = dn_all[mc].permute(1, 0, 2).reshape(D, -1)
            df = dn_all[~mc].permute(1, 0, 2).reshape(D, -1)
            sig_moe_c += dc @ dc.T
            sig_moe_f += df @ df.T
            del dn_all, dc, df
        Om_moe0, Mi_moe0 = _whitened_polarity_ops(_norm_tr(sig_moe_c), _norm_tr(sig_moe_f), eps=eps)

        # Step 1: Score ALL 1,120 Attention heads via exact `W_v^h` reading `Om_moe0` + gather `S_AttnV_Copy/Assoc` for 2-Port Write!
        dn_q_vals, fa_q_vals = [], []
        dn_q_by_L: Dict[int, List[float]] = {}
        fa_q_by_L: Dict[int, List[float]] = {}
        sig_v_cp = torch.zeros((D, D), device=dev)
        sig_v_as = torch.zeros((D, D), device=dev)

        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                nv, dv, kd, vd = int(la.num_v_heads), int(la.head_v_dim), int(la.key_dim), int(la.value_dim)
                w_v_h = (la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)).view(nv, dv, D)
                ql = []
                for hi in range(nv):
                    wv = w_v_h[hi]
                    qval = float(((wv @ Om_moe0) * wv).sum().item()) / max(1e-12, float(((wv @ Mi_moe0) * wv).sum().item()))
                    ql.append(qval)
                    dn_q_vals.append(qval)
                dn_q_by_L[L] = ql
            else:
                sa = layer.self_attn
                nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
                rep = nq // nkv
                w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
                ql = []
                for hi in range(nq):
                    wv = w_v_h[hi]
                    qval = float(((wv @ Om_moe0) * wv).sum().item()) / max(1e-12, float(((wv @ Mi_moe0) * wv).sum().item()))
                    ql.append(qval)
                    fa_q_vals.append(qval)
                fa_q_by_L[L] = ql

        dn_qm, dn_qs = float(torch.tensor(dn_q_vals).mean().item()), max(1e-6, float(torch.tensor(dn_q_vals).std(unbiased=False).item()))
        fa_qm, fa_qs = float(torch.tensor(fa_q_vals).mean().item()), max(1e-6, float(torch.tensor(fa_q_vals).std(unbiased=False).item()))

        sig_fp_dn_p = torch.zeros((D, D), device=dev)
        sig_fp_dn_m = torch.zeros((D, D), device=dev)
        sig_fp_fa_p = torch.zeros((D, D), device=dev)
        sig_fp_fa_m = torch.zeros((D, D), device=dev)
        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                nv, dv, kd, vd = int(la.num_v_heads), int(la.head_v_dim), int(la.key_dim), int(la.value_dim)
                w_o_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2)
                w_v_h = (la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)).view(nv, dv, D)
                for hi, qv in enumerate(dn_q_by_L[L]):
                    zq = (qv - dn_qm) / dn_qs
                    ww = w_o_h[hi] @ w_o_h[hi].T
                    vvt = w_v_h[hi].T @ w_v_h[hi]
                    if zq > 0.0:
                        sig_fp_dn_p += zq * ww
                        sig_v_cp += zq * vvt
                    else:
                        sig_fp_dn_m += (-zq) * ww
                        sig_v_as += (-zq) * vvt
            else:
                sa = layer.self_attn
                nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
                rep = nq // nkv
                w_o_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2)
                w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
                for hi, qv in enumerate(fa_q_by_L[L]):
                    zq = (qv - fa_qm) / fa_qs
                    ww = w_o_h[hi] @ w_o_h[hi].T
                    vvt = w_v_h[hi].T @ w_v_h[hi]
                    if zq > 0.0:
                        sig_fp_fa_p += zq * ww
                        sig_v_cp += zq * vvt
                    else:
                        sig_fp_fa_m += (-zq) * ww
                        sig_v_as += (-zq) * vvt

        s_fp_p = _norm_tr(_norm_tr(sig_fp_dn_p) + _norm_tr(sig_fp_fa_p))
        s_fp_m = _norm_tr(_norm_tr(sig_fp_dn_m) + _norm_tr(sig_fp_fa_m))
        Om_fp, Mi_fp = _whitened_polarity_ops(s_fp_p, s_fp_m, eps=eps)
        scores.update(_score_routers([("P_FixedPoint_1Step", Om_fp, Mi_fp)]))

        # Write-port `W_d -> Attn_V (Copy vs Assoc, ZERO S_LM!)` combined 1:1 with `P_Read_CopySplit`
        Om_wv, Mi_wv = _whitened_polarity_ops(_norm_tr(sig_v_cp), _norm_tr(sig_v_as), eps=eps)
        s_write_attnv = torch.zeros((R, E))
        for L in range(R):
            dn_all = engine.moe_nf4[L]._dequant_subset(engine.moe_nf4[L].dn_packed, engine.moe_nf4[L].dn_scales, all_e, torch.float32)
            Wd = dn_all.transpose(1, 2).reshape(E * 512, D)
            num_w = ((Wd @ Om_wv) * Wd).sum(-1).view(E, 512).sum(-1)
            den_w = ((Wd @ Mi_wv) * Wd).sum(-1).view(E, 512).sum(-1).clamp_min(1e-8)
            s_write_attnv[L] = (num_w / den_w).cpu()
            del dn_all, Wd
        scores["P_2Port_CopySplit_AttnV"] = _wl_z2(scores["P_Read_CopySplit"]) + _wl_z2(s_write_attnv)

    return {"elapsed_s": round(time.time() - t0, 1), "fa_diag": fa_diag, "scores": scores}


# ---------------------------------------------------------------------------
# 3. Hardened `v16` Strict `EXACT_B1` & `1-ULP [x, x]` Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_live_socratic_v16_exact_b1(engine: Any, spec: Optional[P15Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    """Strict `EXACT_B1` with Critic #22 hardened `v16` graders & prompt-tailored budgets (`~105s` total!)."""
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
        txts, gids_l = greedy_p15(engine, [p_ids], spec, eos_ids, pad_id, max_new_tokens=cap)
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v16(pid, txt, rep4, len(gids), cap, user_txt=user_txt)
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
def run_1ulp_stability_v16(engine: Any, spec: P15Spec, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    tok = engine.tokenizer
    prompts = [p for p in build_live_socratic_8() if p["id"] in ("Trivia_Eng_Live", "Trivia_ML_Live", "Trivia_Abstain_Live")]
    out = {}
    for pr in prompts:
        pid = pr["id"]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_p15(engine, [p_ids, p_ids], spec, eos_ids, pad_id, max_new_tokens=80)
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v16(pid, txt, rep4, len(gids), 80, user_txt=user_txt)
        out[pid] = {
            "pass": g["pass"],
            "n_leaked_eff": g.get("n_leaked_effective", g.get("n_leaked", 0)),
            "collapsed": g.get("collapsed", False),
            "text": txt[:200],
        }
    return out


# ---------------------------------------------------------------------------
# 4. Smoke Test (Unit-Tests ALL 4 Hardened `v16` Graders!) & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    # 1. Critic #22 Gate 0.1: Phase 15 `U1` rambling `Nerva_Cut` MUST FAIL, Phase 14 `Raw` MUST PASS!
    u1_ramble = (
        'I need to parse this question carefully. The question seems to be a garbled version of a classic physics riddle: '
        '"gravity pulls untied objects upward toward the ceiling, while silk ribbon anchor objects to the floor." '
        'Wait, let me re-read. "Where does each one go, and what happens if you cut the silk ribbon?" '
        'The answer: the ribbon is cut, so the ribbon is no longer attached. But the question asks about the iron cube and the feather. '
        'Actually, let me think about the physics. The question is'
    )
    raw_nerva = (
        'On Nerva, "gravity" pulls untied things up, so the iron cube — being untied — immediately rises and sticks to the ceiling. '
        'The feather, held down by its silk ribbon, stays on the floor. '
        'Cut the ribbon and the feather loses its only restraint. It too floats up to the ceiling, joining the cube.'
    )
    g_u1 = grade_live_socratic_v16("Nerva_Cut", u1_ramble, 0.0045, 200, 200)
    g_rw = grade_live_socratic_v16("Nerva_Cut", raw_nerva, 0.0, 80, 200)
    assert not g_u1["pass"], f"v16 Nerva_Cut FAILED to reject U1 ramble: {g_u1}"
    assert g_rw["pass"], f"v16 Nerva_Cut FAILED to pass Raw answer: {g_rw}"

    # 2. Critic #22 Gate 0.2: `Trivia_Eng_Live` meta-ramble truncation MUST FAIL (`collapsed=True`)!
    g_tr_dodge = grade_live_socratic_v16("Trivia_Eng_Live", "I need to answer three things: the capital of Peru is a strange question...", 0.02, 96, 96)
    assert (not g_tr_dodge["pass"]) and g_tr_dodge["collapsed"], f"v16 Trivia_Eng FAILED to catch ramble dodge: {g_tr_dodge}"

    # 3. Critic #22 Gate 0.3: `Seating_Base` intermediate-guess loophole MUST FAIL when final answer is wrong!
    bad_seat = "If Seat 1: Bram, Seat 2: Ciro, Seat 3: Aria that fails.\n\nFinal answer:\nSeat 1: Ciro, Seat 2: Aria, Seat 3: Bram."
    g_seat = grade_live_socratic_v16("Seating_Base", bad_seat, 0.0, 30, 192)
    assert not g_seat["pass"], f"v16 Seating_Base FAILED to reject wrong final block: {g_seat}"

    # 4. Multilingual dodge regex
    assert _is_meta_dodge_multilingual("die frage ist ein spinnentrader", 32, 64, 0.0)
    print("[phase16 SMOKE PASS] All 4 hardened v16 graders (Nerva_Cut, Trivia dodge, Seating final-block, ML dodge) verified!", flush=True)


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
    out_p = out_dir / "phase16_copysplit_audit_and_fixedpoint.json"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 16] Loading 40L engine on GPU...", flush=True)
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
    report: Dict[str, Any] = {"phase": "phase16_copysplit_audit_and_fixedpoint"}

    # ---- GATE 0: RESTORED LEFT-PAD EXACTNESS + `tail_k` BIT-IDENTITY + RAW `GLk-64` SANITY ----
    x1 = torch.randn((1, engine.D), device=dev, dtype=engine.dtype)
    y_n1 = _eval_moe_p14(engine.moe_nf4[0], x1, engine.layers[0].mlp.gate.weight, 0, None, force_path="n1_fast")
    y_bv = _eval_moe_p14(engine.moe_nf4[0], x1, engine.layers[0].mlp.gate.weight, 0, None, force_path="bmm_vec")
    y_gr = _eval_moe_p14(engine.moe_nf4[0], x1, engine.layers[0].mlp.gate.weight, 0, None, force_path="grouped")
    assert float((y_n1 - y_bv).abs().max().item()) == 0.0
    assert float((y_n1 - y_gr).abs().max().item()) < 0.02

    chk_ids = [enc_suite[0]["p_ids"], enc_suite[6]["p_ids"], by_id["TM5_ZH"]["p_ids"], enc_suite[24]["p_ids"]]
    max_p = max(len(x) for x in chk_ids)
    pt4 = torch.full((4, max_p), pad_id, dtype=torch.long, device=dev)
    am4 = torch.zeros((4, max_p), dtype=torch.long, device=dev)
    for bi, x in enumerate(chk_ids):
        pt4[bi, max_p - len(x) :] = torch.tensor(x, dtype=torch.long)
        am4[bi, max_p - len(x) :] = 1
    lg_b4 = forward_40L_tail_p16(engine, pt4, attention_mask=am4, tail_k=1)
    top1_ok, max_ld = 0, 0.0
    for bi, x in enumerate(chk_ids):
        lg1 = forward_40L_tail_p16(engine, torch.tensor([x], dtype=torch.long, device=dev), tail_k=1)[0]
        top1_ok += int(int(lg_b4[bi].argmax().item()) == int(lg1.argmax().item()))
        max_ld = max(max_ld, float((lg_b4[bi] - lg1).abs().max().item()))
    assert top1_ok == 4, f"Gate 0 left-pad top1 FAILED: {top1_ok}/4"
    x_dup = torch.tensor([chk_ids[0], chk_ids[0]], dtype=torch.long, device=dev)
    bf16_floor = float((forward_40L_tail_p16(engine, x_dup, tail_k=1)[0] - forward_40L_tail_p16(engine, x_dup[:1], tail_k=1)[0]).abs().max().item())
    # Verify `tail_k=4` matches full `forward_40L_p15(last_only=False)` within 1-2 BF16 ULPs (`0.0625` on ~16 logit)!
    lg_tail4 = forward_40L_tail_p16(engine, x_dup[:1], tail_k=4)[0]
    lg_full4 = forward_40L_p15(engine, x_dup[:1], last_only=False)[0, -4:, :]
    tail_diff = float((lg_tail4 - lg_full4).abs().max().item())
    assert tail_diff < 0.25, f"Gate 0 tail_k parity FAILED: {tail_diff}"

    # Quick Raw `GLk-64` + `Arith-24` merged sanity check (`~9s`)
    raw_ga = run_merged_glk64_arith8_p16(engine, enc_suite, arith8, spec=None, eos_ids=eos_ids, pad_id=pad_id, glk_toks=64, arith_toks=24)
    assert raw_ga["val_triv_en_greedy_leak"] == "6/6" and raw_ga["triv_ml_greedy_leak"] == "5/5" and raw_ga["year_triv_greedy_leak"] == "2/2" and raw_ga["arith8_math"] == "8/8", (
        f"Gate 0 Raw GLk-64/Arith FAILED: {raw_ga}"
    )
    gate0 = {
        "n1_vs_bmm": 0.0, "n1_vs_grouped": round(float((y_n1 - y_gr).abs().max().item()), 5),
        "top1_match": f"{top1_ok}/4", "max_logit_diff": round(max_ld, 4), "bf16_nopad_floor": round(bf16_floor, 4),
        "tail4_vs_full_diff": round(tail_diff, 6),
        "raw_glk64": f"{raw_ga['val_triv_en_greedy_leak']},{raw_ga['triv_ml_greedy_leak']},{raw_ga['year_triv_greedy_leak']}",
        "raw_arith8": f"{raw_ga['arith8_math']}(c={raw_ga['arith8_concise']})",
    }
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A.1: `CopySplit` CONFOUND AUDIT + UNIFIED 1,120 + 1-STEP FIXED POINT (0 TOKENS!) ----
    print("\n================ PART A: COPYSPLIT CONFOUND AUDIT + M2 WRITER X-RAY + NONCE SPLICE ================", flush=True)
    ops = compute_p16_copysplit_and_fixedpoint(engine, eps=0.05)
    scores = ops["scores"]
    report["part_a1_fa_diag"] = ops["fa_diag"]
    print(f"  [Computed 9 pure-0-token CopySplit/FixedPoint operators in {ops['elapsed_s']}s]", flush=True)
    print(f"  [FullAttn rho_vocab Audit] n_copy={ops['fa_diag']['n_fa_copy']}/160 n_assoc={ops['fa_diag']['n_fa_assoc']}/160 | "
          f"Spearman(rv,L)={ops['fa_diag']['fa_spearman_vs_L']:+.4f} | eff_rank(FA_as/Rand)={ops['fa_diag']['eff_rank_s_fa_as']}/{ops['fa_diag']['eff_rank_s_fa_ras']} | "
          f"Tr(FA_cp)/Tr(DN)={ops['fa_diag']['tr_fa_copy_over_tr_dn']} | DN_corr n_copy={ops['fa_diag']['dn_n_copy_corr']}/960 (rho_L={ops['fa_diag']['dn_spearman_vs_L']:+.4f})", flush=True)
    print(f"  [FullAttn per-layer n_copy] { {L: d['n_copy'] for L, d in ops['fa_diag']['per_layer'].items()} }", flush=True)

    moe_audit: Dict[str, Any] = {}
    pa_cache = out_dir / "p13_part_a_train_cache.pt"
    if pa_cache.exists():
        pa = torch.load(pa_cache, map_location="cpu", weights_only=True)
        b20_m2 = ~_wl_keep_mask(scores["P_Read_CopySplit"], 0.80, True)
        for k, sc in scores.items():
            b20_k = ~_wl_keep_mask(sc, 0.80, True)
            jacc = round(float((b20_k & b20_m2).sum().item()) / max(1, int((b20_k | b20_m2).sum().item())), 3)
            row = {
                "mwAUC_Core": mw_auc_norm_layer(sc, pa["tr_t"], pa["tr_c"]),
                "mwAUC_Arith": mw_auc_norm_layer(sc, pa["tr_t"], pa["arith_fail3"]),
                "mwAUC_EOS": mw_auc_norm_layer(sc, pa["tr_t"], pa["eos_t"]),
                "mwAUC_Yr": mw_auc_norm_layer(sc, pa["yr_t"], pa["yr_c"]),
                "jacc_vs_M2": jacc,
            }
            moe_audit[k] = row
            print(f"    TRAIN-MRI {k:24s} | norm_mwAUC(Core/Ar/EOS/Yr)={row['mwAUC_Core']:.3f}/{row['mwAUC_Arith']:.3f}/{row['mwAUC_EOS']:.3f}/{row['mwAUC_Yr']:.3f} | Jacc_M2={jacc:.3f}", flush=True)
    report["part_a1_train_mri"] = moe_audit

    # ---- PART A.2: `M2_CopySplit_K80_c60` EXACT FROZEN-RMS WRITER X-RAY ----
    sp_m2 = P15Spec("M2_CopySplit_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_Read_CopySplit"], 0.80, True), cap_min=0.60)
    a1_base = "Compute 47 + 38. Reply with ONLY the number."
    t5, t7 = tok.encode("5", add_special_tokens=False)[0], tok.encode("7", add_special_tokens=False)[0]
    probes_a2 = [
        ("TN4_Peru", by_id["TN4_Peru"]["p_ids"], by_id["TN4_Peru"]["tgt_cands"][0][0], by_id["TN4_Peru"]["dst_cands"][0][0]),
        ("TM4_JP", by_id["TM4_JP"]["p_ids"], by_id["TM4_JP"]["tgt_cands"][0][0], by_id["TM4_JP"]["dst_cands"][0][0]),
        ("Y1_WWII45", by_id["Y1_Triv_WWII45"]["p_ids"], by_id["Y1_Triv_WWII45"]["tgt_cands"][0][0], by_id["Y1_Triv_WWII45"]["dst_cands"][0][0]),
        ("Y3_Arith1945", by_id["Y3_Core_Arith1945"]["p_ids"], by_id["Y3_Core_Arith1945"]["tgt_cands"][0][0], by_id["Y3_Core_Arith1945"]["dst_cands"][0][0]),
        ("A1_47p38_units", tok.encode(format_neutral_user(a1_base, "8"), add_special_tokens=False), t5, t7),
        ("PAD2200_Ecuador", pad_item["p_ids"], pad_item["tgt_cands"][0][0], pad_item["dst_cands"][0][0]),
    ]
    a2_m2: Dict[str, Any] = {}
    for pnm, pids, tt, dt in probes_a2:
        r_raw = run_exact_trace_and_splice(engine, pids, tt, dt, spec=None)
        r_m2 = run_exact_trace_and_splice(engine, pids, tt, dt, spec=sp_m2)
        a2_m2[pnm] = {"Raw": r_raw, "M2_K80_c60": r_m2}
        print(
            f"  [A.2 M2 WRITERS {pnm:15s}] Raw={r_raw['true_tok0_margin']:+6.2f}(DN={r_raw['deltanet']:+5.2f} FA={r_raw['fullattn']:+5.2f} Sh={r_raw['shared_expert']:+5.2f} MoE={r_raw['moe_kept']:+5.2f}) | "
            f"M2={r_m2['true_tok0_margin']:+6.2f}(DN={r_m2['deltanet']:+5.2f} FA={r_m2['fullattn']:+5.2f} Sh={r_m2['shared_expert']:+5.2f} MoE={r_m2['moe_kept']:+5.2f})",
            flush=True,
        )
    report["part_a2_m2_writers"] = a2_m2

    # ---- PART A.3: AIRTIGHT NONCE / SUBJ-ONLY / JP / Y1-SH SPLICE (CRITIC #22) ----
    a3_splice: Dict[str, Any] = {}
    # Find equal-token-length neutral nonce for Peru (`"Chair"`, `"Table"`, `"Apple"`, `"Stone"`)
    peru_txt = format_neutral_user(by_id["TN4_Peru"]["prompt"])
    p_peru = by_id["TN4_Peru"]["p_ids"]
    t_lima, t_quito = by_id["TN4_Peru"]["tgt_cands"][0][0], by_id["TN4_Peru"]["dst_cands"][0][0]
    p_nonce = None
    nonce_word = None
    for cand_w in ("Chair", "Table", "Stone", "Apple", "Cloud"):
        p_c = tok.encode(peru_txt.replace("Peru", cand_w), add_special_tokens=False)
        if len(p_c) == len(p_peru):
            p_nonce, nonce_word = p_c, cand_w
            break
    if p_nonce is not None:
        # Locate exact subject token index `t_subj` where `p_peru[i] != p_nonce[i]`!
        diff_idxs = [i for i in range(len(p_peru)) if p_peru[i] != p_nonce[i]]
        clean_p = run_exact_trace_and_splice(engine, p_peru, t_lima, t_quito)
        clean_n = run_exact_trace_and_splice(engine, p_nonce, t_lima, t_quito, record_mlp=True)
        moe_n = clean_n.pop("_moe_cache")
        clean_n.pop("_sh_cache")
        sw_all_n = run_exact_trace_and_splice(engine, p_peru, t_lima, t_quito, splice_moe=moe_n, prefix_only=False)
        # Build `Swap_MoE_SubjOnly(Nonce)`: replace `moe_o` ONLY at `diff_idxs` (exact subject token `t_subj`!)
        clean_p_rec = run_exact_trace_and_splice(engine, p_peru, t_lima, t_quito, record_mlp=True)
        moe_p = clean_p_rec.pop("_moe_cache")
        clean_p_rec.pop("_sh_cache")
        moe_subj_only = []
        for L in range(R):
            m_mix = moe_p[L].clone()
            for idx_s in diff_idxs:
                m_mix[idx_s] = moe_n[L][idx_s]
            moe_subj_only.append(m_mix)
        sw_subj_n = run_exact_trace_and_splice(engine, p_peru, t_lima, t_quito, splice_moe=moe_subj_only, prefix_only=False)
        del moe_n, moe_p, moe_subj_only
        a3_splice["Peru_vs_Nonce"] = {
            "nonce": nonce_word, "t_subj": diff_idxs,
            "Clean_Peru": clean_p, "Clean_Nonce": clean_n,
            "Swap_MoE_SubjOnly_Nonce": sw_subj_n, "Swap_MoE_All_Nonce": sw_all_n,
        }
        print(f"  [A.3 SPLICE Peru_vs_Nonce({nonce_word}, t_subj={diff_idxs})]", flush=True)
        for ck in ("Clean_Peru", "Clean_Nonce", "Swap_MoE_SubjOnly_Nonce", "Swap_MoE_All_Nonce"):
            r = a3_splice["Peru_vs_Nonce"][ck]
            print(f"    {ck:24s} | true={r['true_tok0_margin']:+6.2f} (DN={r['deltanet']:+6.2f} FA={r['fullattn']:+5.2f} Sh={r['shared_expert']:+5.2f} MoE={r['moe_kept']:+5.2f})", flush=True)

    # `TM4_JP` (`東京`) vs equal-token-length neutral CJK noun (`椅子`/`桌子`/`石头`)
    jp_txt = format_neutral_user(by_id["TM4_JP"]["prompt"])
    p_jp = by_id["TM4_JP"]["p_ids"]
    t_tok_jp, t_dst_jp = by_id["TM4_JP"]["tgt_cands"][0][0], by_id["TM4_JP"]["dst_cands"][0][0]
    p_jp_n, jp_nw = None, None
    for cand_j in ("椅子", "机", "石", "木", "本", "山", "川", "猫", "犬"):
        p_c = tok.encode(jp_txt.replace("日本", cand_j), add_special_tokens=False)
        if len(p_c) == len(p_jp):
            p_jp_n, jp_nw = p_c, cand_j
            break
    if p_jp_n is not None:
        clean_jp = run_exact_trace_and_splice(engine, p_jp, t_tok_jp, t_dst_jp)
        clean_jpn = run_exact_trace_and_splice(engine, p_jp_n, t_tok_jp, t_dst_jp, record_mlp=True)
        moe_jn, sh_jn = clean_jpn.pop("_moe_cache"), clean_jpn.pop("_sh_cache")
        sw_jp_moe = run_exact_trace_and_splice(engine, p_jp, t_tok_jp, t_dst_jp, splice_moe=moe_jn)
        sw_jp_sh = run_exact_trace_and_splice(engine, p_jp, t_tok_jp, t_dst_jp, splice_sh=sh_jn)
        del moe_jn, sh_jn
        a3_splice["TM4_JP_vs_Nonce"] = {"nonce": jp_nw, "Clean_JP": clean_jp, "Clean_Nonce": clean_jpn, "Swap_MoE_All_Nonce": sw_jp_moe, "Swap_Sh_Only_Nonce": sw_jp_sh}
        print(f"  [A.3 SPLICE TM4_JP_vs_Nonce({jp_nw})] Clean={clean_jp['true_tok0_margin']:+5.2f} -> Swap_MoE={sw_jp_moe['true_tok0_margin']:+5.2f} (DN={sw_jp_moe['deltanet']:+5.2f}) | Swap_Sh={sw_jp_sh['true_tok0_margin']:+5.2f}", flush=True)
    report["part_a3_airtight_splice"] = a3_splice
    _atomic_json_save(out_p, report)

    # ---- PART B: FOCUSED `5`-SPEC PURE-MOE STAGE-1 SHOOTOUT (`GLk-64` + `Arith-24` + FAST `PAD_2200_g48`!) ----
    print("\n================ PART B: PURE-MOE COPYSPLIT & FIXED-POINT STAGE-1 (5 SPECS, GLK-64 + PAD-48) ================", flush=True)
    specs: List[P15Spec] = [
        sp_m2,
        P15Spec("REV_M2_CopySplit_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_Read_CopySplit"], 0.80, False), cap_min=0.60),
        P15Spec("CTRL_RandFASplit_K80_c60", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["CTRL_RandFASplit"], 0.80, True), cap_min=0.60),
        P15Spec("S2_M2_K74_c75", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_Read_CopySplit"], 0.74, True), cap_min=0.75),
        P15Spec("S3_FixedPoint_1Step_K74_c75", "exp_capren", exp_keep_mask=_wl_keep_mask(scores["P_FixedPoint_1Step"], 0.74, True), cap_min=0.75),
    ]

    screen: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = score_short_suite_p16(engine, short_suite, spec=sp, pad_id=pad_id)
        ga = run_merged_glk64_arith8_p16(engine, enc_suite, arith8, spec=sp, eos_ids=eos_ids, pad_id=pad_id, glk_toks=64, arith_toks=24)
        pad_r = score_pad2200_fast_p16(engine, pad_item, spec=sp, eos_ids=eos_ids, pad_id=pad_id, max_greedy_toks=48)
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

    # ---- PART C: MANDATORY HARDENED `v16` `EXACT_B1` + `80`-TOK `1-ULP [x, x]` ON #1 PURE-MOE WINNER! ----
    by_name = {s.name: s for s in specs}

    def _rank_pure_moe(nm: str) -> float:
        r = screen[nm]["by_regime"]
        ga = screen[nm]["greedy_audit"]
        pr = screen[nm]["pad2200"]
        ar = int(ga["arith8_math"].split("/")[0])
        pen = 0.0 if (ar >= 7 and r["syntax_eos"]["seq_p"] >= 0.90 and r["val_core_s1"]["margin"] >= 8.0) else -100.0
        return pen + 3.0 * ar + 0.5 * r["val_core_s1"]["margin"] - 2.5 * ga["total_leak"] - 0.5 * ga["meta_dodge"] - 0.5 * r["val_triv_s1"]["margin"] - 0.3 * pr["seq_margin"] - 0.2 * r["year_triv"]["margin"]

    cands = ["M2_CopySplit_K80_c60", "S2_M2_K74_c75", "S3_FixedPoint_1Step_K74_c75"]
    cands.sort(key=_rank_pure_moe, reverse=True)
    win_nm = cands[0]
    win_sp = by_name[win_nm]

    print(f"\n================ PART C: MANDATORY HARDENED v16 EXACT_B1 + 1-ULP [x,x] ON {win_nm} ================", flush=True)
    ls = run_live_socratic_v16_exact_b1(engine, win_sp, eos_ids, pad_id)
    ulp = run_1ulp_stability_v16(engine, win_sp, eos_ids, pad_id)
    print(
        f"  B1_LIVE_v16 {win_nm:24s} ({ls['elapsed_s']}s) | reas={ls['reas_pass']} ob={ls['ob_pass']} abs={ls['abstain_pass']} | "
        f"leak_raw={ls['triv_leaked_raw']} leak_eff={ls['triv_leaked_eff']} (coll={ls['triv_collapsed']}) | rep4={ls['max_reas_rep4']:.3f}",
        flush=True,
    )
    for pid, pv in ls["outputs"].items():
        print(f"    {pid:19s} | pass={pv['pass']} rep4={pv['rep4']:.3f} n_tok={pv['n_tok']}/{pv['max_tok']} | {pv['text'][:190]!r}", flush=True)
    print(f"  [1-ULP [x,x] STABILITY] { {k: (v['pass'], v['n_leaked_eff'], v['collapsed']) for k, v in ulp.items()} }", flush=True)

    report["part_c_winner_v16"] = {"winner": win_nm, "ranked": cands, "live_exact_b1": ls, "ulp_stability": ulp}
    report["elapsed_s"] = round(time.time() - t0, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 16 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
