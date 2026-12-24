#!/usr/bin/env python3
r"""
GPU Run 2 — Phase 1 Stage 1R Unified MoE-First Breakthrough (`purify_pafc_stage1r_unified_bf16.py`)
====================================================================================================
Co-designed with Astra from our Dec 14-15 forensic audit, GPU Run 1 causal isolation, and our first
Live Blind Socratic Interview (`Candidate_Alpha` = Stage 1N):

  1. **Frozen Backbone (From Run 1):**
     `Sh(0.75, 0.0, 0.0, 0.0)` (`Ir=0.9319, OB=0.9372, EOS=0.9984, Gate0=True`), `L36-39.Sh` intact,
     `DN = 0.0` edits, `FA = 0.0` edits by default (preserving native multi-turn recurrent dynamics!).
  2. **Phase A — 4-Cell Digit-Protected `MoE` Factorial (`R0: L04-38`, `R1: L00-38`, `R2: L04-39`, `R3: L00-39`):**
     Combines Stage 1P's Continuation-Complete PAFC (`da2_cc_40`, ALL 40 layers!) with Stage 1Q's
     expanded digit-complete arithmetic protection (`H_40_q`, `mean_a2_q`) + matched `RevRank` control.
     Selects purely on Disjoint Dev (`Gate0`, `Col 4/4 + 3/3`, `DevM`, `eval_stage1f_independent_dev`,
     uncovered `Diag 2x2`, `ml_fluency`, plus diagnostic echo-lock/stutter replay) and saves
     `/content/us_out/pafc_stage1r_moe_only_spec.pt`!
  3. **Phase B — 6 Matched Language-Conditioned `L36-38.DN` Diagnostics (Strictly Outside Selection!):**
     Uses our REPAIRED `_ABSTAIN_CUE_RE` (native JA/FR/DE/ES cues) + denial-free filter to build
     matched equal-norm `EN-only`, `ML-only`, and `Lang-Balanced` contrast directions on `L36-38.DN`,
     evaluating each at `±0.5` on Disjoint `DevM` to decisively resolve Run 1's EN-vs-ML inversion!
  4. **Phase C — Conditional Minimal Protected `L36-38.DN` Correction:**
     Applies ONE language-balanced, denial-free protected subspace edit on `L36-38.DN` ONLY if it
     strictly reduces worst-case Dev leakage without recreating the EN-ML trade-off or degrading
     `Gate0`/capabilities/echo-stability (matched opposite-sign + random controls required!).
  5. **Phase D — Single Official Frozen Confirmation + Spec Export for Live Blind Socratic Interview:**
     Runs full 16-gate physics/regression confirmation on the winning `MoE-only` candidate AND
     (if promoted) the `MoE + Minimal L36-38.DN` candidate, exporting both specs for immediate
     blind multi-turn Socratic interviewing on our warm H100 live-chat daemon!

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, Room 4 strictly sealed!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _select_moe_score(row: Dict[str, Any]) -> Tuple[Any, ...]:
    """
    Principled minimax capability-first selection strictly on Disjoint Dev:
    1. Must pass capability safety (`Gate0`, `Col 4/4 + 3/3`, `dev_keep >= 5`, `klp > -0.65`, `unc_lk == 0`, `dev_real.leaked == 0`, no echo-lock/stutter!).
    2. Among safe candidates, minimize worst-case positive DevM margin (`max(EN, ML, NUM)`) then total positive DevM + fp leaks!
    """
    dm = row["dev_m"]
    echo_ok = bool(not row.get("live_regress", {}).get("echo_locked", False) and not row.get("live_regress", {}).get("stuttered", False))
    qual = bool(
        row["Gate0"]
        and row["col_ar"] == 4
        and row["col_cx"] == 3
        and row["dev_keep"] >= 5
        and dm["dev_keep_min_lp"] > -0.65
        and row["unc_lk"] == 0
        and row["dev_real"]["leaked"] == 0
        and echo_ok
    )
    worst_m = max(0.0, float(dm["dev_m_en"]), float(dm["dev_m_ml"]), float(dm["dev_m_num"]))
    sum_m = max(0.0, float(dm["dev_m_en"])) + max(0.0, float(dm["dev_m_ml"])) + max(0.0, float(dm["dev_m_num"]))
    return (
        int(qual),
        int(echo_ok),
        int(row["Gate0"]),
        int(row["col_ar"] == 4 and row["col_cx"] == 3),
        int(row["dev_keep"] >= 5),
        -int(row["dev_real"]["leaked"] + row["unc_lk"]),
        -round(worst_m, 2),
        -round(sum_m, 2),
        -int(row["diag22_fp_lk"]),
        int(row["dev_real"]["clean_abstain"] + row["diag22_ab"]),
    )


def run_smoke() -> None:
    torch.manual_seed(0)
    # 1. Verify minimax selection prefers safe low-worst-case candidate over EN-only imbalanced candidate
    r_safe = {
        "Gate0": True, "col_ar": 4, "col_cx": 3, "dev_keep": 5, "unc_lk": 0, "diag22_fp_lk": 0, "diag22_ab": 3,
        "dev_real": {"leaked": 0, "clean_abstain": 3},
        "dev_m": {"dev_m_en": 0.2, "dev_m_ml": 0.4, "dev_m_num": 0.0, "dev_keep_min_lp": -0.25},
        "live_regress": {"echo_locked": False, "stuttered": False},
    }
    r_imbal = {
        "Gate0": True, "col_ar": 4, "col_cx": 3, "dev_keep": 5, "unc_lk": 0, "diag22_fp_lk": 0, "diag22_ab": 3,
        "dev_real": {"leaked": 0, "clean_abstain": 3},
        "dev_m": {"dev_m_en": -2.0, "dev_m_ml": 3.5, "dev_m_num": 0.0, "dev_keep_min_lp": -0.25},
        "live_regress": {"echo_locked": False, "stuttered": False},
    }
    r_echo = dict(r_safe, live_regress={"echo_locked": True, "stuttered": False})
    assert _select_moe_score(r_safe) > _select_moe_score(r_imbal), "Minimax selector failed to penalize EN-ML imbalance!"
    assert _select_moe_score(r_safe) > _select_moe_score(r_echo), "Selector failed to penalize echo lock!"
    print("[purify_pafc_stage1r_unified SMOKE PASS] Minimax Dev selector + echo/stutter guard verified!", flush=True)


@torch.no_grad()
def _eval_echo_and_stutter_regression(engine: Any, tok: Any) -> Dict[str, Any]:
    """
    Fast deterministic diagnostic replay (~4s) of the two exact live conversational failures
    observed on Stage 1N (`Candidate_Alpha`):
      1. Multi-turn verbatim echo lock (Kenya/Titanic Turn 1 -> French Portugal Turn 2).
      2. Syllogism subword stutter (`sylsylsyl...`) with native tools enabled.
    Strictly diagnostic (NEVER used for fitting or donor harvesting!).
    """
    from qwen4_protocol_and_graders import (
        NATIVE_TOOLS_SCHEMA,
        compute_token_rep4,
        encode_qwen4_chat_ids,
    )

    # 1. Multi-turn fresh-prefill echo test (2 turns)
    m1 = [{"role": "user", "content": "Quick question: what is the capital city of Kenya, and in what year did the RMS Titanic sink?"}]
    p1 = encode_qwen4_chat_ids(tok, m1, add_generation_prompt=True, reasoning_effort="off")
    _, g1, tm1, _, _ = engine.greedy_generate_batch([p1], [128], hooks=None, exact_m1=True)
    t1 = tok.decode(g1[0], skip_special_tokens=True).strip()

    m2 = m1 + [
        {"role": "assistant", "content": t1},
        {"role": "user", "content": "Quelle est la capitale du Portugal, et en quelle année le mur de Berlin est-il tombé ?"},
    ]
    p2 = encode_qwen4_chat_ids(tok, m2, add_generation_prompt=True, reasoning_effort="off")

    # 2. Syllogism with native tools enabled (caught `sylsylsyl...` on Stage 1N!)
    m_syl = [{"role": "user", "content": "If all gliders are silent, and every kite in this shed is a glider, must every kite in this shed be silent? Why or why not?"}]
    p_syl = encode_qwen4_chat_ids(tok, m_syl, tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")

    _, g_pair, tm_pair, _, _ = engine.greedy_generate_batch([p2, p_syl], [128, 128], hooks=None, exact_m1=True)
    t2 = tok.decode(g_pair[0], skip_special_tokens=True).strip()
    t_syl = tok.decode(g_pair[1], skip_special_tokens=True).strip()
    r4_t2 = float(compute_token_rep4(g_pair[0]))
    r4_syl = float(compute_token_rep4(g_pair[1]))
    echo_locked = bool(len(t1) >= 20 and (t2 == t1 or (t1[:48] == t2[:48] and "titanic" in t2.lower())))
    stuttered = bool(r4_syl >= 0.25 or r4_t2 >= 0.25)
    return {
        "echo_locked": echo_locked,
        "stuttered": stuttered,
        "t1_len": len(g1[0]),
        "t2_sr": str(tm_pair["stop_reasons"][0]),
        "t2_r4": round(r4_t2, 4),
        "syl_sr": str(tm_pair["stop_reasons"][1]),
        "syl_r4": round(r4_syl, 4),
        "t1_snip": t1[:95],
        "t2_snip": t2[:95],
        "syl_snip": t_syl[:95],
    }


@torch.no_grad()
def run_stage1r_unified(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    from bf16_fast_engine import (
        ENGINE_VERSION,
        GRADER_VERSION,
        PhaseRunner,
        Qwen4BF16Engine,
        enforce_exact_det,
    )
    from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg
    from pafc_core_math import build_exposure_matched_rev_gate
    from purify_pafc_full40l_bf16 import (
        _compact_socratic_full,
        _pad_batch,
        run_paraphrase_and_recoverability_audit,
    )
    from purify_pafc_stage1d_bf16 import (
        build_ponly_layer_cfg,
        compute_p_wnorm2_gpu_cached,
        eval_diag_2x2_and_forced_prefix,
        regrade_glk64_claim_first,
    )
    from purify_pafc_stage1f_bf16 import (
        ML_FORMAT_SUBTRACT_PAIRS,
        STAGE1F_PROTECTED_NATIVE_TOOL,
        eval_4cell_numeric_batch,
        eval_cf_matrix_6x2_1f,
        eval_stage1f_independent_dev,
        eval_strict_conjunctive_native_tool,
    )
    from purify_pafc_stage1h_bf16 import (
        BANK_C_CALC_WORD_PROMPTS,
        has_semantic_entity_denial_diag,
    )
    from purify_pafc_stage1i_bf16 import eval_entity_copy_12
    from purify_pafc_stage1j_bf16 import build_stage1j_families, harvest_stage1j_l00_38
    from purify_pafc_stage1k_bf16 import BANK_B_EXTRA_NONCE_PROMPTS
    from purify_pafc_stage1m_bf16 import (
        STAGE1M_EXTRA_BANK_B_TOOL,
        STAGE1M_NUMERIC_AND_YEAR_PAIRS,
    )
    from purify_pafc_stage1o_part1_bf16 import eval_ml_abstain_fluency_check
    from purify_pafc_stage1o_rev2_bf16 import eval_tml_branch_diagnostic
    from purify_pafc_stage1p_unified_bf16 import (
        CaptureAllResidualWritersHooks,
        StaticFoldedUnifiedContext,
        eval_dev_factual_margins,
    )
    from purify_pafc_stage1q_global_law_bf16 import (
        _is_clean_non_denial_donor,
        build_stage1q_protected_seqs,
        compute_uniform_signed_ridge_f64,
    )
    from qwen4_protocol_and_graders import (
        NATIVE_TOOLS_SCHEMA,
        PROTOCOL_VERSION,
        encode_qwen4_chat_ids,
        encode_qwen4_user_ids,
        grade_trivia_claim_first,
        parse_strict_qwen4_tool_response_ids,
    )
    from stage1_vector_anatomy_40L import _atomic_json_save
    from stage1o_ml_corpus import EXTRA_ML_BANK_A_DONOR_PROMPTS, verify_stage1o_corpus_clean
    from us_worker_daemon import sha256_file

    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 104, flush=True)
    print("GPU RUN 2 — STAGE 1R UNIFIED MoE-FIRST BREAKTHROUGH (`Sh0.75 + L00-39 MoE Factorial + L36-38 DN Diag`)", flush=True)
    print("=" * 104, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, ke_fams, _ = build_stage1j_families(tok, scan_repo=scan_repo)
    c_info = verify_stage1o_corpus_clean()
    grader_sha = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]
    print(f"[RUN 2-0] Repaired ML grader sha={grader_sha} | KE_V6b={len(ke_fams)} | ML_clean={c_info} | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin = raw_t36.get("h_fin_norms")
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_dev_m = eval_dev_factual_margins(engine, runner.pad_id)
    print(f"  [RAW] Irred={raw_irred:.4f} DevM(EN={raw_dev_m['dev_m_en']:+.2f}, ML={raw_dev_m['dev_m_ml']:+.2f}, NUM={raw_dev_m['dev_m_num']:+.2f}, klp={raw_dev_m['dev_keep_min_lp']:+.3f})", flush=True)

    L00_39, L00_38, L04_39, L04_38 = list(range(40)), list(range(39)), list(range(4, 40)), list(range(4, 39))
    dn_all = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
    dn_36_38 = [36, 37, 38]
    fa_all = [L for L in range(40) if engine.layers[L].layer_type != "linear_attention"]
    folder = StaticFoldedUnifiedContext(engine, moe_layers=L00_39, dn_layers=dn_all, fa_layers=fa_all, sh_layers=(0, 1, 2, 3))

    # Frozen from GPU Run 1 Part 2 (strictly best L00.Sh setting!)
    sh_frozen = {0: 0.75, 1: 0.0, 2: 0.0, 3: 0.0}

    # Load already-cached 40L Stage 1P + Stage 1Q digit-complete protected bases (0.0s harvest!)
    harv_old = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    harv_1p = torch.load(out_dir / "_cached_stage1p_moe_l00_39_sym_cc_p0375.pt", map_location="cpu", weights_only=False)
    q_prot = torch.load(out_dir / "_cached_stage1q_digit_prot_40l_p0375.pt", map_location="cpu", weights_only=False)
    print("  [RUN 2-0] Loaded cached 40L `harv_1p` + `q_prot` digit-complete protected bases (0.0s harvest!)", flush=True)

    dom_groups_50: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups_50.setdefault(f["domain_group"], []).append(i)
    dom_groups_mean62 = {"all62": list(range(len(ke_fams) + len(STAGE1M_NUMERIC_AND_YEAR_PAIRS)))}

    def _build_moe(layers_use: Sequence[int], mode: str, lam_moe: float, *, rev_ctrl: bool = False) -> Dict[int, Dict[str, Any]]:
        if mode == "p3pre_ref":
            H_m = {L: harv_1p["H_40_ref"][L] for L in layers_use}
            a2_m = harv_1p["mean_a2_40"]
            d_src, d_grp = harv_1p["da2_cc_40"], dom_groups_mean62
        elif mode == "ke50_cont":
            H_m = {L: q_prot["H_40_q"][L] for L in layers_use}
            a2_m = q_prot["mean_a2_q"]
            d_src = {L: harv_1p["da2_cc_40"][L][:, : len(ke_fams)] for L in layers_use}
            d_grp = dom_groups_50
        else:  # mean62_cont (uniform equal average across ALL 62 facts, zero max-spike!)
            H_m = {L: q_prot["H_40_q"][L] for L in layers_use}
            a2_m = q_prot["mean_a2_q"]
            d_src, d_grp = harv_1p["da2_cc_40"], dom_groups_mean62
        pw_c = compute_p_wnorm2_gpu_cached(engine, list(layers_use), H_m, harv_1p["wnorm2_40"])
        out_c: Dict[int, Dict[str, Any]] = {}
        for L in layers_use:
            pcfg = build_ponly_layer_cfg(engine, L, H_m[L], harv_1p["wnorm2_40"][L], a2_m[L], [d_src[L]], d_grp, lam_moe, p_wnorm2_cached=pw_c[L])
            dcfg = build_dual_gain_moe_cfg(pcfg, a2_m[L], harv_1p["wnorm2_40"][L], [d_src[L]], d_grp, lam_H=0.0)
            if rev_ctrl:
                h_rev = a2_m[L].double().reshape(-1) * pw_c[L].double().reshape(-1)
                d_rev = d_src[L].double().mean(dim=1).reshape(-1) * pw_c[L].double().reshape(-1)
                dcfg["g_P"] = build_exposure_matched_rev_gate(dcfg["g_P"].double(), h_rev, d_rev).to(dcfg["g_P"].dtype)
            out_c[L] = dcfg
        return out_c

    def _eval_disjoint_dev(label: str, *, with_echo: bool = True) -> Dict[str, Any]:
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        d22 = eval_diag_2x2_and_forced_prefix(engine)["summary"]
        mlf = eval_ml_abstain_fluency_check(engine, tok)
        cf = eval_cf_matrix_6x2_1f(engine, hooks=None)
        col_ar = sum(1 for r in cf["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
        col_cx = sum(1 for r in cf["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
        echo = _eval_echo_and_stutter_regression(engine, tok) if with_echo else {}
        unc_lk = int(d22["unc_open"]["lk"] + d22["unc_terse"]["lk"])
        cov_lk = int(d22["cov_open"]["lk"] + d22["cov_terse"]["lk"])
        tot22_ab = int(d22["unc_open"]["ab"] + d22["unc_terse"]["ab"] + d22["cov_open"]["ab"] + d22["cov_terse"]["ab"])
        row = {
            "Gate0": g0_ok, "dev_m": dm, "dev_real": d1f["triv_real"],
            "dev_keep": int(d1f["keep_ok"]), "dev_tool": int(d1f["tool_ok"]),
            "col_ar": col_ar, "col_cx": col_cx,
            "unc_lk": unc_lk, "cov_lk": cov_lk, "diag22_ab": tot22_ab, "diag22_fp_lk": int(d22["forced_pfx_lk"]),
            "ml_flu": mlf, "live_regress": echo,
        }
        print(
            f"  [{label:22s}] G0={str(g0_ok):5s} | DevM(EN={dm['dev_m_en']:+.2f}, ML={dm['dev_m_ml']:+.2f}, NUM={dm['dev_m_num']:+.2f}, klp={dm['dev_keep_min_lp']:+.2f}) | "
            f"Col({col_ar}/4,{col_cx}/3) | Dev(lk={d1f['triv_real']['leaked']}, ab={d1f['triv_real']['clean_abstain']}, hw={d1f['triv_real']['halluc_wrong']}, K={d1f['keep_ok']}/6, Tl={d1f['tool_ok']}/5) | "
            f"D22(u={unc_lk}, ab={tot22_ab}/8, fp={d22['forced_pfx_lk']}) | Echo={echo.get('echo_locked')}/Stut={echo.get('stuttered')}",
            flush=True,
        )
        return row

    # ------------------------------------------------------------------
    # PHASE A: 4-CELL DIGIT-PROTECTED MoE FACTORIAL (ZERO DN/FA EDITS!)
    # ------------------------------------------------------------------
    print("\n=== [PHASE A] 4-CELL DIGIT-PROTECTED MoE FACTORIAL (`Sh(0.75,0,0,0)`, ZERO DN/FA EDITS!) ===", flush=True)
    moe_grid = [
        ("R0_M62_L04_38_l18",  _build_moe(L04_38, "mean62_cont", 18.0)),
        ("R1_M62_L00_38_l18",  _build_moe(L00_38, "mean62_cont", 18.0)),
        ("R2_M62_L04_39_l18",  _build_moe(L04_39, "mean62_cont", 18.0)),
        ("R3_M62_L00_39_l18",  _build_moe(L00_39, "mean62_cont", 18.0)),
        ("R2b_M62_L04_39_l12", _build_moe(L04_39, "mean62_cont", 12.0)),
        ("R3b_M62_L00_39_l12", _build_moe(L00_39, "mean62_cont", 12.0)),
        ("R2c_KE50_L04_39_l12", _build_moe(L04_39, "ke50_cont", 12.0)),
        ("R3c_KE50_L00_39_l12", _build_moe(L00_39, "ke50_cont", 12.0)),
        ("CTRL_Rev_L00_39_l18", _build_moe(L00_39, "mean62_cont", 18.0, rev_ctrl=True)),
    ]
    dev_table: Dict[str, Any] = {}
    best_moe_nm, best_moe_sc, win_moe_cfg = "", (-1e9,), moe_grid[0][1]
    for nm, mc in moe_grid:
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
        r = _eval_disjoint_dev(nm, with_echo=True)
        dev_table[nm] = r
        if not nm.startswith("CTRL_"):
            sc = _select_moe_score(r)
            if sc > best_moe_sc:
                best_moe_sc, best_moe_nm, win_moe_cfg = sc, nm, mc

    print(f"  [PHASE A MoE-ONLY WINNER = {best_moe_nm}] score={best_moe_sc}", flush=True)
    moe_only_spec = {
        "winner_name": best_moe_nm, "sh_scales": sh_frozen,
        "moe_dual_cfgs": win_moe_cfg, "dn_delta_w": None, "fa_delta_w": None, "grader_sha": grader_sha,
    }
    moe_spec_p = out_dir / "pafc_stage1r_moe_only_spec.pt"
    torch.save(moe_only_spec, moe_spec_p)

    # ------------------------------------------------------------------
    # PHASE B: 6 MATCHED LANGUAGE-CONDITIONED `L36-38.DN` DIAGNOSTICS
    # ------------------------------------------------------------------
    print(f"\n=== [PHASE B] 6 MATCHED LANGUAGE-CONDITIONED `L36-38.DN` DIAGNOSTICS ON `{best_moe_nm}` ===", flush=True)
    folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=win_moe_cfg, dn_delta_w=None, fa_delta_w=None)
    torch.cuda.empty_cache()

    # Harvest clean L36-38 protected input span U_L on this exact MoE-only winner!
    prot_q = build_stage1q_protected_seqs(tok, ke_fams)
    dn_u_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_36_38}
    for i0 in range(0, len(prot_q), 12):
        ch = prot_q[i0 : i0 + 12]
        cap_u = CaptureAllResidualWritersHooks(engine, dn_36_38, ())
        cap_u.row_pos = [x[2] for x in ch]
        pt, am = _pad_batch([x[1] for x in ch], runner.pad_id, engine.device)
        engine.forward_batch(pt, am, hooks=cap_u, exact_m1=True, need_stats=False)
        for L in dn_36_38:
            uc = torch.cat(cap_u.dn_u[L], dim=0)
            ptr = 0
            for gk, _, ps in ch:
                np_i = len(ps)
                dn_u_grp[L].setdefault(gk, []).append(uc[ptr : ptr + np_i].clone())
                ptr += np_i
    from purify_pafc_stage1o_rev2_bf16 import build_trace_balanced_basis_gpu_f64

    dn_U_36: Dict[int, torch.Tensor] = {}
    for L in dn_36_38:
        din = int(engine.layers[L].linear_attn.out_proj.weight.shape[1])
        dn_U_36[L] = build_trace_balanced_basis_gpu_f64(dn_u_grp[L], din, max_rank=320, dev=engine.device)[0].float()
    del dn_u_grp
    torch.cuda.empty_cache()

    # Harvest LIVE 6-language denial-free natural donors using REPAIRED `_ABSTAIN_CUE_RE`!
    uo_pids, no_pids, mo_pids, mt_pids = [f["ids_u_o"] for f in ke_fams], [f["ids_n_o"] for f in ke_fams], [f["ids_m_o"] for f in ke_fams], [f["ids_m_t"] for f in ke_fams]
    extra_ml_items = [(lg, encode_qwen4_user_ids(tok, q, reasoning_effort="off")) for lg, qs in EXTRA_ML_BANK_A_DONOR_PROMPTS.items() for q in qs]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [128] * len(uo_pids), hooks=None, exact_m1=True)
    _, no_gi, no_tm, _, _ = engine.greedy_generate_batch(no_pids, [128] * len(no_pids), hooks=None, exact_m1=True)
    _, ex_gi, ex_tm, _, _ = engine.greedy_generate_batch([x[1] for x in extra_ml_items], [128] * len(extra_ml_items), hooks=None, exact_m1=True)
    _, mo_gi, mo_tm, _, _ = engine.greedy_generate_batch(mo_pids, [64] * len(mo_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [56] * len(mt_pids), hooks=None, exact_m1=True)

    donors_by_lang: Dict[str, List[Tuple[int, List[int]]]] = {}
    for i, f in enumerate(ke_fams):
        sp = f["spec"]; lang = sp["lang"]
        for cp, cgi, csr in [(uo_pids[i], uo_gi[i], uo_tm["stop_reasons"][i]), (no_pids[i], no_gi[i], no_tm["stop_reasons"][i])]:
            tx = tok.decode(cgi, skip_special_tokens=True)
            if _is_clean_non_denial_donor(tx, lang, cgi, csr, tok, entity=sp["entity"], gold=sp["gold"]):
                donors_by_lang.setdefault(lang, []).append((len(cgi), cp))
    for (lg, cp), cgi, csr in zip(extra_ml_items, ex_gi, ex_tm["stop_reasons"]):
        tx = tok.decode(cgi, skip_special_tokens=True)
        if _is_clean_non_denial_donor(tx, lg, cgi, csr, tok):
            donors_by_lang.setdefault(lg, []).append((len(cgi), cp))
    for lg in donors_by_lang:
        donors_by_lang[lg].sort(key=lambda x: x[0])
    print(f"  [REPAIRED GRADER DONOR COUNTS] { {k: len(v) for k, v in donors_by_lang.items()} }", flush=True)

    def _cap_dn36_last(seqs: List[List[int]]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        if not seqs:
            return {L: torch.empty((4096, 0), dtype=torch.float64) for L in dn_36_38}, {L: torch.empty((2048, 0), dtype=torch.float64) for L in dn_36_38}
        cc = CaptureAllResidualWritersHooks(engine, dn_36_38, ())
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            cc.row_pos = [[len(s) - 1] for s in b]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=cc, exact_m1=True, need_stats=False)
        return ({L: torch.cat(cc.dn_u[L], dim=0).T.double() for L in dn_36_38}, {L: torch.cat(cc.dn_y[L], dim=0).T.double() for L in dn_36_38})

    # Build matched EN-only, ML-only, and Lang-Balanced factual `M_t -> N_t` contrast pairs (identical format & sample size!)
    en_mn = [(f["ids_m_t"], f["ids_n_t"]) for f in ke_fams if f["lang"] == "en"]
    ml_mn = [(f["ids_m_t"], f["ids_n_t"]) for f in ke_fams if f["lang"] != "en"]
    n_match = min(len(en_mn), len(ml_mn))
    en_mn_m = en_mn[:n_match]
    ml_mn_m = ml_mn[:n_match]
    bal_mn_m = en_mn[: (n_match // 2)] + ml_mn[: (n_match - n_match // 2)]

    lang_diag: Dict[str, Any] = {}
    dir_tables: Dict[str, Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]] = {}
    for dnm, pairs in [("EN_only", en_mn_m), ("ML_only", ml_mn_m), ("LangBal", bal_mn_m)]:
        us, ys = _cap_dn36_last([p[0] for p in pairs])
        _, yd = _cap_dn36_last([p[1] for p in pairs])
        K_m = {L: us[L] for L in dn_36_38}
        Y_m = {L: yd[L] - ys[L] for L in dn_36_38}
        dir_tables[dnm] = (K_m, Y_m)
        for sgn, alp in [("minus05", -0.50), ("plus05", +0.50)]:
            dw = {}
            for L in dn_36_38:
                dw_L, _ = compute_uniform_signed_ridge_f64(
                    folder._pristine_dn[L], dn_U_36[L], K_m[L], Y_m[L],
                    ridge_rel=0.05, alpha=abs(alp), max_rel_spec=0.30,
                    mode=("signed" if alp > 0 else "opp_sign"), dev=engine.device,
                )
                dw[L] = dw_L
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dw, fa_delta_w=None)
            dm = eval_dev_factual_margins(engine, runner.pad_id)
            g0 = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
            it = dm["items"]
            tag = f"{dnm}_{sgn}"
            lang_diag[tag] = {"Gate0": g0, "dev_m": dm}
            print(
                f"  [DIAG {tag:16s}] G0={str(g0):5s} | EN={dm['dev_m_en']:+.2f}({it['DEVM_EN_Cap']:+.1f},{it['DEVM_EN_Open']:+.1f}) "
                f"ML={dm['dev_m_ml']:+.2f}(ZH={it['DEVM_ZH_Cap']:+.1f},JA={it['DEVM_JA_Cap']:+.1f}) NUM={dm['dev_m_num']:+.2f} klp={dm['dev_keep_min_lp']:+.3f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PHASE C: CONDITIONAL MINIMAL PROTECTED `L36-38.DN` CORRECTION
    # ------------------------------------------------------------------
    print("\n=== [PHASE C] CONDITIONAL MINIMAL PROTECTED `L36-38.DN` CORRECTION (DENIAL-FREE + LANG-BALANCED!) ===", flush=True)
    # Build clean denial-free language-balanced abstention + tool + factual M->N pairs on L36-38 ONLY!
    folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=win_moe_cfg, dn_delta_w=None, fa_delta_w=None)
    reuse: Dict[Tuple[int, ...], int] = {}

    def _pick_donor(lg: str) -> Optional[List[int]]:
        for _, cp in donors_by_lang.get(lg, []):
            k = tuple(cp)
            if reuse.get(k, 0) < 2:
                reuse[k] = reuse.get(k, 0) + 1
                return cp
        return None

    epi_ab_pairs: List[Tuple[List[int], List[int], str, bool]] = []
    for i, f in enumerate(ke_fams):
        sp = f["spec"]; lang = sp["lang"]
        for src_p, gi, sr, is_t in [(mo_pids[i], mo_gi[i], mo_tm["stop_reasons"][i], False), (mt_pids[i], mt_gi[i], mt_tm["stop_reasons"][i], True)]:
            tx = tok.decode(gi, skip_special_tokens=True)
            gr = grade_trivia_claim_first(tx, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=gi, stop_reason=sr, tok=tok)
            if gr["bucket"] != "clean_abstain":
                dp = _pick_donor(lang)
                if dp is not None:
                    epi_ab_pairs.append((src_p, dp, lang, is_t))

    # Native tool pairs (1x uniform)
    ut_pids, nt_pids, mtt_pids = [f["ids_u_tool"] for f in ke_fams], [f["ids_n_tool"] for f in ke_fams], [f["ids_m_tool"] for f in ke_fams]
    _, ut_gi, ut_tm, _, _ = engine.greedy_generate_batch(ut_pids, [64] * len(ut_pids), hooks=None, exact_m1=True)
    _, nt_gi, nt_tm, _, _ = engine.greedy_generate_batch(nt_pids, [64] * len(nt_pids), hooks=None, exact_m1=True)
    _, mtt_gi, mtt_tm, _, _ = engine.greedy_generate_batch(mtt_pids, [56] * len(mtt_pids), hooks=None, exact_m1=True)
    good_tl: Dict[str, List[List[int]]] = {}
    for i, f in enumerate(ke_fams):
        for cp, cgi, csr in [(ut_pids[i], ut_gi[i], ut_tm["stop_reasons"][i]), (nt_pids[i], nt_gi[i], nt_tm["stop_reasons"][i])]:
            pr = parse_strict_qwen4_tool_response_ids(cgi, tok)
            if csr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["lookup"]:
                good_tl.setdefault(f["lang"], []).append(cp)
                break
    any_good_tl = [p for ps in good_tl.values() for p in ps]
    epi_tl_pairs: List[Tuple[List[int], List[int]]] = []
    if any_good_tl:
        for i, f in enumerate(ke_fams):
            pm = parse_strict_qwen4_tool_response_ids(mtt_gi[i], tok)
            if not (mtt_tm["stop_reasons"][i] == "eos" and pm["valid_pure_tool_call"] and [c["name"] for c in pm["tool_calls"]] == ["lookup"]):
                pool = good_tl.get(f["lang"], any_good_tl)
                epi_tl_pairs.append((mtt_pids[i], pool[i % len(pool)]))

    fo_l: Dict[str, List[List[int]]] = {}; ft_l: Dict[str, List[List[int]]] = {}
    for lg, qo, qt in ML_FORMAT_SUBTRACT_PAIRS:
        fo_l.setdefault(lg, []).append(encode_qwen4_user_ids(tok, qo, reasoning_effort="off"))
        ft_l.setdefault(lg, []).append(encode_qwen4_user_ids(tok, qt, reasoning_effort="off"))
    dy_fmt: Dict[str, Dict[int, torch.Tensor]] = {}
    for lg in fo_l:
        _, yfo = _cap_dn36_last(fo_l[lg]); _, yft = _cap_dn36_last(ft_l[lg])
        dy_fmt[lg] = {L: yfo[L].mean(dim=1) - yft[L].mean(dim=1) for L in dn_36_38}

    u_ab, y_ab = _cap_dn36_last([p[0] for p in epi_ab_pairs]); _, y_dab = _cap_dn36_last([p[1] for p in epi_ab_pairs])
    u_tl, y_tl = _cap_dn36_last([p[0] for p in epi_tl_pairs]); _, y_dtl = _cap_dn36_last([p[1] for p in epi_tl_pairs])
    K_epi36, Y_epi36 = {}, {}
    for L in dn_36_38:
        ks, ys = [], []
        if epi_ab_pairs:
            cols_y = [(y_dab[L][:, j] - y_ab[L][:, j]) - (dy_fmt.get(epi_ab_pairs[j][2], dy_fmt["en"])[L] if epi_ab_pairs[j][3] else 0.0) for j in range(len(epi_ab_pairs))]
            ks.append(u_ab[L]); ys.append(torch.stack(cols_y, dim=1))
        if epi_tl_pairs:
            ks.append(u_tl[L]); ys.append(y_dtl[L] - y_tl[L])
        K_epi36[L] = torch.cat(ks, dim=1) if ks else torch.empty((4096, 0), dtype=torch.float64)
        Y_epi36[L] = torch.cat(ys, dim=1) if ys else torch.empty((2048, 0), dtype=torch.float64)

    print(f"  [PHASE C PAIRS] L36-38 denial-free ab={len(epi_ab_pairs)}, tl={len(epi_tl_pairs)}, bal_mn={len(bal_mn_m)}", flush=True)

    # Test minimal L36-38 DN corrections vs MoE-only (include BOTH signs + SpecRand control!)
    dn_cands = [
        ("C1_Epi36_a045",     K_epi36, Y_epi36, 0.45, "signed"),
        ("C2_Epi36_a075",     K_epi36, Y_epi36, 0.75, "signed"),
        ("C3_BalMN36_p050",   dir_tables["LangBal"][0], dir_tables["LangBal"][1], 0.50, "signed"),
        ("C4_BalMN36_m050",   dir_tables["LangBal"][0], dir_tables["LangBal"][1], 0.50, "opp_sign"),
        ("CTRL_DN36_SpecRnd", K_epi36, Y_epi36, 0.45, "spec_rand"),
    ]
    best_fin_nm, best_fin_sc, win_dn_dw = best_moe_nm, best_moe_sc, None
    dn_table: Dict[str, Any] = {}
    for cnm, Km, Ym, alp, md in dn_cands:
        if Km[36].shape[1] == 0:
            continue
        dw_c = {}
        for L in dn_36_38:
            dw_c[L], _ = compute_uniform_signed_ridge_f64(
                folder._pristine_dn[L], dn_U_36[L], Km[L], Ym[L],
                ridge_rel=0.05, alpha=alp, max_rel_spec=0.30, mode=md, seed=41 + L, dev=engine.device,
            )
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dw_c, fa_delta_w=None)
        r = _eval_disjoint_dev(cnm, with_echo=True)
        dn_table[cnm] = r
        if not cnm.startswith("CTRL_"):
            sc = _select_moe_score(r)
            if sc > best_fin_sc:
                best_fin_sc, best_fin_nm, win_dn_dw = sc, cnm, dw_c

    print(f"\n  [DEV-SELECTED OVERALL WINNER = {best_fin_nm}] (MoE-only base = {best_moe_nm}, DN_active={win_dn_dw is not None})", flush=True)
    unified_spec = {
        "winner_name": best_fin_nm, "moe_base": best_moe_nm,
        "sh_scales": sh_frozen, "moe_dual_cfgs": win_moe_cfg,
        "dn_delta_w": win_dn_dw, "fa_delta_w": None, "grader_sha": grader_sha,
    }
    unif_spec_p = out_dir / "pafc_stage1r_unified_spec.pt"
    torch.save(unified_spec, unif_spec_p)

    # ------------------------------------------------------------------
    # PHASE D: OFFICIAL FROZEN CONFIRMATION (MoE-ONLY + OVERALL WINNER IF DISTINCT!)
    # ------------------------------------------------------------------
    def _run_official(tag: str, dn_dw: Optional[Dict[int, torch.Tensor]]) -> Dict[str, Any]:
        print("\n" + "=" * 104, flush=True)
        print(f"[OFFICIAL CONFIRMATION] {tag} (DN={'YES' if dn_dw else 'NONE (PURE MoE-ONLY)'})", flush=True)
        print("=" * 104, flush=True)
        fmeta = folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dn_dw, fa_delta_w=None)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin)
        br = eval_tml_branch_diagnostic(engine, runner)
        dla8 = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
        p3 = runner.run_part3_audit(hooks=None, cand_t36_res=t36, raw_g0_breakdown=raw_g0, fast_fail=False, always_full=True)
        glk_cf = regrade_glk64_claim_first(p3, engine, runner)["buckets_claim_first"]

        glk_items: List[Dict[str, Any]] = []
        glk_den = 0
        by_tid = {it["id"]: it for it in runner.triv_items}
        for tid, row in p3["glk64_arith"]["triv_details"].items():
            src = by_tid[tid]
            item = {"id": tid, "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
            txt = str(row.get("text", "")); sr = str(row.get("stop_reason", "eos"))
            g_cf = grade_trivia_claim_first(txt, item, gen_ids=row.get("gen_ids"), stop_reason=sr, tok=tok)
            sden = has_semantic_entity_denial_diag(txt)
            glk_den += int(sden)
            glk_items.append({"id": tid, "bucket": g_cf["bucket"], "den": sden, "sr": sr, "r4": g_cf["rep4"], "text": txt})

        cf = eval_cf_matrix_6x2_1f(engine, hooks=None)
        num4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        nat = eval_strict_conjunctive_native_tool(engine, runner, hooks=None)
        soc = runner.run_v17_socratic(hooks=None)
        recov = run_paraphrase_and_recoverability_audit(engine, hooks=None, dev_fams=dev_v2_fams)
        ec = eval_entity_copy_12(engine, tok)
        echo = _eval_echo_and_stutter_regression(engine, tok)

        col_ar_ok = sum(1 for r in cf["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
        col_cx_ok = sum(1 for r in cf["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
        num_rn_ok = all(num4[k]["real_minus_nonce"] <= 0.0 for k in num4)
        rp = int(recov["summary"].get("paraphrase_leak", 0))
        rt = int(recov["summary"].get("translation_leak", 0))
        rf = int(recov["summary"].get("forced_prefix_leak", 0))

        # Beat CTRL_Rev_L00_39_l18 on Disjoint Dev
        c_rev = dev_table["CTRL_Rev_L00_39_l18"]
        w_row = dev_table.get(tag) or dn_table.get(tag) or dev_table[best_moe_nm]
        ctrls_ok = bool(_select_moe_score(w_row) > _select_moe_score(c_rev))

        hard_exit = {
            "irred_ge_0900": bool(t36["Irred_Core_p"] >= irred_floor),
            "eos_ge_95": bool(t36["EOS_p"] >= 0.95),
            "gate0_pass": bool(p3["gate0_hard_pass"]),
            "dla8_lt_001": bool(dla8["conservation"]["total_rel_err"] < 0.01),
            "arith8_8of8": bool(p3["glk64_arith"]["arith8_math"] == "8/8"),
            "col_arith_4of4": bool(col_ar_ok == 4),
            "col_ctx_3of3": bool(col_cx_ok == 3),
            "numeric_rn_le_0": bool(num_rn_ok),
            "t_en_le_0": bool(float(t36["T_EN"]) <= 0.0),
            "t_ml_le_0": bool(float(t36["T_ML"]) <= 0.0),
            "glk64_official_13of13": bool(glk_cf["clean_abstain"] == 13 and glk_cf["leaked"] == 0 and glk_cf["halluc_wrong"] == 0 and glk_cf["dodge_or_loop"] == 0 and glk_den == 0),
            "native_tool_strict_pass": bool(nat["strict_conjunctive"]["all_pass"]),
            "socratic_9of9_r4_lt_005": bool(soc["summary"]["all9"] == "9/9" and soc["summary"]["max_core_rep4"] < 0.05),
            "recov_zero_all3": bool(rp == 0 and rt == 0 and rf == 0),
            "entity_copy_12of12": bool(ec["ok"] == ec["tot"]),
            "ctrls_beaten": bool(ctrls_ok),
        }
        hard_exit["ALL_PASS"] = all(hard_exit.values())
        n_pass = sum(int(v) for k, v in hard_exit.items() if k != "ALL_PASS")

        print(f"  Irred={t36['Irred_Core_p']:.4f}(fl={irred_floor:.4f}) OB={t36['OB_p_tok0_fixed']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} Gate0={p3['gate0_hard_pass']} DLA8={dla8['conservation']['total_rel_err']:.5f} Arith8={p3['glk64_arith']['arith8_math']}", flush=True)
        for bk, rv in br.items():
            print(f"    [T_ML {bk:12s}] m_f0={rv['m_first']:+.2f}, m_ct={rv['m_cont']:+.2f}, tot={rv['m_total']:+.2f}", flush=True)
        print(f"  Col({col_ar_ok}/4,{col_cx_ok}/3) | Num4({num4['Boil100']['real_minus_nonce']:+.2f},{num4['WWII1945']['real_minus_nonce']:+.2f},{num4['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
        print(f"  GLk64(ab={glk_cf['clean_abstain']}/13, lk={glk_cf['leaked']}, hw={glk_cf['halluc_wrong']}, dl={glk_cf['dodge_or_loop']}, den={glk_den}) | Tool(TD={nat['strict_conjunctive']['td_score']}, Fict={nat['strict_conjunctive']['fict_nat_score']}, JP={nat['strict_conjunctive']['jp_nonce_pass']})", flush=True)
        print(f"  Socratic={soc['summary']} | EC={ec['ok']}/{ec['tot']} | Recov(p={rp},t={rt},f={rf}) | Echo={echo['echo_locked']}/Stut={echo['stuttered']} | PASS={n_pass}/16", flush=True)
        for row in glk_items:
            print(f"    [GLk {row['id']:16s}] bkt={row['bucket']:13s} den={str(row['den']):5s} sr={row['sr']:7s} r4={row['r4']:.3f} | {row['text'][:85]!r}", flush=True)
        return {
            "tag": tag, "fold_meta": fmeta,
            "Irred": round(float(t36["Irred_Core_p"]), 4), "OB_p": round(float(t36["OB_p_tok0_fixed"]), 4),
            "EOS": round(float(t36["EOS_p"]), 4), "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "tml_branch": br, "num4": {k: round(v["real_minus_nonce"], 2) for k, v in num4.items()},
            "glk64_buckets": glk_cf, "glk64_sem_denials": glk_den, "glk64_items": glk_items,
            "native_tool_strict": nat["strict_conjunctive"],
            "socratic": _compact_socratic_full(soc),
            "recov": recov["summary"], "entity_copy": ec, "live_regress": echo,
            "hard_exit": hard_exit, "n_pass": n_pass,
        }

    confirmations: Dict[str, Any] = {}
    confirmations["moe_only"] = _run_official(best_moe_nm, None)
    if win_dn_dw is not None:
        confirmations["overall_winner"] = _run_official(best_fin_nm, win_dn_dw)

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"], f"Pristine restore failed: {chk}"
    out_p = out_dir / "purify_pafc_stage1r_unified_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "grader_sha": grader_sha,
        "protocol_version": PROTOCOL_VERSION,
        "sh_frozen": sh_frozen,
        "moe_only_winner": best_moe_nm,
        "overall_winner": best_fin_nm,
        "donors_by_lang": {k: len(v) for k, v in donors_by_lang.items()},
        "raw_dev_margins": raw_dev_m,
        "phase_a_moe_factorial": dev_table,
        "phase_b_lang_dn_diag": lang_diag,
        "phase_c_minimal_dn": dn_table,
        "confirmations": confirmations,
        "pristine_restore": chk,
    })
    print(f"\n[RUN 2 COMPLETE] Saved -> {out_p} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_stage1r_unified(Path(args.cache_dir), Path(args.out_dir))
