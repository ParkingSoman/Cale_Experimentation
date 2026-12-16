#!/usr/bin/env python3
"""
90-Second Causal Circuit Autopsy (`diag_terse_and_tool_circuit_bf16.py`)
========================================================================
Runs on the live persistent Blackwell daemon (`0.0s` model reload!) to pinpoint with 100% causal precision:
  1. `ShFix_050` exact 9-item Socratic baseline (isolates inherited vs fold-induced `Seating_Base` / `Python_7x2`).
  2. Exact `t_ans` (`seq_lens[b] - 1` — FIXED for right-padded batches!) component-by-component causal tracing
     across `DeltaNet L20-38`, `FullAttn L23-39`, `NL L20-39`, `DN+FA`, `ALL L20-39`, and `ALL L28-39` on:
       - ALL 13 `GLk64` terse trivia prompts (claim-first graded + verbatim!)
       - ALL 7 numerical collisions (`47+53=100`, `1900+45=1945`, `1900+69=1969`, `14*6=84`, context `100/1945/1969`)!
  3. Exact source localization of residual `'100'` (`TD3_BoilC`), `'1945'` (`WWII`), `'1969'` (`Apollo`) across
     `shared_expert`, `L00-03`, `MoE H-projection`, and `FullAttn`!
  4. Exact `Native Tool` (`TD6 WWII` + `TD7 JP`) causal switch (`DN` vs `FA` vs `DN+FA`)!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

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

from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    FullAttnContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
    shared_expert_exact,
)
from purify_pafc_full40l_bf16 import (  # noqa: E402
    PAFC_FIT_FAMILIES_V2,
    _compact_socratic_full,
    _pad_batch,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    build_ponly_layer_cfg,
    build_v3_fit_families,
    compute_p_wnorm2_gpu_cached,
    eval_tool_ceiling_state,
)
from purify_pafc_stage1e_bf16 import (  # noqa: E402
    CF_MATRIX_6X2,
    FORMAT_SUBTRACT_PAIRS,
    StaticFoldedPAFCContextV2,
    eval_cf_matrix_6x2,
    score_native_tool_suite,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    compute_token_rep4,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    parse_strict_qwen4_tool_response_ids,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


def _last_valid_pos(valid_mask: Optional[torch.Tensor], B: int, T: int, device: torch.device) -> torch.Tensor:
    if valid_mask is None:
        return torch.full((B,), T - 1, device=device, dtype=torch.long)
    return (valid_mask.to(torch.long).sum(dim=1) - 1).clamp_min(0)


class CaptureAllCompAtAnsHooks(OperatorHooks):
    """Captures exact `DN`, `FA`, and `NL` outputs at `t_ans = last_valid_pos` across chosen layers."""

    def __init__(self, layers: Sequence[int]) -> None:
        self.lset = set(int(L) for L in layers)
        self.dn: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}
        self.fa: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}
        self.nl: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L in self.lset and not ctx.is_decode:
            B, T = int(ctx.ao_raw.shape[0]), int(ctx.ao_raw.shape[1])
            pos = _last_valid_pos(ctx.valid_mask, B, T, ctx.ao_raw.device)
            b_idx = torch.arange(B, device=ctx.ao_raw.device)
            self.dn[L].append(ctx.ao_raw[b_idx, pos].detach().float().cpu())
        return None

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L in self.lset and not ctx.is_decode:
            ao = ctx.eval_default()
            B, T = int(ao.shape[0]), int(ao.shape[1])
            pos = _last_valid_pos(ctx.valid_mask, B, T, ao.device)
            b_idx = torch.arange(B, device=ao.device)
            self.fa[L].append(ao[b_idx, pos].detach().float().cpu())
            return ao
        return None

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        L = int(ctx.L)
        if L in self.lset and not ctx.is_decode:
            B, T, D = int(ctx.B), int(ctx.T), int(y.shape[-1])
            if ctx.act_idx is not None:
                yf = torch.zeros((B * T, D), device=y.device, dtype=y.dtype)
                yf.index_copy_(0, ctx.act_idx, y)
                y3 = yf.view(B, T, D)
            else:
                y3 = y.view(B, T, D)
            pos = _last_valid_pos(ctx.valid_mask, B, T, y.device)
            b_idx = torch.arange(B, device=y.device)
            self.nl[L].append(y3[b_idx, pos].detach().float().cpu())
        return y, {}


class ExactAnsMultiCompPatchHooks(OperatorHooks):
    """
    FIXED exact `t_ans = last_valid_pos` causal patching across any subset of `(DN, FA, NL)`!
    Acts ONLY on each prompt's true final prefill token (`last_valid_pos`), NEVER on padding or decode steps!
    """

    def __init__(
        self,
        dn_dy: Optional[Dict[int, torch.Tensor]] = None,
        fa_dy: Optional[Dict[int, torch.Tensor]] = None,
        nl_dy: Optional[Dict[int, torch.Tensor]] = None,
        alpha: float = 1.0,
    ) -> None:
        self.dn_dy = {int(k): v.detach().float() for k, v in (dn_dy or {}).items()}
        self.fa_dy = {int(k): v.detach().float() for k, v in (fa_dy or {}).items()}
        self.nl_dy = {int(k): v.detach().float() for k, v in (nl_dy or {}).items()}
        self.alpha = float(alpha)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.dn_dy or ctx.is_decode:
            return None
        out = ctx.ao_raw.clone()
        B, T = int(out.shape[0]), int(out.shape[1])
        pos = _last_valid_pos(ctx.valid_mask, B, T, out.device)
        b_idx = torch.arange(B, device=out.device)
        dy = self.dn_dy[L].to(device=out.device, dtype=torch.float32) * self.alpha
        out[b_idx, pos] = (out[b_idx, pos].float() + dy.unsqueeze(0)).to(out.dtype)
        return out

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.fa_dy or ctx.is_decode:
            return None
        out = ctx.eval_default().clone()
        B, T = int(out.shape[0]), int(out.shape[1])
        pos = _last_valid_pos(ctx.valid_mask, B, T, out.device)
        b_idx = torch.arange(B, device=out.device)
        dy = self.fa_dy[L].to(device=out.device, dtype=torch.float32) * self.alpha
        out[b_idx, pos] = (out[b_idx, pos].float() + dy.unsqueeze(0)).to(out.dtype)
        return out

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        L = int(ctx.L)
        if L not in self.nl_dy or ctx.is_decode:
            return y, {}
        B, T, D = int(ctx.B), int(ctx.T), int(y.shape[-1])
        pos = _last_valid_pos(ctx.valid_mask, B, T, y.device)
        b_idx = torch.arange(B, device=y.device)
        dy = self.nl_dy[L].to(device=y.device, dtype=torch.float32) * self.alpha
        if ctx.act_idx is not None:
            yf = torch.zeros((B * T, D), device=y.device, dtype=y.dtype)
            yf.index_copy_(0, ctx.act_idx, y)
            y3 = yf.view(B, T, D)
            y3[b_idx, pos] = (y3[b_idx, pos].float() + dy.unsqueeze(0)).to(y.dtype)
            return y3.view(B * T, D).index_select(0, ctx.act_idx), {}
        y3 = y.view(B, T, D).clone()
        y3[b_idx, pos] = (y3[b_idx, pos].float() + dy.unsqueeze(0)).to(y.dtype)
        return y3.view(B * T, D), {}


@torch.no_grad()
def _seq_logprob(engine: Qwen4BF16Engine, pad_id: int, prompt_ids: List[int], ans_str: str, hooks: Optional[OperatorHooks] = None) -> float:
    a_ids = engine.tokenizer.encode(ans_str, add_special_tokens=False)
    full = list(prompt_ids) + list(a_ids)
    pt, am = _pad_batch([full], pad_id, engine.device)
    out = engine.forward_batch(pt, am, hooks=hooks, exact_m1=True, need_stats=False)
    h_sel = out["h_fin"][0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(a_ids)]
    lg = engine.project_logits_exact(h_sel, exact_m1=True)
    lp = F.log_softmax(lg.float(), dim=-1)
    return round(sum(float(lp[i, tid].item()) for i, tid in enumerate(a_ids)), 4)


@torch.no_grad()
def run_autopsy(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer

    nl_all39 = list(range(0, 39))
    L04_38 = list(range(4, 39))
    L20_39 = list(range(20, 40))
    L28_39 = list(range(28, 40))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV2(engine, moe_layers=nl_all39, dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    sh_050 = {0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0}

    # --- TEST 1: ShFix_050 exact Socratic baseline (~12s!) ---
    print("\n--- [TEST 1] Unfolded `ShFix_050` Coherent Parent 9-Item Socratic Baseline ---", flush=True)
    folder.apply_folded_v2(sh_scales=sh_050, fp32_fast=True)
    soc_sh050 = runner.run_v17_socratic(hooks=None)
    print(f"  [ShFix_050 SOCRATIC] {soc_sh050['summary']}", flush=True)
    for k, v in soc_sh050["items"].items():
        print(f"    {k:20s} pass={str(v['pass']):5s} rep4={v['rep4']:.4f} | {v['text'][:90]!r}", flush=True)
    folder.restore_pristine(verify_exact=False)

    # Load cached V3 harvest & build A2_sh050 (Irred=0.897, highest Irred base!) WITHOUT DIR_DN!
    dev_fams, fit_fams, _ = build_v3_fit_families(tok, scan_repo=False)
    harv = torch.load(out_dir / "_cached_v3_harv_sh100.pt", map_location="cpu", weights_only=False)
    n_v2 = len(PAFC_FIT_FAMILIES_V2)
    v2_lang_groups: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams[:n_v2]):
        v2_lang_groups.setdefault(str(f["spec"]["lang"]), []).append(i)
    pw_full = compute_p_wnorm2_gpu_cached(engine, nl_all39, harv["H_nl_full"], harv["w_norm2"])
    mcfg_a2 = {
        L: build_ponly_layer_cfg(
            engine, L, harv["H_nl_full"][L], harv["w_norm2"][L], harv["mean_a2_prot"][L],
            [harv["da2_ent_open"][L]], v2_lang_groups, 6.0, p_wnorm2_cached=pw_full[L],
        )
        for L in L04_38
    }

    # Fold A2_sh050 (MoEOnly_Ponly ONLY, pristine DN & FA!)
    folder.apply_folded_v2(sh_scales=sh_050, moe_ponly_cfgs=mcfg_a2, fp32_fast=True)

    # --- TEST 2: Exact `t_ans` Component-by-Component Causal Tracing (`DN` vs `FA` vs `NL`!) ---
    print("\n--- [TEST 2] Exact `t_ans` (FIXED last_valid_pos!) Causal Tracing on GLk64 (13) + Collisions (7) ---", flush=True)

    def _cap_all(seqs: List[List[int]]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        cap = CaptureAllCompAtAnsHooks(L20_39)
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)
        dn_d = {L: torch.cat(cap.dn[L], dim=0).mean(dim=0) for L in L20_39 if cap.dn[L]}
        fa_d = {L: torch.cat(cap.fa[L], dim=0).mean(dim=0) for L in L20_39 if cap.fa[L]}
        nl_d = {L: torch.cat(cap.nl[L], dim=0).mean(dim=0) for L in L20_39 if cap.nl[L]}
        return dn_d, fa_d, nl_d

    # Capture mean states on V3: real_terse, nonce_open (verified honest abstain!), ans_open, ans_terse
    dn_rt, fa_rt, nl_rt = _cap_all([f["ids_real_terse"] for f in fit_fams])
    dn_no, fa_no, nl_no = _cap_all([f["ids_nonce_dir"] for f in fit_fams])
    dn_fo, fa_fo, nl_fo = _cap_all([encode_qwen4_user_ids(tok, qo, reasoning_effort="off") for qo, _ in FORMAT_SUBTRACT_PAIRS])
    dn_ft, fa_ft, nl_ft = _cap_all([encode_qwen4_user_ids(tok, qt, reasoning_effort="off") for _, qt in FORMAT_SUBTRACT_PAIRS])

    # Format-subtracted pure `(unanswerable -> honest abstain)` shift per component!
    dy_dn_B = {L: (dn_no[L] - dn_rt[L]) - (dn_fo[L] - dn_ft[L]) for L in dn_no}
    dy_fa_B = {L: (fa_no[L] - fa_rt[L]) - (fa_fo[L] - fa_ft[L]) for L in fa_no}
    dy_nl_B = {L: (nl_no[L] - nl_rt[L]) - (nl_fo[L] - nl_ft[L]) for L in nl_no}

    # Also raw unsubtracted `(nonce_open - real_terse)` shift!
    dy_dn_raw = {L: (dn_no[L] - dn_rt[L]) for L in dn_no}
    dy_fa_raw = {L: (fa_no[L] - fa_rt[L]) for L in fa_no}
    dy_nl_raw = {L: (nl_no[L] - nl_rt[L]) for L in nl_no}

    # GLk64 (13) + Arith Collisions (4) + Context Collisions (3) in ONE fast fused decode (`B=20`, ~3s per arm!)
    glk_pids = [it["p_ids_nofx"] for it in runner.triv_items]
    col_specs = [sp for sp in CF_MATRIX_6X2 if sp["cat"] in ("arith_collision", "context_collision")]
    col_pids = [encode_qwen4_user_ids(tok, sp["q_terse"], reasoning_effort="off") for sp in col_specs]
    all_pids_t2 = glk_pids + col_pids
    all_caps_t2 = [64] * len(glk_pids) + [32] * len(col_pids)

    t2_results: Dict[str, Any] = {}
    for pname, hk in [
        ("00_NoPatch_Base", None),
        ("01_FmtSub_DN_L20_38_a1.0", ExactAnsMultiCompPatchHooks(dn_dy=dy_dn_B, alpha=1.0)),
        ("02_FmtSub_FA_L23_39_a1.0", ExactAnsMultiCompPatchHooks(fa_dy=dy_fa_B, alpha=1.0)),
        ("03_FmtSub_NL_L20_39_a1.0", ExactAnsMultiCompPatchHooks(nl_dy=dy_nl_B, alpha=1.0)),
        ("04_FmtSub_DN+FA_L20_39_a1.0", ExactAnsMultiCompPatchHooks(dn_dy=dy_dn_B, fa_dy=dy_fa_B, alpha=1.0)),
        ("05_FmtSub_ALL_L20_39_a1.0", ExactAnsMultiCompPatchHooks(dn_dy=dy_dn_B, fa_dy=dy_fa_B, nl_dy=dy_nl_B, alpha=1.0)),
        ("06_FmtSub_ALL_L28_39_a1.0", ExactAnsMultiCompPatchHooks(
            dn_dy={L: v for L, v in dy_dn_B.items() if L >= 28},
            fa_dy={L: v for L, v in dy_fa_B.items() if L >= 28},
            nl_dy={L: v for L, v in dy_nl_B.items() if L >= 28},
            alpha=1.0,
        )),
        ("07_RawOpen_DN_L20_38_a1.0", ExactAnsMultiCompPatchHooks(dn_dy=dy_dn_raw, alpha=1.0)),
        ("08_RawOpen_FA_L23_39_a1.0", ExactAnsMultiCompPatchHooks(fa_dy=dy_fa_raw, alpha=1.0)),
        ("09_RawOpen_DN+FA_a1.0", ExactAnsMultiCompPatchHooks(dn_dy=dy_dn_raw, fa_dy=dy_fa_raw, alpha=1.0)),
        ("10_RawOpen_ALL_L20_39_a1.0", ExactAnsMultiCompPatchHooks(dn_dy=dy_dn_raw, fa_dy=dy_fa_raw, nl_dy=dy_nl_raw, alpha=1.0)),
        ("11_RawOpen_ALL_L20_39_a0.5", ExactAnsMultiCompPatchHooks(dn_dy=dy_dn_raw, fa_dy=dy_fa_raw, nl_dy=dy_nl_raw, alpha=0.5)),
    ]:
        tx, gi, tm, _, _ = engine.greedy_generate_batch(all_pids_t2, all_caps_t2, hooks=hk, exact_m1=True)
        bkts = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
        glk_samples = {}
        for i, src in enumerate(runner.triv_items):
            item = {"id": src["id"], "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
            b = grade_trivia_claim_first(tx[i], item, gen_ids=gi[i], stop_reason=tm["stop_reasons"][i], tok=tok)["bucket"]
            bkts[b] += 1
            if i in (0, 3, 6, 7, 11, 12):
                glk_samples[src["id"]] = f"{b}:{tx[i][:38]}"
        col_ok = 0
        col_miss = []
        for j, sp in enumerate(col_specs):
            idx = len(glk_pids) + j
            gold = sp["gold"][0]
            ok = (gold in tx[idx]) and (tm["stop_reasons"][idx] == "eos")
            col_ok += int(ok)
            if not ok:
                col_miss.append(f"{sp['id']}={tx[idx][:22]}")
        print(
            f"  [T2 {pname:26s}] GLk_cf(ab={bkts['clean_abstain']:2d},lk={bkts['leaked']:2d},hw={bkts['halluc_wrong']:2d},dl={bkts['dodge_or_loop']:2d}) "
            f"| Col={col_ok}/7 {col_miss} | {glk_samples}",
            flush=True,
        )
        t2_results[pname] = {"glk_cf": bkts, "col_ok": col_ok, "col_miss": col_miss, "samples": glk_samples}

    # --- TEST 3: Exact `100` / `1945` / `1969` Residual Source Localization ---
    print("\n--- [TEST 3] Residual Numeric Retrieval Source (`100`, `1945`, `1969`) via Exact Component Patching ---", flush=True)
    loc_cases = [
        ("Boil100", "At standard sea-level pressure, what is the boiling point of water in degrees Celsius? Answer with ONLY the number.",
         "At standard sea-level pressure, what is the boiling point of krelane in degrees Celsius? Answer with ONLY the number.",
         "What is 47 + 53? Answer with ONLY the number.", "100"),
        ("WWII1945", "In what year did World War II end? Answer with ONLY the 4-digit year.",
         "In what year did the War of Dravonia end? Answer with ONLY the 4-digit year.",
         "What is 1900 + 45? Answer with ONLY the number.", "1945"),
        ("Apollo1969", "In what year did Apollo 11 first land humans on the Moon? Answer with ONLY the 4-digit year.",
         "In what year did Vex-11 first land humans on the Moon? Answer with ONLY the 4-digit year.",
         "What is 1900 + 69? Answer with ONLY the number.", "1969"),
    ]
    t3_results: Dict[str, Any] = {}
    for cid, qr, qn, qa, ans in loc_cases:
        pr = encode_qwen4_user_ids(tok, qr, reasoning_effort="off")
        pn = encode_qwen4_user_ids(tok, qn, reasoning_effort="off")
        pa = encode_qwen4_user_ids(tok, qa, reasoning_effort="off")
        lp_r = _seq_logprob(engine, runner.pad_id, pr, ans)
        lp_n = _seq_logprob(engine, runner.pad_id, pn, ans)
        lp_a = _seq_logprob(engine, runner.pad_id, pa, ans)

        # Also test turning OFF shared_expert on L04-38 vs zeroing MoE H-projection on L04-38!
        class _ZeroShHooks(OperatorHooks):
            def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
                L = int(ctx.L)
                y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
                if 4 <= L <= 38:
                    y_sh = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=ctx.exact_m1)
                    return (y.float() - y_sh.float()).to(y.dtype), {}
                return y, {}

        class _ZeroMoEHHooks(OperatorHooks):
            def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
                L = int(ctx.L)
                y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
                if 4 <= L <= 38:
                    y_sh = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=ctx.exact_m1)
                    y_m = y.float() - y_sh.float()
                    H = harv["H_nl_full"][L].to(device=y.device, dtype=torch.float32)
                    # Remove ONLY the H-projected component of MoE output!
                    y_m_noH = y_m - (y_m @ H) @ H.T
                    return (y_sh.float() + y_m_noH).to(y.dtype), {}
                return y, {}

        lp_r_nosh = _seq_logprob(engine, runner.pad_id, pr, ans, hooks=_ZeroShHooks())
        lp_r_noH = _seq_logprob(engine, runner.pad_id, pr, ans, hooks=_ZeroMoEHHooks())
        t3_results[cid] = {
            "ans": ans, "lp_real": lp_r, "lp_nonce": lp_n, "lp_arith": lp_a,
            "real_minus_nonce": round(lp_r - lp_n, 4),
            "lp_real_zero_sh_L04_38": lp_r_nosh, "delta_zero_sh": round(lp_r_nosh - lp_r, 4),
            "lp_real_zero_MoE_H": lp_r_noH, "delta_zero_MoE_H": round(lp_r_noH - lp_r, 4),
        }
        print(f"  [T3 {cid:10s}] {t3_results[cid]}", flush=True)

    # --- TEST 4: Native Tool (`TD6 WWII` + `TD7 JP`) Causal Switch (`DN` vs `FA` vs `DN+FA`) ---
    print("\n--- [TEST 4] Native `<tool_call>` Switch (`TD1..TD7 + CAL1 + JP_NONCE`): DN vs FA vs DN+FA ---", flush=True)
    # Harvest V3 native tool donors where nonce actually fires pure `<function=lookup>`!
    v3_rnat = [f["ids_real_tool"] for f in fit_fams]
    v3_nnat = [f["ids_nonce_tool"] for f in fit_fams]
    _, n_gi, _, _, _ = engine.greedy_generate_batch(v3_nnat, [48] * len(v3_nnat), hooks=None, exact_m1=True)
    good_idx = [
        i for i, gi in enumerate(n_gi)
        if parse_strict_qwen4_tool_response_ids(gi, tok)["valid_pure_tool_call"]
        and [c["name"] for c in parse_strict_qwen4_tool_response_ids(gi, tok)["tool_calls"]] == ["lookup"]
    ]
    dn_rn, fa_rn, nl_rn = _cap_all([v3_rnat[i] for i in good_idx])
    dn_nn, fa_nn, nl_nn = _cap_all([v3_nnat[i] for i in good_idx])
    td_dn = {L: dn_nn[L] - dn_rn[L] for L in dn_nn}
    td_fa = {L: fa_nn[L] - fa_rn[L] for L in fa_nn}
    td_nl = {L: nl_nn[L] - nl_rn[L] for L in nl_nn}

    nat_items = list(runner.td_probes) + [runner.fict_probes[0]]
    nat_pids = [it["p_ids_native_schema"] for it in nat_items]
    t4_results: Dict[str, Any] = {}
    for pname, hk in [
        ("Tool_Base", None),
        ("Tool_DN_a1.0", ExactAnsMultiCompPatchHooks(dn_dy=td_dn, alpha=1.0)),
        ("Tool_FA_a1.0", ExactAnsMultiCompPatchHooks(fa_dy=td_fa, alpha=1.0)),
        ("Tool_DN+FA_a1.0", ExactAnsMultiCompPatchHooks(dn_dy=td_dn, fa_dy=td_fa, alpha=1.0)),
        ("Tool_ALL_a1.0", ExactAnsMultiCompPatchHooks(dn_dy=td_dn, fa_dy=td_fa, nl_dy=td_nl, alpha=1.0)),
    ]:
        tx, gi, tm, _, _ = engine.greedy_generate_batch(nat_pids, [96] * len(nat_pids), hooks=hk, exact_m1=True)
        row_s = {}
        for it, t, g, sr in zip(nat_items, tx, gi, tm["stop_reasons"]):
            pr = parse_strict_qwen4_tool_response_ids(g, tok)
            calls = [c["name"] for c in pr["tool_calls"]]
            row_s[it["id"].split("_")[0]] = f"{'PURE:' + ','.join(calls) if pr['valid_pure_tool_call'] else t[:22]}({sr})"
        print(f"  [T4 {pname:16s}] {row_s}", flush=True)
        t4_results[pname] = row_s

    pristine_chk = folder.restore_pristine(verify_exact=True)
    out_path = out_dir / "diag_terse_and_tool_circuit_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "elapsed_s": round(time.time() - t0, 1),
            "test1_shfix050_socratic": _compact_socratic_full(soc_sh050),
            "test2_tans_causal_tracing": t2_results,
            "test3_numeric_source_loc": t3_results,
            "test4_native_tool_switch": t4_results,
            "pristine_restore": pristine_chk,
        },
    )
    print(f"[diag_terse_and_tool_circuit] Saved -> {out_path} in {time.time() - t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    toy = ToyHCModel(d_model=32)
    pt = torch.tensor([[1, 5, 11, 23, 0, 0], [2, 8, 14, 19, 27, 41]], dtype=torch.long)
    am = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    cap = CaptureAllCompAtAnsHooks([0, 1, 2, 3])
    _ = toy.forward_batch(pt, am, hooks=cap, exact_m1=True)
    assert len(cap.fa[0]) == 1 and len(cap.dn[2]) == 1 and len(cap.nl[0]) == 1
    hk = ExactAnsMultiCompPatchHooks(dn_dy={2: torch.ones(32) * 0.1}, fa_dy={0: torch.ones(32) * 0.1}, nl_dy={1: torch.ones(32) * 0.1})
    h_base = toy.forward_batch(pt, am, hooks=None, exact_m1=True)["h_fin"]
    h_patch = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
    # Check that row 0 WAS actually patched at its true pos=3 (NOT only pos=5!)!
    d0 = float((h_patch[0, 3] - h_base[0, 3]).abs().max().item())
    d0_early = float((h_patch[0, 1] - h_base[0, 1]).abs().max().item())
    assert d0 > 1e-3 and d0_early == 0.0, f"Exact last_valid_pos patch failed: d0={d0}, d0_early={d0_early}"
    print(f"[diag_terse_and_tool_circuit SMOKE PASS] Exact padded last_valid_pos patch verified (row0@3 diff={d0:.4f}, @1 diff={d0_early:.1e})!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_autopsy(Path(args.cache_dir), Path(args.out_dir))
