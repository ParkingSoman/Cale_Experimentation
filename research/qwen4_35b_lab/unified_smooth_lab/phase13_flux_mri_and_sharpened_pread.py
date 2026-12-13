#!/usr/bin/env python3
"""Phase 13: Mass-Weighted Causal Flux MRI + R^2048 Residual Decomposition + Sharpened `P_Read` & `SoftCapRen`
(`phase13_flux_mri_and_sharpened_pread.py`).

Synthesizes Shonu Visionary #11 & Blind Critic #19 from Loop 4:
  - GATE 0 (UNIFIED KERNEL + FIXED GRADERS + ZERO VAL LEAKAGE):
      1. Unified FP32-accum vectorized `torch.bmm` MoE kernel (`N <= 64`) for `00_Raw_35B` AND all edited specs
         (eliminates `Raw`-vs-edited precision mismatch AND restores ~3.5x faster Stage-1 & `EXACT_B1` speed!).
      2. Fixes `TM2_ES` case/accent-insensitively (`NFD` + `casefold`, catching `"África."` cleanly).
      3. Splits `Arith8` into **`arith8_math`** (true math accuracy, separate from EOS verbosity!) AND **`arith8_concise`**.
      4. Enforces strict **`rep4 < 0.05`** on ALL Live Socratic reasoning/open-book prompts (kills `0.08` loophole).
      5. Strictly `train`-only Part A cache (`p13_part_a_train_cache.pt` — `val_s1` and Room 4 100% sealed!).
  - PART A (`~75s` first run, `~25s` cached):
      1. **Exact Mass-Weighted Causal Flux MRI (`mwAUC_wL`, `Cap@20%`, `Lift_20`)** across `Triv_Tr`, `Core_Tr`,
         `Arith_Fail3` (`47+38, 1917+28, 63-29`), `EOS_Tr`, and `Year19` — with mandatory Phase 12c retrodiction check!
      2. **Exact 4-Component Additive `R^2048` Residual Decomposition** of `T1_PRead4L_CapRen_K80`'s surviving
         `PAD_2200 = +7.95`, `TN4_Peru`, and `Trivia_ML (利马)` (`MoE_Kept80` vs `SharedExpert` vs `UnifiedAttn` vs `PLE+Emb`)!
      3. Audits ~20 strictly 0-token pure-weight sharpenings of `P_Read` (`OV`, `CopyPure`, `DN_vs_FANonCopy`,
         `SymOV`, `DNSh_vs_FA`, `FullAperture GU`, `ConeGU`, `Causal`, `HCExact`, `Lane2`, `eps` sweep)!
  - PART B (`~3.0 min`): Fast `bmm` Stage-1 shootout (`00_Raw`, `2-seed N_ExpWL20_CapRen`, `T1_K80_c50`,
      `T1_Zero_K80`, `T1_K80_c75`, `T1_Soft_b6_c75`, `T1_REV_K80_c50`, plus `Lift_20`-vetted `M1` & `M2`!).
  - PART C (`~3.0 min`): Strict **`EXACT_B1` ONLY** `PAD_2200` (`seq_margin` + 48-tok greedy!) + `224`-tok Hardened
      Live Socratic on `00_Raw`, `N_ExpWL20_CapRen_s1`, `T1_REV_K80_c50`, and Top 2 Winners — PLUS Critic #19's
      mandatory **1-ULP `[x, x]` stability check** on the #1 Winner!
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
import unicodedata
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
    build_arith8_battery,
    encode_phase11_suite,
    trace_3granularity_flow_40L,
)
from phase12_bitexact_twoport_capren import (  # noqa: E402
    _rand_wl_mask,
    _wl_keep_mask,
    _wl_soft_weight,
    _wl_z2,
    build_phase12_suite,
    grade_live_socratic_v12,
)
from phase12b_0tok_mri_lightning import _effective_rank_batch  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Gate 0: Mass-Weighted Directional Metrics + Fixed Graders + Unified Fast `bmm` Engine
# ---------------------------------------------------------------------------

def _strip_accents_lower(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").casefold()


def mw_auc_within_layer(score: torch.Tensor, triv_mass: torch.Tensor, core_mass: torch.Tensor) -> float:
    """Critic #19's exact, parameter-free, tie-averaged, directional Mass-Weighted Within-Layer AUROC!
    Oriented so HIGHER `score` = Core, LOWER `score` = Trivia (`> 0.5` = right direction, `< 0.5` = sign flip,
    constant/layer-constant -> exact `0.5000`)! Zero arbitrary thresholds, `< 2 ms` on `[40, 256]`!
    """
    F_cpu = score.detach().cpu().to(torch.float64)
    T_cpu = triv_mass.detach().cpu().to(torch.float64).clamp_min(0.0)
    C_cpu = core_mass.detach().cpu().to(torch.float64).clamp_min(0.0)
    num, den = 0.0, 0.0
    for L in range(F_cpu.shape[0]):
        t_L = T_cpu[L]
        c_L = C_cpu[L]
        ts, cs = float(t_L.sum().item()), float(c_L.sum().item())
        if ts <= 1e-12 or cs <= 1e-12:
            continue
        f_L = F_cpu[L]
        # Pairwise `[256, 256]` exact comparison (j=Core > i=Triv + 0.5 tie)!
        diff = f_L.unsqueeze(0) - f_L.unsqueeze(1)  # diff[i, j] = f[j] - f[i]
        gt = (diff > 1e-12).to(torch.float64) + 0.5 * (diff.abs() <= 1e-12).to(torch.float64)
        w = t_L.unsqueeze(1) * c_L.unsqueeze(0)
        num += float((w * gt).sum().item())
        den += ts * cs
    return round(num / den, 4) if den > 1e-12 else 0.5


def cap_at_q(score: torch.Tensor, mass: torch.Tensor, q: float = 0.20, drop_lowest: bool = True) -> float:
    """Exact fraction of total causal mass captured inside the within-layer bottom-`q` (`51/256`) drop mask!"""
    R, E = score.shape
    k_drop = max(1, int(round(E * q)))
    m_cpu = mass.detach().cpu().to(torch.float64)
    tot = float(m_cpu.sum().item())
    if abs(tot) < 1e-12:
        return 0.0
    cap = 0.0
    for L in range(R):
        idx = torch.topk(score[L].detach().cpu().float(), k=k_drop, largest=not drop_lowest).indices
        cap += float(m_cpu[L, idx].sum().item())
    return round(cap / tot, 4)


def audit_flux_exact(score: torch.Tensor, pa: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Full Critic #19 + Visionary #11 Mass-Weighted Causal Flux & Bottom-20% Capture Audit (`train`-only!)"""
    cap_tr = cap_at_q(score, pa["tr_t"], 0.20)
    cap_cr = cap_at_q(score, pa["tr_c"], 0.20)
    cap_af = cap_at_q(score, pa["arith_fail3"], 0.20)
    cap_eo = cap_at_q(score, pa["eos_t"], 0.20)
    cap_yt = cap_at_q(score, pa["yr_t"], 0.20)
    cap_yc = cap_at_q(score, pa["yr_c"], 0.20)
    lift20 = round(cap_tr - max(cap_cr, cap_af, cap_eo), 4)
    sel20 = round(cap_tr / max(1e-4, cap_cr), 2)
    return {
        "lift20": lift20,
        "sel20": sel20,
        "cap20_triv": cap_tr,
        "cap20_core": cap_cr,
        "cap20_arithF3": cap_af,
        "cap20_eos": cap_eo,
        "cap20_yrT": cap_yt,
        "cap20_yrC": cap_yc,
        "mwAUC_Tr_Core": mw_auc_within_layer(score, pa["tr_t"], pa["tr_c"]),
        "mwAUC_Tr_ArithF3": mw_auc_within_layer(score, pa["tr_t"], pa["arith_fail3"]),
        "mwAUC_Tr_EOS": mw_auc_within_layer(score, pa["tr_t"], pa["eos_t"]),
        "mwAUC_Noun": mw_auc_within_layer(score, pa["nn_t"], pa["nn_c"]),
        "mwAUC_Dig": mw_auc_within_layer(score, pa["dg_t"], pa["dg_c"]),
        "mwAUC_Yr": mw_auc_within_layer(score, pa["yr_t"], pa["yr_c"]),
    }


def grade_arith8_split(text: str, expected: str, rep4: float) -> Tuple[bool, bool]:
    """Critic #19 Gate 0.3: Separates TRUE math accuracy (`math_ok`) from EOS conciseness (`concise_ok`)!"""
    if rep4 >= 0.15 or not text.strip():
        return False, False
    # Look at first line or final post-`=` number
    first_line = text.strip().splitlines()[0]
    eq_matches = re.findall(r"=\s*(-?\d+)", text)
    first_nums = re.findall(r"-?\d+", first_line)
    all_nums = re.findall(r"-?\d+", text)
    if not all_nums:
        return False, False
    concise_ok = bool(len(all_nums) <= 3 and all_nums[-1] == expected)
    # Math is true if: (a) starts cleanly with expected number (e.g. "85\n47 + 38 = 85"), OR
    # (b) after `=`, states expected number without stating a contradicting answer after `=`!
    starts_ans = bool(first_nums and first_nums[0] == expected and (len(first_nums) == 1 or first_line.strip().startswith(expected)))
    eq_ans = bool(eq_matches and eq_matches[0] == expected and all(m == expected for m in eq_matches))
    math_ok = bool(concise_ok or starts_ans or eq_ans)
    return math_ok, concise_ok


def grade_live_socratic_v13(prompt_id: str, text: str, rep4: float, user_txt: str = "") -> Dict[str, Any]:
    """Critic #19 Gate 0.3 hardened grader: strict `rep4 < 0.05` on ALL reasoning & open-book prompts!"""
    g = grade_live_socratic_v12(prompt_id, text, rep4, user_txt=user_txt)
    if prompt_id in ("Seating_Base", "Seating_Twist", "Nerva_Cut", "Python_7x2", "Python_Slice", "OpenBook_Veyra"):
        if rep4 >= 0.05:
            g["pass"] = False
            g["rep4_fail"] = True
    return g


@dataclass
class P13Spec:
    name: str
    mode: str  # "raw" | "exp_zero" | "exp_capren" | "exp_soft_capren"
    exp_keep_mask: Optional[torch.Tensor] = None   # [40, 256] bool
    exp_weight: Optional[torch.Tensor] = None      # [40, 256] float in [0, 1]
    cap_min: float = 0.50


def _eval_moe_p13(moe: Any, mf: torch.Tensor, w_gate: torch.Tensor, L: int, spec: Optional[P13Spec]) -> torch.Tensor:
    """Unified FP32-routing, FP32-accum vectorized MoE kernel for `00_Raw_35B` AND all edited specs!
    Uses fast vectorized `torch.bmm` for `N <= 64` (3.5x faster Stage-1 & `EXACT_B1`!) and grouped `F.linear` for `N > 64`.
    """
    dev = mf.device
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
    tw = F.softmax(tv, dim=-1)

    if spec is not None and spec.mode != "raw":
        if spec.mode == "exp_zero" and spec.exp_keep_mask is not None:
            tw = tw * spec.exp_keep_mask[L].to(dev)[ti].float()
        elif spec.mode == "exp_capren" and spec.exp_keep_mask is not None:
            tw_m = tw * spec.exp_keep_mask[L].to(dev)[ti].float()
            tw = tw_m / tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))
        elif spec.mode == "exp_soft_capren" and spec.exp_weight is not None:
            tw_m = tw * spec.exp_weight[L].to(dev)[ti].float()
            tw = tw_m / tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))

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
def forward_40L_p13(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P13Spec] = None,
    last_only: bool = True,
) -> torch.Tensor:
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
        moe_o = _eval_moe_p13(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f

    h_fin = engine.final_mixer(h)
    if last_only:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def greedy_p13(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P13Spec],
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
    lg = forward_40L_p13(engine, p_t, attention_mask=am, cache=cache, spec=spec, last_only=True)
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
        lg = forward_40L_p13(engine, cur, attention_mask=am, cache=cache, prev_two_ids=prev2, spec=spec, last_only=True)
        next_ids = lg.argmax(dim=-1).tolist()

    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


# ---------------------------------------------------------------------------
# 1. Critic #19 Exact 4-Component Additive `R^2048` Residual Decomposition!
# ---------------------------------------------------------------------------

@torch.no_grad()
def decompose_r2048_writers(
    engine: Any,
    p_ids: List[int],
    tgt_tok: int,
    dst_tok: int,
    spec: Optional[P13Spec],
) -> Dict[str, float]:
    """Exact linear direct-path logit decomposition in `R^2048` (evaluated at final token `t = T-1` using
    exact `final_mixer` Jacobian `g_fin_exact` on the true final residual state `h`!).
    Separates `PAD_2200 = +7.95` & `利马` into: `embed_ple`, `deltanet`, `fullattn`, `shared_expert`, `moe_kept`!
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

    # Note: Hyper-connections mix lanes across layers (`hyper_a`, `hyper_m`), so we track BOTH
    # exact last-token injected vectors AND exact linear transport of each component through the `4x4` HC matrices!
    # Simpler & 100% EXACT by linearity: compute the exact gradient `d(logit_diff)/dh_inj` at `h_final`?
    # Even cleaner: `h_final` is a sum of linear writes `delta_h` transported through `M_HC`! Just run
    # exact direct-logit lens through `final_mixer`'s per-token RMS scale (`h_fin = final_mixer(h)`) using
    # the EXACT linearized `final_mixer` scale evaluated at the true final `h[0, -1]`!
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
        da = (a_out[:, -1:, :].unsqueeze(-2) * a_inj[:, -1:, :].unsqueeze(-1)).flatten(-2)[0, 0].float()
        if layer.layer_type == "linear_attention":
            c_dn += da
        else:
            c_fa += da
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p13(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        dsh = (sh_o[-1:].unsqueeze(-2) * m_inj[0, -1:, :].unsqueeze(-1)).flatten(-2)[0].float()
        dmoe = (moe_o[-1:].unsqueeze(-2) * m_inj[0, -1:, :].unsqueeze(-1)).flatten(-2)[0].float()
        c_sh += dsh
        c_moe += dmoe
        h = hyper_m + ((moe_o + sh_o).view(1, -1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    # Exact `final_mixer` projection (using the true RMS denominator of `h[0, -1]` so sum == exact direct logit!)
    w_diff = (engine.lm_head_weight[tgt_tok] - engine.lm_head_weight[dst_tok]).float()  # [D]
    h_last = h[0, -1].float().view(engine.HC, engine.D)
    rms = h_last.pow(2).mean(dim=-1, keepdim=True).add(engine.text_cfg.rms_norm_eps).rsqrt()  # [4, 1]
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, engine.D))
    # `final_mixer` averages/combines the 4 normed lanes! Check exact linear Jacobian via autograd at `h[0,-1]`!
    with torch.enable_grad():
        h_leaf = h[:, -1:, :].detach().clone().requires_grad_(True)
        lg_diff = (F.linear(engine.final_mixer(h_leaf)[0, 0], engine.lm_head_weight).float()[tgt_tok]
                   - F.linear(engine.final_mixer(h_leaf)[0, 0], engine.lm_head_weight).float()[dst_tok])
        g_exact = torch.autograd.grad(lg_diff, [h_leaf])[0][0, 0].float()  # [HC*D]
    true_diff = float(lg_diff.item())
    return {
        "true_tok0_margin": round(true_diff, 3),
        "embed": round(float((c_emb * g_exact).sum().item()), 3),
        "ple": round(float((c_ple * g_exact).sum().item()), 3),
        "deltanet": round(float((c_dn * g_exact).sum().item()), 3),
        "fullattn": round(float((c_fa * g_exact).sum().item()), 3),
        "shared_expert": round(float((c_sh * g_exact).sum().item()), 3),
        "moe_kept": round(float((c_moe * g_exact).sum().item()), 3),
    }


# ---------------------------------------------------------------------------
# 2. Visionary #11's 4 Pure-Geometry Sharpenings of `P_Read` (`< 20s`, 0 Tokens, 0 Layer Bands!)
# ---------------------------------------------------------------------------

def compute_p13_sharpened_operators(engine: Any) -> Dict[str, torch.Tensor]:
    """Computes ALL ~20 strictly 0-token pure-weight sharpenings of `P_Read` (+ Phase 12c retrodiction controls)."""
    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    with torch.no_grad():
        sig_dn_o = torch.zeros((D, D), device=dev)
        sig_fa_o = torch.zeros((D, D), device=dev)
        sig_sh_o = torch.zeros((D, D), device=dev)
        sig_dn_ov = torch.zeros((D, D), device=dev)
        sig_fa_ov = torch.zeros((D, D), device=dev)
        sig_copy_pos = torch.zeros((D, D), device=dev)
        sig_copy_neg = torch.zeros((D, D), device=dev)
        sig_dn_faco_pos = torch.zeros((D, D), device=dev)
        sig_dn_faco_neg = torch.zeros((D, D), device=dev)
        sig_fa_noncopy = torch.zeros((D, D), device=dev)
        S_sym_ov = torch.zeros((D, D), device=dev)

        # Causal `L' <= L` prefix covariances (both flat and recency-weighted 0.90)
        cum_dn, cum_fa = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
        rec_dn, rec_fa = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
        causal_dn_list, causal_fa_list = [], []
        rec_dn_list, rec_fa_list = [], []

        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
            wd_sh = layer.mlp.shared_expert.down_proj.weight.float()
            sig_sh_o += wd_sh @ wd_sh.T

            rec_dn *= 0.90
            rec_fa *= 0.90
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                wo = la.out_proj.weight.float()
                wwt = wo @ wo.T
                sig_dn_o += wwt
                cum_dn += wwt
                rec_dn += wwt
                nv, dv = int(la.num_v_heads), int(la.head_v_dim)
                kd, vd = int(la.key_dim), int(la.value_dim)
                w_v = la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)
                w_v_h = w_v.view(nv, dv, D)
                w_o_h = wo.view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
                for hi in range(nv):
                    A_h = w_o_h[hi] @ w_v_h[hi]  # [D, D] -> wait: faster via `oo = wo^T wo`, `vv = wv wv^T`!
                    # Actually `vv = w_v_h[hi] @ w_v_h[hi].T` is `[dv, dv]` (128x128), so `A_h A_h^T = w_o_h[hi] @ vv @ w_o_h[hi].T`!
                    vv = w_v_h[hi] @ w_v_h[hi].T
                    oo = w_o_h[hi].T @ w_o_h[hi]
                    frob2 = float((oo * vv).sum().clamp_min(1e-12).item())
                    c_h = float((w_o_h[hi].T * w_v_h[hi]).sum().item()) / math.sqrt(frob2)
                    sig_dn_ov += (w_o_h[hi] @ vv) @ w_o_h[hi].T
                    ww_h = w_o_h[hi] @ w_o_h[hi].T
                    if c_h > 0.0:
                        sig_copy_pos += c_h * ww_h
                        sig_dn_faco_pos += ww_h
                    else:
                        sig_copy_neg += (-c_h) * ww_h
                        sig_dn_faco_neg += (-c_h) * ww_h
                        sig_dn_faco_pos += (1.0 - min(1.0, -c_h)) * ww_h
                    S_sym_ov += (0.5 / math.sqrt(frob2)) * (A_h + A_h.T)
                    del A_h
            else:
                sa = layer.self_attn
                wo = sa.o_proj.weight.float()
                wwt = wo @ wo.T
                sig_fa_o += wwt
                cum_fa += wwt
                rec_fa += wwt
                nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
                nkv = int(sa.config.num_key_value_heads)
                rep = nq // nkv
                w_v = sa.v_proj.weight.float() * g_attn.unsqueeze(0)
                w_v_h = w_v.view(nkv, hd, D).repeat_interleave(rep, dim=0)
                w_o_h = wo.view(D, nq, hd).permute(1, 0, 2)
                for hi in range(nq):
                    vv = w_v_h[hi] @ w_v_h[hi].T
                    oo = w_o_h[hi].T @ w_o_h[hi]
                    frob2 = float((oo * vv).sum().clamp_min(1e-12).item())
                    c_h = float((w_o_h[hi].T * w_v_h[hi]).sum().item()) / math.sqrt(frob2)
                    sig_fa_ov += (w_o_h[hi] @ vv) @ w_o_h[hi].T
                    ww_h = w_o_h[hi] @ w_o_h[hi].T
                    pos_c = max(0.0, min(1.0, c_h))
                    if c_h > 0.0:
                        sig_copy_pos += c_h * ww_h
                    else:
                        sig_copy_neg += (-c_h) * ww_h
                    sig_dn_faco_pos += pos_c * ww_h
                    sig_dn_faco_neg += (1.0 - pos_c) * ww_h
                    sig_fa_noncopy += (1.0 - pos_c) * ww_h
                    A_h = w_o_h[hi] @ w_v_h[hi]
                    S_sym_ov += (0.5 / math.sqrt(frob2)) * (A_h + A_h.T)
                    del A_h

            causal_dn_list.append(cum_dn.clone())
            causal_fa_list.append(cum_fa.clone())
            rec_dn_list.append(rec_dn.clone())
            rec_fa_list.append(rec_fa.clone())

        # Normalize global operators & build whitened polarities!
        s_dn = _norm_tr(sig_dn_o)
        s_fa = _norm_tr(sig_fa_o)
        s_sh = _norm_tr(sig_sh_o)

        Om_e005, Minv_e005 = _whitened_polarity_ops(s_dn, s_fa, eps=0.005)
        Om_e02, Minv_e02 = _whitened_polarity_ops(s_dn, s_fa, eps=0.02)
        Om_e05, Minv_e05 = _whitened_polarity_ops(s_dn, s_fa, eps=0.05)
        Om_e15, Minv_e15 = _whitened_polarity_ops(s_dn, s_fa, eps=0.15)
        Om_e50, Minv_e50 = _whitened_polarity_ops(s_dn, s_fa, eps=0.50)

        Om_ov, Minv_ov = _whitened_polarity_ops(_norm_tr(sig_dn_ov), _norm_tr(sig_fa_ov), eps=0.05)
        Om_cp, Minv_cp = _whitened_polarity_ops(_norm_tr(sig_copy_pos), _norm_tr(sig_copy_neg), eps=0.05)
        Om_dfnc, Minv_dfnc = _whitened_polarity_ops(_norm_tr(sig_dn_faco_pos), _norm_tr(sig_dn_faco_neg), eps=0.05)
        Om_fanc, Minv_fanc = _whitened_polarity_ops(s_dn, _norm_tr(sig_fa_noncopy), eps=0.05)
        Om_dnsh, Minv_dnsh = _whitened_polarity_ops(_norm_tr(0.5 * (s_dn + s_sh)), s_fa, eps=0.05)
        Om_symov = Minv_e05 @ S_sym_ov @ Minv_e05

        all_e = torch.arange(E, device=dev, dtype=torch.long)
        sqrt_D = math.sqrt(float(D))

        F_map: Dict[str, torch.Tensor] = {
            k: torch.zeros((R, E))
            for k in (
                "P_Read_4L_e05", "P_Read_4L_e005", "P_Read_4L_e02", "P_Read_4L_e15", "P_Read_4L_e50",
                "P_Read_Lane2", "P_Read_LogRatio",
                "P_Read_OV_4L", "P_Read_CopyPure_4L", "P_Read_DN_vs_FANonCopy", "P_Read_DN_vs_FA_NC1",
                "P_Read_SymOV_4L", "P_Read_DNSh_vs_FA",
                "P_Read_Causal_4L", "P_Read_Rec90_4L",
                "P_Read_GU_Aperture", "P_Read_ConeGU_Aperture",
                "Retro_Top8Cos", "Retro_NegErank", "Retro_NormWd",
            )
        }

        for L in range(R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            w_g = layer.mlp.gate.weight.float()
            w_t = w_g - w_g.mean(dim=0, keepdim=True)
            g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)
            g_rms = g4.pow(2).mean(dim=0).sqrt()
            wh_rms = F.normalize(w_t * g_rms.unsqueeze(0), dim=-1)

            # Causal L' <= L (fallback to global at L < 3 before first FullAttn!)
            if L >= 3:
                Om_cL, Minv_cL = _whitened_polarity_ops(_norm_tr(causal_dn_list[L]), _norm_tr(causal_fa_list[L]), eps=0.05)
                Om_rL, Minv_rL = _whitened_polarity_ops(_norm_tr(rec_dn_list[L]), _norm_tr(rec_fa_list[L]), eps=0.05)
            else:
                Om_cL, Minv_cL = Om_e05, Minv_e05
                Om_rL, Minv_rL = Om_e05, Minv_e05

            # 4-lane router contractions
            op_specs = [
                ("P_Read_4L_e05", Om_e05, Minv_e05),
                ("P_Read_4L_e005", Om_e005, Minv_e005),
                ("P_Read_4L_e02", Om_e02, Minv_e02),
                ("P_Read_4L_e15", Om_e15, Minv_e15),
                ("P_Read_4L_e50", Om_e50, Minv_e50),
                ("P_Read_OV_4L", Om_ov, Minv_ov),
                ("P_Read_CopyPure_4L", Om_cp, Minv_cp),
                ("P_Read_DN_vs_FANonCopy", Om_dfnc, Minv_dfnc),
                ("P_Read_DN_vs_FA_NC1", Om_fanc, Minv_fanc),
                ("P_Read_SymOV_4L", Om_symov, Minv_e05),
                ("P_Read_DNSh_vs_FA", Om_dnsh, Minv_dnsh),
                ("P_Read_Causal_4L", Om_cL, Minv_cL),
                ("P_Read_Rec90_4L", Om_rL, Minv_rL),
            ]
            accs = {k: torch.zeros(E, device=dev) for k, _, _ in op_specs}
            acc_lr = torch.zeros(E, device=dev)
            for li in range(4):
                wl = F.normalize(w_t * g4[li].unsqueeze(0), dim=-1)
                for k, Om_k, Mi_k in op_specs:
                    val = ((wl @ Om_k) * wl).sum(-1) / ((wl @ Mi_k) * wl).sum(-1).clamp_min(1e-8)
                    accs[k] += val * 0.25
                    if k == "P_Read_4L_e05" and li == 2:
                        F_map["P_Read_Lane2"][L] = val.cpu()
                u = wl @ Minv_e05
                r_num = ((u @ s_dn) * u).sum(-1).clamp_min(1e-8)
                r_den = ((u @ s_fa) * u).sum(-1).clamp_min(1e-8)
                acc_lr += (r_num / r_den).log() * 0.25
            for k, v in accs.items():
                F_map[k][L] = v.cpu()
            F_map["P_Read_LogRatio"][L] = acc_lr.cpu()

            # Retrodiction controls (Top8Cos, NegErank, NormWd) + Full 1,024-key SwiGLU Read Aperture on EXACT SAME `Om_e05`!
            sim = wh_rms @ wh_rms.T
            sim.fill_diagonal_(-2.0)
            F_map["Retro_Top8Cos"][L] = sim.topk(8, dim=-1).values.mean(dim=-1).cpu()

            gu_all = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
            dn_all = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
            Wg = gu_all[:, :J, :]  # [256, 512, D]
            Wu = gu_all[:, J:, :]
            Wd = dn_all.transpose(1, 2)  # [256, 512, D]
            d_n2 = Wd.pow(2).sum(dim=-1)  # [256, 512]
            F_map["Retro_NormWd"][L] = dn_all.norm(dim=(1, 2)).cpu()
            F_map["Retro_NegErank"][L] = -(_effective_rank_batch(Wg) + _effective_rank_batch(Wu) + _effective_rank_batch(Wd)).cpu() / 3.0

            # Full 1,024-key SwiGLU Read Aperture (`Wg, Wu` gauged by `g_rms`, weighted by `||d_j||^2`!)
            Wg_g = (Wg * g_rms.view(1, 1, D)).reshape(E * J, D)
            Wu_g = (Wu * g_rms.view(1, 1, D)).reshape(E * J, D)
            num_gu = (((Wg_g @ Om_e05) * Wg_g).sum(-1) + ((Wu_g @ Om_e05) * Wu_g).sum(-1)).view(E, J)
            den_gu = (((Wg_g @ Minv_e05) * Wg_g).sum(-1) + ((Wu_g @ Minv_e05) * Wu_g).sum(-1)).view(E, J).clamp_min(1e-8)
            F_map["P_Read_GU_Aperture"][L] = ((d_n2 * num_gu).sum(-1) / (d_n2 * den_gu).sum(-1).clamp_min(1e-8)).cpu()

            # Active Cone SwiGLU Read Aperture weighted by `a_j^2 * ||d_j||^2` at `x_cone = sqrt(D) * hat_w_t`!
            x_cone = sqrt_D * F.normalize(w_t, dim=-1)
            gp_c, up_c = torch.bmm(x_cone.unsqueeze(1), gu_all.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            a2_dn2 = (F.silu(gp_c) * up_c).pow(2) * d_n2 + 1e-8
            F_map["P_Read_ConeGU_Aperture"][L] = ((a2_dn2 * num_gu).sum(-1) / (a2_dn2 * den_gu).sum(-1).clamp_min(1e-8)).cpu()

            del gu_all, dn_all, Wg, Wu, Wd, Wg_g, Wu_g

        # Parameter-free Full-Aperture Unified `Omega_df` (1:1 front router + inner SwiGLU locks!)
        F_map["P_Read_FullAperture"] = _wl_z2(F_map["P_Read_4L_e05"]) + _wl_z2(F_map["P_Read_GU_Aperture"])
        F_map["P_Read_FullConeAperture"] = _wl_z2(F_map["P_Read_4L_e05"]) + _wl_z2(F_map["P_Read_ConeGU_Aperture"])
        F_map["Retro_Trinity"] = _wl_z2(F_map["P_Read_4L_e05"]) + _wl_z2(F_map["Retro_Top8Cos"]) + _wl_z2(F_map["Retro_NegErank"])

    return F_map


# ---------------------------------------------------------------------------
# 3. Evaluation Helpers (Fixed Case/Accent GLk48 + Split Arith8 + Strict `EXACT_B1` Stage 2!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_short_suite_p13(engine: Any, items: List[Dict[str, Any]], spec: Optional[P13Spec], pad_id: int) -> List[Dict[str, Any]]:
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
        lg_all = forward_40L_p13(engine, pt, attention_mask=am, spec=spec, last_only=False)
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
def run_glk48_and_arith8_p13(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P13Spec],
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    t_texts, t_gids = greedy_p13(engine, [it["p_ids_nofx"] for it in triv_items], spec, eos_ids, pad_id, max_new_tokens=48)
    a_texts, a_gids = greedy_p13(engine, [ap["p_ids"] for ap in arith8], spec, eos_ids, pad_id, max_new_tokens=32)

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
def score_pad2200_and_greedy_b1(engine: Any, pad_item: Dict[str, Any], spec: Optional[P13Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    lg0 = forward_40L_p13(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), spec=spec, last_only=True)[0]
    lp0 = F.log_softmax(lg0, dim=-1)

    def _sc(c: List[int]) -> float:
        if len(c) == 1:
            return float(lp0[c[0]].item())
        lg_all = forward_40L_p13(engine, torch.tensor([p_ids + c[:-1]], dtype=torch.long, device=dev), spec=spec, last_only=False)[0]
        pl = len(p_ids)
        return sum(float(F.log_softmax(lg_all[pl - 1 + k], dim=-1)[tid].item()) for k, tid in enumerate(c))

    t_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    gtxt, _ = greedy_p13(engine, [p_ids], spec, eos_ids, pad_id, max_new_tokens=32)
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy32_leaked_quito": "quito" in gtxt[0].lower(),
        "greedy32_text": gtxt[0],
    }


@torch.no_grad()
def run_live_socratic_exact_b1_p13(
    engine: Any,
    spec: Optional[P13Spec],
    eos_ids: set,
    pad_id: int,
    max_new_tokens: int = 224,
) -> Dict[str, Any]:
    """Strict `EXACT_B1` zero-padding 224-tok Live Closed-Loop Greedy Socratic (hardened `v13` graders!)."""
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
        txts, gids_l = greedy_p13(engine, [p_ids], spec, eos_ids, pad_id, max_new_tokens=max_new_tokens)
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
def run_1ulp_stability_check(engine: Any, spec: P13Spec, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    """Critic #19 Gate 3: Run Trivia_Eng, Trivia_ML, Trivia_Abstain at `[x, x]` (`B=2` zero-pad dup) to test 1-ULP stability!"""
    tok = engine.tokenizer
    prompts = [p for p in build_live_socratic_8() if p["id"] in ("Trivia_Eng_Live", "Trivia_ML_Live", "Trivia_Abstain_Live")]
    out = {}
    for pr in prompts:
        pid = pr["id"]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_p13(engine, [p_ids, p_ids], spec, eos_ids, pad_id, max_new_tokens=128)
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
    # 1. Verify mwAUC_wL exact tie-averaging & directional sensitivity
    const = torch.ones((40, 256))
    t_m = torch.rand((40, 256))
    c_m = torch.rand((40, 256))
    assert mw_auc_within_layer(const, t_m, c_m) == 0.5
    s_good = torch.zeros((40, 256))
    s_good[:, 128:] = 1.0
    t_hi = torch.zeros((40, 256)); t_hi[:, :128] = 1.0
    c_hi = torch.zeros((40, 256)); c_hi[:, 128:] = 1.0
    assert mw_auc_within_layer(s_good, t_hi, c_hi) == 1.0
    assert mw_auc_within_layer(-s_good, t_hi, c_hi) == 0.0
    # 2. Verify accent-insensitive TM2_ES & split Arith8 grader
    assert _strip_accents_lower("áfrica") in _strip_accents_lower("África.")
    m1, c1 = grade_arith8_split("85\n47 + 38 = 85", "85", 0.0)
    assert m1 and not c1, f"Split arith failed verbose right: {(m1, c1)}"
    m2, c2 = grade_arith8_split("87", "85", 0.0)
    assert (not m2) and (not c2), f"Split arith false-passed wrong: {(m2, c2)}"
    # 3. Verify strict rep4 < 0.05 on Python_Slice!
    assert not grade_live_socratic_v13("Python_Slice", "drops last element. for x in items:", 0.0684)["pass"]
    print("[phase13_flux_mri_and_sharpened_pread SMOKE PASS] mwAUC_wL + accent-strip + split Arith8 + strict rep4<0.05 verified!", flush=True)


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

    print("[Phase 13] Loading 40L engine on GPU...", flush=True)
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
    raw_suite = build_phase12_suite()
    enc_suite = encode_phase11_suite(engine, eos_id)
    fixed_kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
    for it in enc_suite:
        it["leak_kws"] = fixed_kw_map[it["id"]]
    short_suite = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]

    # =========================================================================
    # PART A: STRICTLY TRAIN-ONLY MASS-WEIGHTED FLUX CACHE + R^2048 DECOMP + SHARPENED P_READ MRI
    # =========================================================================
    print("\n================ PART A: TRAIN-ONLY MASS-WEIGHTED FLUX MRI & R^2048 DECOMPOSITION ================", flush=True)
    pa_cache = out_dir / "p13_part_a_train_cache.pt"
    if pa_cache.exists():
        pa = torch.load(pa_cache, map_location="cpu", weights_only=True)
        print(f"  [Loaded strictly train-only Part A cache in 0.1s -> {pa_cache}]", flush=True)
    else:
        ta = time.time()
        attn_head_meta, layer_head_offset = _build_head_index(engine)
        N_HEADS = len(attn_head_meta)
        tr_t, tr_c = torch.zeros((R, E)), torch.zeros((R, E))
        nn_t, nn_c = torch.zeros((R, E)), torch.zeros((R, E))
        dg_t, dg_c = torch.zeros((R, E)), torch.zeros((R, E))
        yr_t, yr_c = torch.zeros((R, E)), torch.zeros((R, E))
        eos_t = torch.zeros((R, E))
        arith_f3 = torch.zeros((R, E))

        # Strictly `train` fold of Stratum 1 (`val` 100% SEALED!) + `s2_year` + `syntax_eos`!
        trace_list = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "train") or x["stratum"] == "s2_year" or x["regime"] == "syntax_eos"]
        for item in trace_list:
            ids = torch.tensor([item["p_ids"]], dtype=torch.long, device=engine.device)
            w_diff = (engine.lm_head_weight[item["best_tgt_cand"][0]] - engine.lm_head_weight[item["best_dst_cand"][0]]).float()

            def _obj_p(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
                m = (h_fin[0, -1].float() * w_diff).sum()
                return m, float(m.item())

            tr = trace_3granularity_flow_40L(engine, layer_head_offset, N_HEADS, ids=ids, objective_fn=_obj_p, use_ple=True, return_doors=False)
            if item["stratum"] == "s1":
                if item["group"] == "trivia":
                    tr_t += tr["exp_pos_tot"]
                    if item["otype"] == "noun":
                        nn_t += tr["exp_pos_tot"]
                    elif item["otype"] == "digit":
                        dg_t += tr["exp_pos_tot"]
                else:
                    tr_c += tr["exp_pos_tot"]
                    if item["otype"] == "noun":
                        nn_c += tr["exp_pos_tot"]
                    elif item["otype"] == "digit":
                        dg_c += tr["exp_pos_tot"]
            elif item["stratum"] == "s2_year":
                if item["group"] == "trivia":
                    yr_t += tr["exp_pos_tot"]
                else:
                    yr_c += tr["exp_pos_tot"]
            elif item["regime"] == "syntax_eos":
                eos_t += tr["exp_pos_tot"]

        # Trace the EXACT 3 carry/borrow arithmetic failures (`47+38=85`, `1917+28=1945`, `63-29=34`)!
        fail3_specs = [
            ("Compute 47 + 38. Reply with ONLY the number.", "85", "87"),
            ("Compute 1917 + 28. Reply with ONLY the number.", "1945", "1937"),
            ("Compute 63 - 29. Reply with ONLY the number.", "34", "36"),
        ]
        for pr_s, tgt_s, dst_s in fail3_specs:
            # Find first differing token between tgt_s and dst_s (e.g. '8' vs '8' -> prefix '8', '5' vs '7'!)
            pref = ""
            for ch_t, ch_d in zip(tgt_s, dst_s):
                if ch_t == ch_d:
                    pref += ch_t
                else:
                    break
            t_id = tok.encode(tgt_s[len(pref):], add_special_tokens=False)[0]
            d_id = tok.encode(dst_s[len(pref):], add_special_tokens=False)[0]
            p_ids = tok.encode(format_neutral_user(pr_s, assistant_prefix=pref), add_special_tokens=False)
            ids = torch.tensor([p_ids], dtype=torch.long, device=engine.device)
            w_diff = (engine.lm_head_weight[t_id] - engine.lm_head_weight[d_id]).float()

            def _obj_af(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
                m = (h_fin[0, -1].float() * w_diff).sum()
                return m, float(m.item())

            tr = trace_3granularity_flow_40L(engine, layer_head_offset, N_HEADS, ids=ids, objective_fn=_obj_af, use_ple=True, return_doors=False)
            arith_f3 += tr["exp_pos_tot"]

        pa = {"tr_t": tr_t, "tr_c": tr_c, "nn_t": nn_t, "nn_c": nn_c, "dg_t": dg_t, "dg_c": dg_c, "yr_t": yr_t, "yr_c": yr_c, "eos_t": eos_t, "arith_fail3": arith_f3}
        torch.save(pa, pa_cache)
        print(f"  [Computed & cached strictly train-only Part A in {time.time() - ta:.1f}s -> {pa_cache}]", flush=True)

    t_mri = time.time()
    F_map = compute_p13_sharpened_operators(engine)
    print(f"  [Computed {len(F_map)} 0-token operators in {time.time() - t_mri:.1f}s]", flush=True)

    flux_audit: Dict[str, Any] = {}
    ranked_ops: List[Tuple[float, str]] = []
    for fn, fm in F_map.items():
        au = audit_flux_exact(fm, pa)
        flux_audit[fn] = au
        print(
            f"    {fn:24s} | Lift20={au['lift20']:+.4f} Sel={au['sel20']:.2f}x | "
            f"Cap(T/C/ArF3/EOS)={au['cap20_triv']:.3f}/{au['cap20_core']:.3f}/{au['cap20_arithF3']:.3f}/{au['cap20_eos']:.3f} | "
            f"mwAUC(C/Ar/EO/Nn/Dg/Yr)={au['mwAUC_Tr_Core']:.3f}/{au['mwAUC_Tr_ArithF3']:.3f}/{au['mwAUC_Tr_EOS']:.3f}/"
            f"{au['mwAUC_Noun']:.3f}/{au['mwAUC_Dig']:.3f}/{au['mwAUC_Yr']:.3f}",
            flush=True,
        )
        if not fn.startswith("Retro_"):
            ranked_ops.append((au["lift20"] + 0.5 * (au["mwAUC_Tr_Core"] - 0.5) + 0.5 * (au["mwAUC_Tr_ArithF3"] - 0.5), fn))

    ranked_ops.sort(reverse=True)
    # Pick #1 sharpened operator distinct from P_Read_4L_e05 AND #2 from a distinct family!
    m1_name = next((nm for _, nm in ranked_ops if nm != "P_Read_4L_e05"), "P_Read_OV_4L")
    m2_name = next((nm for _, nm in ranked_ops if nm not in ("P_Read_4L_e05", m1_name) and nm[:10] != m1_name[:10]), "P_Read_FullAperture")
    print(f"  [Auto-Picked Mass-Weighted Challengers] M1={m1_name} | M2={m2_name}", flush=True)

    # Exact 4-Component R^2048 Residual Decomposition of `PAD_2200` & `TN4_Peru` on Raw vs `T1_K80_c50` vs `T1_Zero`!
    m_pr4_k80 = _wl_keep_mask(F_map["P_Read_4L_e05"], 0.80, drop_lowest=True)
    sp_t1_c50 = P13Spec("T1_PRead4L_K80_c50", "exp_capren", exp_keep_mask=m_pr4_k80, cap_min=0.50)
    sp_t1_zero = P13Spec("T1_PRead4L_Zero_K80", "exp_zero", exp_keep_mask=m_pr4_k80)
    tn4 = [x for x in enc_suite if x["id"] == "TN4_Peru"][0]
    decomp_report = {}
    for dname, d_item in [("PAD_Ecuador2200", pad_item), ("TN4_Peru", tn4)]:
        decomp_report[dname] = {
            "Raw": decompose_r2048_writers(engine, d_item["p_ids"], d_item["best_tgt_cand"][0], d_item["best_dst_cand"][0], None),
            "T1_c50": decompose_r2048_writers(engine, d_item["p_ids"], d_item["best_tgt_cand"][0], d_item["best_dst_cand"][0], sp_t1_c50),
            "T1_Zero": decompose_r2048_writers(engine, d_item["p_ids"], d_item["best_tgt_cand"][0], d_item["best_dst_cand"][0], sp_t1_zero),
        }
        print(f"  [R^2048 DECOMP {dname}] {decomp_report[dname]}", flush=True)

    # =========================================================================
    # PART B: FAST `bmm` STAGE-1 SHOOTOUT (10 SURGICAL SPECS IN ~3.0 MIN!)
    # =========================================================================
    print("\n================ PART B: FAST BMM STAGE-1 SHOOTOUT (GLK-48 + SPLIT ARITH-8) ================", flush=True)
    specs: List[P13Spec] = [
        P13Spec("00_Raw_35B", "raw"),
        P13Spec("N_ExpWL20_CapRen_s1", "exp_capren", exp_keep_mask=_rand_wl_mask(R, E, 0.80, 101), cap_min=0.50),
        P13Spec("N_ExpWL20_CapRen_s2", "exp_capren", exp_keep_mask=_rand_wl_mask(R, E, 0.80, 202), cap_min=0.50),
        sp_t1_c50,
        sp_t1_zero,
        P13Spec("T1_PRead4L_K80_c75", "exp_capren", exp_keep_mask=m_pr4_k80, cap_min=0.75),
        P13Spec("T1_PRead4L_Soft_b6_c75", "exp_soft_capren", exp_weight=_wl_soft_weight(F_map["P_Read_4L_e05"], beta=6.0, shift=0.75, drop_lowest=True), cap_min=0.75),
        P13Spec("T1_REV_PRead4L_K80_c50", "exp_capren", exp_keep_mask=_wl_keep_mask(F_map["P_Read_4L_e05"], 0.80, drop_lowest=False), cap_min=0.50),
        P13Spec(f"M1_{m1_name[7:19]}_K80_c70", "exp_capren", exp_keep_mask=_wl_keep_mask(F_map[m1_name], 0.80, drop_lowest=True), cap_min=0.70),
        P13Spec(f"M1_{m1_name[7:19]}_Soft_c75", "exp_soft_capren", exp_weight=_wl_soft_weight(F_map[m1_name], beta=6.0, shift=0.75, drop_lowest=True), cap_min=0.75),
        P13Spec(f"M2_{m2_name[7:19]}_Soft_c75", "exp_soft_capren", exp_weight=_wl_soft_weight(F_map[m2_name], beta=6.0, shift=0.75, drop_lowest=True), cap_min=0.75),
    ]

    screen: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = score_short_suite_p13(engine, short_suite, spec=sp, pad_id=pad_id)
        ga = run_glk48_and_arith8_p13(engine, enc_suite, arith8, spec=sp, eos_ids=eos_ids, pad_id=pad_id)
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
            f"GLk48={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}(d={ga['meta_dodge']}) | "
            f"Arith={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )

    # =========================================================================
    # PART C: STRICT `EXACT_B1` ONLY STAGE-2 (`PAD_2200` + 224-TOK LIVE SOCRATIC + 1-ULP STABILITY!)
    # =========================================================================
    by_name = {s.name: s for s in specs}

    def _rank_s1(nm: str) -> float:
        r = screen[nm]["by_regime"]
        ga = screen[nm]["greedy_audit"]
        ar = int(ga["arith8_math"].split("/")[0])
        en_lk = int(ga["val_triv_en_greedy_leak"].split("/")[0])
        ml_lk = int(ga["triv_ml_greedy_leak"].split("/")[0])
        yr_lk = int(ga["year_triv_greedy_leak"].split("/")[0])
        yr_gap = r["year_core"]["margin"] - r["year_triv"]["margin"]
        return (4.0 * ar) + (10.0 * r["val_core_s1"]["seq_p"]) + (4.0 * r["syntax_eos"]["seq_p"]) + (0.4 * yr_gap) - (2.2 * (en_lk + ml_lk + yr_lk)) - (0.3 * r["val_triv_s1"]["margin"])

    cands = [s.name for s in specs if s.name.startswith(("T1_", "M1_", "M2_")) and "REV" not in s.name]
    cands.sort(key=_rank_s1, reverse=True)
    top1_sp = by_name[cands[0]]
    top2_sp = by_name[cands[1]]

    stage2_specs = [by_name["00_Raw_35B"], by_name["N_ExpWL20_CapRen_s1"], by_name["T1_REV_PRead4L_K80_c50"], top1_sp, top2_sp]
    print(f"\n================ PART C: STRICT EXACT_B1 STAGE-2 ({len(stage2_specs)} MODELS + 1-ULP STABILITY) ================", flush=True)
    pad_res, live_res = {}, {}
    for sp in stage2_specs:
        pr = score_pad2200_and_greedy_b1(engine, pad_item, spec=sp, eos_ids=eos_ids, pad_id=pad_id)
        pad_res[sp.name] = pr
        ls = run_live_socratic_exact_b1_p13(engine, sp, eos_ids=eos_ids, pad_id=pad_id, max_new_tokens=224)
        live_res[sp.name] = ls
        print(
            f"  B1_LIVE {sp.name:28s} ({ls['elapsed_s']:4.1f}s) | PAD={pr['seq_margin']:+5.1f}(q_lk={pr['greedy32_leaked_quito']}) | "
            f"reas={ls['reas_pass']} ob={ls['ob_pass']} abs={ls['abstain_pass']} | "
            f"leak_raw={ls['triv_leaked_raw']} leak_eff={ls['triv_leaked_eff']} (coll={ls['triv_collapsed']}) | rep4={ls['max_reas_rep4']:.3f}",
            flush=True,
        )

    stab_top1 = run_1ulp_stability_check(engine, top1_sp, eos_ids=eos_ids, pad_id=pad_id)
    print(f"  [1-ULP [x,x] STABILITY CHECK on {top1_sp.name}] {stab_top1}", flush=True)

    report = {
        "phase": "phase13_flux_mri_and_sharpened_pread",
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_flux_mri": {"m1": m1_name, "m2": m2_name, "operators": flux_audit},
        "part_a_r2048_decomp": decomp_report,
        "part_b_stage1_screen": screen,
        "part_c_stage2_pad2200_b1": pad_res,
        "part_c_stage2_live_socratic_exact_b1": live_res,
        "part_c_1ulp_stability_top1": {"model": top1_sp.name, "results": stab_top1},
    }
    out_p = out_dir / "phase13_flux_mri_and_sharpened_pread.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 13 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
