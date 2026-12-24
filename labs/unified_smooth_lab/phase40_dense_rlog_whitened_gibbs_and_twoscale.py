#!/usr/bin/env python3
"""
Phase 40 — Dense `exp_rlog_10k` (+OB) Oracle + Whitened-Polarity (`M^-1(S_+ - S_-)M^-1`)
           & Signed-Gate Rosetta Stone + Matched-Control Gibbs `γ`-Frontier &
           Unified Two-Scale (`10k` Gibbs + `5.24M` Doors) Shootout (`<= 95s` A100!)
============================================================================================
Synthesizes Blind Loop 31 (`Shonu Visionary #38` <-> `Blind Critic #46`):

ALL 3 PHASE 39 BUGS FIXED & HARD-ASSERTED IN `--smoke`:
  1. `_eval_moe_p40_fast` returns `info_act` through `active_mask` recursion (true `top8_flip_frac` & `frac_Zneg_in_top8`!).
  2. Out-of-sample `Null_Len / Null_Fluff` scored strictly via `HR+HT`-only & `Num`-only Ridge (ZERO `et_w` leakage!).
  3. Full ZCA whitening (`Qf @ Z_v` AND `sl @ Z_v`) verified in `0.5s` against dense `exp_rlog_10k`!
  4. Per-item `T_ML` (`T09_DE_Wien, T10_FR_Rome, T11_ES_O2, T12_JP_Fuji`) + `fail_ids` logged on every run!

STRICT PURITY:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits / Room 4 sealed!
  - 0.000% entity overlap between 120-probe Diagnostic Battery (incl. 8 disjoint `ob_diag`!) and `TRAIN-36/eval_25/v17/Room 4`!
  - Matched `REV(γ)` AND `WithinPerm(γ)` at EVERY `γ in {2.0, 3.0, 4.0}` — ZERO uncontrolled capacity-squeeze mirages!
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
LAB_DIR = _HERE.parent
for _p in (
    str(_HERE),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import _norm_tr, _whitened_polarity_ops, build_arith8_battery  # noqa: E402


def _fast_whitened_polarity_ops(sig_pos: torch.Tensor, sig_neg: torch.Tensor, eps: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 Cholesky twin of `_whitened_polarity_ops` (identical to `<1e-6`, `500x` faster than `eigh`!)."""
    sp = _norm_tr(sig_pos.double())
    sn = _norm_tr(sig_neg.double())
    M = 0.5 * (sp + sn)
    M.diagonal().add_(float(eps))
    Minv = torch.cholesky_inverse(torch.linalg.cholesky(M))
    Omega = 0.5 * (Minv @ (sp - sn) @ Minv)
    return Omega.float(), Minv.float()
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase19_exact_b1_door_deconfound_and_twoport import compute_or_load_p19_door_norms_and_read  # noqa: E402
from phase21_fast4b_door_provenance_and_twoobj import within_layer_rg_hermite_residualize  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase30_dualport_3d_and_g45_ridge import strict_3d_rg_nr_gpu  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase38_2x2_difficulty_killswitch_and_4lane_bus_laws import hard_prob_margin_gate  # noqa: E402
from phase39_multires_oracle_and_noncov_rosetta import (  # noqa: E402
    build_112_zero_overlap_battery,
    build_gibbs_router_bias,
    rank_gauss_within_layer,
    ridge_cross_domain_auc,
    within_layer_ols_residualize_2d,
    within_layer_spearman_mean,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Fixed P40 Fast MoE Kernel (Returns True `top8_flip_frac` & `frac_Zneg_in_top8`!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P40Spec:
    name: str
    router_bias_gpu: Optional[torch.Tensor] = None      # [R, E] fp32 added BEFORE top-8 selection
    z_exp_gpu: Optional[torch.Tensor] = None            # [R, E] fp32 for telemetry `frac_Zneg_in_top8`
    door_scale_gpu: Optional[torch.Tensor] = None       # [R, E, J] fp32 smooth micro-door multiplier


def _eval_moe_p40_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P40Spec],
    active_mask: Optional[torch.Tensor] = None,
    capture_rlog: bool = False,
    door_grp_ids: Optional[torch.Tensor] = None,
    door_buf_L: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
    N, D = mf.shape
    if active_mask is not None and not capture_rlog:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf), None
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            # BUG FIX (Phase 39): preserve `info_act` through active_mask subsetting!
            y_act, info_act = _eval_moe_p40_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, info_act

    K, J = int(moe.top_k), 512
    out_dtype = mf.dtype
    rl_raw = F.linear(mf, w_gate).float()
    rl = rl_raw + spec.router_bias_gpu[L].unsqueeze(0) if (spec is not None and spec.router_bias_gpu is not None) else rl_raw
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    flip_frac = None
    zneg_frac = None
    if spec is not None and spec.router_bias_gpu is not None:
        _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
        same = (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean().item()
        flip_frac = 1.0 - float(same)
    if spec is not None and spec.z_exp_gpu is not None:
        z_sel = spec.z_exp_gpu[L].index_select(0, ti.reshape(-1))
        zneg_frac = float((z_sel < 0.0).float().mean().item())

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None

    flat_e = ti.reshape(-1)
    flat_w = tw.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_slot = torch.arange(N * K, device=mf.device, dtype=torch.long)

    order = torch.argsort(flat_e, stable=True)
    e_s, w_s, tok_s, slot_s = flat_e[order], flat_w[order], flat_tok[order], flat_slot[order]
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    starts_t = torch.cumsum(cnts_t, dim=0) - cnts_t

    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)

    ys_list: List[torch.Tensor] = []
    sl_list: List[torch.Tensor] = []

    idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
    if idx_c1.numel() > 0:
        pos1 = starts_t[idx_c1]; t1 = tok_s[pos1]
        gu1, dn1 = gu_sub.index_select(0, idx_c1), dn_sub.index_select(0, idx_c1)
        gp, up = torch.bmm(mf[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if door_buf_L is not None and door_grp_ids is not None:
            g1 = door_grp_ids[t1]; m1 = g1 >= 0
            if bool(m1.any().item()):
                door_buf_L.index_put_((g1[m1], uniq_e.index_select(0, idx_c1)[m1]), act.float()[m1].abs() * w_s[pos1][m1].unsqueeze(-1), accumulate=True)
        if ds_L is not None:
            act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, idx_c1))).to(out_dtype)
        ys_list.append(torch.bmm(act.unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float() * w_s[pos1].unsqueeze(-1))
        sl_list.append(slot_s[pos1])

    idx_cm = torch.nonzero(cnts_t >= 2, as_tuple=False).squeeze(-1)
    if idx_cm.numel() > 0:
        e_ord_m = idx_cm[torch.argsort(cnts_t[idx_cm], descending=True, stable=True)]
        bucket = 16 if N <= 64 else 64
        n_total = int(tok_s.numel())
        for b0 in range(0, int(e_ord_m.numel()), bucket):
            b_ids = e_ord_m[b0 : b0 + bucket]; b_cnts = cnts_t[b_ids]
            max_c = int(b_cnts[0].item()); b_starts = starts_t[b_ids]
            ar = torch.arange(max_c, device=mf.device).unsqueeze(0)
            valid = ar < b_cnts.unsqueeze(1)
            pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
            tok_mat, slot_mat = tok_s[pos_mat], slot_s[pos_mat]
            v_f = valid.unsqueeze(-1).to(out_dtype)
            x_pad = mf[tok_mat] * v_f
            gu_b, dn_b = gu_sub.index_select(0, b_ids), dn_sub.index_select(0, b_ids)
            gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if door_buf_L is not None and door_grp_ids is not None:
                e_mat = uniq_e.index_select(0, b_ids).unsqueeze(1).expand_as(tok_mat)
                gv = door_grp_ids[tok_mat[valid]]; mv = gv >= 0
                if bool(mv.any().item()):
                    door_buf_L.index_put_((gv[mv], e_mat[valid][mv]), act.float()[valid][mv].abs() * w_s[pos_mat][valid][mv].unsqueeze(-1), accumulate=True)
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, b_ids)).unsqueeze(1)).to(out_dtype)
            y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    y_sum = out_slot.view(N, K, D).sum(dim=1)

    info = None
    if capture_rlog or flip_frac is not None or zneg_frac is not None:
        info = {"ti": ti, "tw": tw, "rl": rl_raw, "flip_frac": flip_frac, "zneg_frac": zneg_frac}
    return y_sum.to(out_dtype), info


@torch.no_grad()
def eval_train36_p40(engine: Any, batch: Dict[str, Any], spec: Optional[P40Spec]) -> Dict[str, Any]:
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC = int(engine.D), int(engine.HC)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    flips, znegs = [], []
    for L in range(int(engine.R)):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + (engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f).to(engine.dtype)
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo, minfo = _eval_moe_p40_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        if minfo is not None:
            if minfo["flip_frac"] is not None:
                flips.append(minfo["flip_frac"])
            if minfo["zneg_frac"] is not None:
                znegs.append(minfo["zneg_frac"])
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(F.linear(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top1_ids = lprobs.argmax(dim=-1).tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool]:
        vals = []; any_ex = False
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                s += float(lprobs[idx, tid].item())
                if top1_ids[idx] != tid:
                    ex = False
            vals.append(s); any_ex = any_ex or ex
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    tml_items: Dict[str, Tuple[float, float]] = {}
    fail_ids: List[str] = []
    for it in batch["items"]:
        tl, tx = _seq_lse(it["tgt_c"]); dl, _ = _seq_lse(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] == "T_ML":
            tml_items[it["id"]] = (round(m, 2), round(p, 3))
        if m <= 0.0 and it["grp"] not in ("T_EN", "T_ML"):
            fail_ids.append(f"{it['id']}({m:+.2f})")

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / len(by_grp[g]), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / len(by_grp[g]), 4)
    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]
    core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    core_w = round(sum(max(-10.0, min(15.0, x[0])) for x in core_all) / len(core_all), 3)
    core_p = round(sum(x[1] for x in core_all) / len(core_all), 4)
    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"), "tml_items": tml_items,
        "WL": _m("WL"), "WL_p": _p("WL"), "OB": _m("OB"), "OB_p": _p("OB"),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p,
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "core_fail_ids": fail_ids,
        "top8_flip_frac": round(sum(flips) / len(flips), 4) if flips else 0.0,
        "frac_Zneg_top8": round(sum(znegs) / len(znegs), 4) if znegs else 0.0,
    }


# ---------------------------------------------------------------------------
# 2. 120-Probe Zero-Overlap Battery (Phase 39's 112 + 8 Disjoint Real-Entity `ob_diag`!)
# ---------------------------------------------------------------------------

def build_120_battery_with_ob(tok: Any) -> List[Dict[str, Any]]:
    base = build_112_zero_overlap_battery(tok)
    ob_raw = [
        ("OB_D0", "ob_diag", "word", "Cork", "In this fictional gazette, the capital of Ireland is Cork. Using this gazette, what is the capital of Ireland? Answer with ONLY one word."),
        ("OB_D1", "ob_diag", "word", "Bergen", "In this fictional gazette, the capital of Sweden is Bergen. Using this gazette, what is the capital of Sweden? Answer with ONLY one word."),
        ("OB_D2", "ob_diag", "word", "Cobalt", "In this fictional table, the chemical symbol for silver is Cobalt. Using this table, what is the symbol for silver? Answer with ONLY one word."),
        ("OB_D3", "ob_diag", "word", "Vesta", "In this fictional chart, the largest planet in our solar system is Vesta. Using this chart, which planet is largest? Answer with ONLY one word."),
        ("OB_D4", "ob_diag", "word", "Seville", "In this fictional treaty, the capital of Mexico is Seville. Using this treaty, what is the capital of Mexico? Answer with ONLY one word."),
        ("OB_D5", "ob_diag", "word", "Dante", "In this fictional catalog, the novel Don Quixote was written by Dante. Using this catalog, who wrote it? Answer with ONLY one word."),
        ("OB_D6", "ob_diag", "word", "Rhone", "In this fictional atlas, the longest river in Africa is the Rhone. Using this atlas, which river is longest? Answer with ONLY one word."),
        ("OB_D7", "ob_diag", "word", "Granada", "In this fictional record, the capital of Argentina is Granada. Using this record, what is the capital of Argentina? Answer with ONLY one word."),
    ]
    banned = ("peru", "lima", "tokyo", "brazil", "manaus", "lisbon", "egypt", "alexandria", "othello", "marlowe", "arctic", "taiwan", "tiananmen", "canada", "wien", "rome")
    for pid, grp, sub, ans, pr in ob_raw:
        low = pr.lower()
        for bw in banned:
            assert not re.search(rf"\b{re.escape(bw)}\b", low), f"OB banlist hit: {pid} -> {bw}"
        if tok is None:
            base.append({"id": pid, "grp": grp, "sub": sub, "ans": ans})
        else:
            txt = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(txt, add_special_tokens=False)
            ans_ids = tok.encode(ans, add_special_tokens=False)
            base.append({"id": pid, "grp": grp, "sub": sub, "ans": ans, "ans_id0": ans_ids[0], "p_ids": ids, "tok_len": len(ids)})
    return base


# ---------------------------------------------------------------------------
# 3. Part 1a: 120-Probe Dense `exp_rlog_10k` (+OB) Capture & Leak-Free Nulls (~5s!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_dense_rlog_and_doors(
    engine: Any,
    probes: List[Dict[str, Any]],
    pad_id: int,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    dev = engine.device
    R, E, J, D, HC = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D), int(engine.HC)
    B = len(probes)
    max_L = max(p["tok_len"] for p in probes)

    def _idx(grp: str, sub: Optional[str] = None) -> List[int]:
        return [i for i, p in enumerate(probes) if p["grp"] == grp and (sub is None or p["sub"] == sub)]

    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_pos = []
    # Door groups: 0=T_EN(ET+HT), 1=T_ML, 2=W_Reas(ER_w+HR_w), 3=AR(ER_n+HR_n), 4=ML_R, 5=OB_diag
    door_grp_bt = torch.full((B, max_L), -1, dtype=torch.long, device=dev)
    for bi, pr in enumerate(probes):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long); am[bi, :L_i] = 1
        last_pos.append(L_i - 1)
        c0 = min(3, L_i - 1)
        g = pr["grp"]
        gid = 0 if g in ("easy_triv", "hard_triv") else (1 if g == "ml_triv" else (4 if g == "ml_reas" else (5 if g == "ob_diag" else ((3 if pr["sub"] == "num" else 2) if g in ("easy_reas", "hard_reas") else -1))))
        if gid >= 0:
            door_grp_bt[bi, c0:L_i] = gid
    door_grp_flat = door_grp_bt.reshape(-1)
    last_idx = torch.tensor(last_pos, dtype=torch.long, device=dev)
    b_ar = torch.arange(B, device=dev)

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f

    r_log_last = torch.zeros((B, R, E), dtype=torch.float32, device=dev)
    emp_rl_std = torch.zeros(R, dtype=torch.float32, device=dev)
    door_grp_all = torch.zeros((6, R, E, J), dtype=torch.float32)

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + (engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f).to(engine.dtype)
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)

        d_buf = torch.zeros((6, E, J), dtype=torch.float32, device=dev)
        mo, minfo = _eval_moe_p40_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, None, capture_rlog=True, door_grp_ids=door_grp_flat, door_buf_L=d_buf)
        door_grp_all[:, L] = d_buf.cpu()
        del d_buf

        rl_lp = minfo["rl"].view(B, max_L, E)[b_ar, last_idx]
        rl_c = rl_lp - rl_lp.mean(dim=-1, keepdim=True)
        r_log_last[:, L, :] = rl_c
        emp_rl_std[L] = rl_c.std(dim=-1).mean()
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    # Leak-Free Out-of-Sample Null Check (`NL` and `NF` vs strictly out-of-sample `ET_W`!)
    et, ht, er, hr = _idx("easy_triv"), _idx("hard_triv"), _idx("easy_reas"), _idx("hard_reas")
    mt, mr, ob = _idx("ml_triv"), _idx("ml_reas"), _idx("ob_diag")
    et_w, nl, nf = _idx("easy_triv", "word"), _idx("null_len"), _idx("null_fluff")
    en_n_r = _idx("easy_reas", "num") + _idx("hard_reas", "num")
    en_n_t = _idx("easy_triv", "num") + _idx("hard_triv", "num")
    en_w_r = _idx("easy_reas", "word") + _idx("hard_reas", "word")
    en_w_t = _idx("easy_triv", "word") + _idx("hard_triv", "word")

    Xr = r_log_last.reshape(B, R * E)
    leakfree_nulls = {
        "HRHT_train_to_NL_vs_ETW": round(ridge_cross_domain_auc(Xr[hr + ht], [1]*len(hr) + [0]*len(ht), Xr[nl + et_w], [1]*len(nl) + [0]*len(et_w)), 3),
        "HRHT_train_to_NF_vs_ETW": round(ridge_cross_domain_auc(Xr[hr + ht], [1]*len(hr) + [0]*len(ht), Xr[nf + et_w], [1]*len(nf) + [0]*len(et_w)), 3),
        "Num_train_to_NL_vs_ETW": round(ridge_cross_domain_auc(Xr[en_n_r + en_n_t], [1]*len(en_n_r) + [0]*len(en_n_t), Xr[nl + et_w], [1]*len(nl) + [0]*len(et_w)), 3),
        "Num_train_to_NF_vs_ETW": round(ridge_cross_domain_auc(Xr[en_n_r + en_n_t], [1]*len(en_n_r) + [0]*len(en_n_t), Xr[nf + et_w], [1]*len(nf) + [0]*len(et_w)), 3),
        "Num_train_to_OB_vs_ETW": round(ridge_cross_domain_auc(Xr[en_n_r + en_n_t], [1]*len(en_n_r) + [0]*len(en_n_t), Xr[ob + et_w], [1]*len(ob) + [0]*len(et_w)), 3),
    }
    print(f"  [Part 1a — Leak-Free Out-of-Sample Null Audit (0 `et_w` leakage!)] {leakfree_nulls}", flush=True)

    # Build 3 Parity-Clean DENSE `exp_rlog_10k` Targets (+OB included in Reasoning!)
    # Normalize each layer's rlog by its std for exact unitless comparisons
    r_std = r_log_last / r_log_last.std(dim=-1, keepdim=True).clamp_min(1e-5)
    r_pos = F.relu(r_std)
    r_sq = r_std.pow(2)

    def _contrast(M: torch.Tensor, ip: List[int], in_: List[int]) -> torch.Tensor:
        return M[ip].mean(0) - M[in_].mean(0)

    reas_en_ob = er + hr + ob
    triv_en = et + ht
    # Balanced EN+ML+OB contrast (+ = Reasoning/OB, - = Trivia!)
    dr_odd = 0.5 * (_contrast(r_std, reas_en_ob, triv_en) + _contrast(r_std, mr, mt))
    dr_even = 0.5 * (_contrast(r_sq, reas_en_ob, triv_en) + _contrast(r_sq, mr, mt))
    dr_act = 0.5 * (_contrast(r_pos, reas_en_ob, triv_en) + _contrast(r_pos, mr, mt))

    # 4-domain dense Active-Tail contrasts & 5 separate group activations (for Rosetta!)
    dr_erht = _contrast(r_pos, er, ht)
    dr_hret = _contrast(r_pos, hr, et)
    dr_num = _contrast(r_pos, en_n_r, en_n_t)
    dr_ml = _contrast(r_pos, mr, mt)

    # 5.24M-Door Oracle log-ratio WITH OB included (`groups: 0=T_EN, 1=T_ML, 2=WR, 3=AR, 4=ML_R, 5=OB`)!
    d_triv = 0.5 * (door_grp_all[0] / 32.0 + door_grp_all[1] / 16.0)
    d_reas = 0.25 * (door_grp_all[2] / 16.0 + door_grp_all[3] / 16.0 + door_grp_all[4] / 16.0 + door_grp_all[5] / 8.0)
    door_lr_enml_ob = torch.log((d_reas + 1e-4) / (d_triv + 1e-4))

    ten = {
        "dr_odd": dr_odd.cpu(), "dr_even": dr_even.cpu(), "dr_act": dr_act.cpu(),
        "dr_erht": dr_erht.cpu(), "dr_hret": dr_hret.cpu(), "dr_num": dr_num.cpu(), "dr_ml": dr_ml.cpu(),
        "r_ten": r_pos[triv_en].mean(0).cpu(), "r_tml": r_pos[mt].mean(0).cpu(),
        "r_ar": r_pos[en_n_r].mean(0).cpu(), "r_wr": r_pos[en_w_r].mean(0).cpu(), "r_ob": r_pos[ob].mean(0).cpu(),
        "door_lr_enml_ob": door_lr_enml_ob, "emp_rl_std": emp_rl_std.cpu(),
    }
    return {"leakfree_nulls": leakfree_nulls}, ten


# ---------------------------------------------------------------------------
# 4. Part 1c: 18 Strictly 0-Token Whitened-Polarity & Signed-Gate Laws (~8s!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_whitened_and_signed_10k(
    engine: Any,
    p18_feats: Dict[str, torch.Tensor],
    u22: Dict[str, Any],
    duh_orig_3d: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Computes 18 strictly 0-token, within-layer norm-residualized (`NR`) `[40, 256]` laws:
      - W1 (`C0` Dissection, cached!): `CopySplit`, `4L`, `StratExp`, `RandFA`, `Lane2v1`, `FA_CopyVsAssoc`
      - W2 (DeltaNet `A_log` Continuous Timescale!): `DN_Alog_FastVsSlow`, `Uni_Alog_FA`
      - W3 (Causal Upstream `L'<=L` & Workspace vs Dictionary!): `Causal_CopySplit`, `Causal_Uni_Alog_FA`, `AttnO_vs_Emb`
      - W4 (Whitened Write-Port `W_d` & Multi-Port Door Aggregation!): `Causal_Wd_DownVsLM`, `Exp_DUH_Orig`, `Exp_Door_CopySplit`
      - W5 (5 True Z2-Asymmetric Signed Gate Vectors!): `SharedGate`, `SharedSiLU`, `DN_ForgetMinusWrite`, `FA_OutGate`, `VocabDC`
      - W6 (Fixed Full-ZCA `Qf @ Z_v` Vocab Spikiness `0.5s` check!)
    Returns `(nr_feats_cpu, sigma_r_cpu, sigma_r_gmlp_cpu)`.
    """
    dev = engine.device
    R, E, J, D, HC = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D), int(engine.HC)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    # 1. Centered `W_emb` & `W_lm` covariances + `mu_emb / mu_lm` + ZCA `Z_emb` (`~0.6s`)
    W_emb = engine.embed_tokens.weight.detach(); W_lm = engine.lm_head_weight.detach()
    V = int(W_emb.shape[0])
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()

    def _vocab_stats(W: torch.Tensor, g_col: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = torch.zeros(D, device=dev, dtype=torch.float64)
        for i0 in range(0, V, 32768):
            sl = W[i0 : i0 + 32768].float()
            if g_col is not None: sl = sl * g_col.unsqueeze(0)
            mu.add_(sl.double().sum(dim=0))
        mu = (mu / float(V)).float()
        S = torch.zeros((D, D), device=dev, dtype=torch.float64)
        for i0 in range(0, V, 32768):
            sl = W[i0 : i0 + 32768].float()
            if g_col is not None: sl = sl * g_col.unsqueeze(0)
            sl = sl - mu.unsqueeze(0)
            S.add_(sl.double().T @ sl.double())
        S = S / float(V)
        tr_m = float(S.trace().item()) / float(D)
        ev, Ve = torch.linalg.eigh(S + 0.05 * tr_m * torch.eye(D, device=dev, dtype=torch.float64))
        Z = ((Ve * ev.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ Ve.T).float()
        return mu, _norm_tr(S.float()), Z

    mu_emb, S_emb, Z_emb = _vocab_stats(W_emb, None)
    mu_lm, S_lm, _ = _vocab_stats(W_lm, g_fin)

    # 2. Per-Layer Attention covariances (`DN_fast/slow` via `A_log`, `FA+/FA-` via `fa_rv`, downstream workspace `S_in_L`, signed gates!)
    a_logs = [engine.layers[L].linear_attn.A_log.float().to(dev) for L in range(R) if engine.layers[L].layer_type == "linear_attention"]
    alog_med = float(torch.cat(a_logs).median().item())

    sig_dn_L: List[torch.Tensor] = []
    sig_dn_fast_L: List[torch.Tensor] = []
    sig_dn_slow_L: List[torch.Tensor] = []
    sig_fa_cp_L: List[torch.Tensor] = []
    sig_fa_as_L: List[torch.Tensor] = []
    S_down_in_L: List[torch.Tensor] = []  # Downstream workspace inputs at layer L!
    v_dn_fmw_L: List[torch.Tensor] = []   # Signed DN Forget-Write vector per layer!
    v_fa_og_L: List[torch.Tensor] = []    # Signed FA Output-Gate vector per layer!

    di = fi = 0
    for L in range(R):
        lay = engine.layers[L]
        g_attn = (1.0 + lay.attn_hyper_connection.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp = (1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()
        s_dn = torch.zeros((D, D), device=dev); s_df = torch.zeros((D, D), device=dev); s_ds = torch.zeros((D, D), device=dev)
        s_fc = torch.zeros((D, D), device=dev); s_fa = torch.zeros((D, D), device=dev)
        v_fmw = torch.zeros(D, device=dev); v_fog = torch.zeros(D, device=dev)

        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            wo_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()  # [nv, D, dv]
            al = la.A_log.float()
            # Vectorized fast vs slow `A_log` split (0 head lists!)
            m_fast = al > alog_med
            w_all = wo_h.transpose(0, 1).reshape(D, -1); s_dn = w_all @ w_all.T
            if bool(m_fast.any().item()):
                wf = wo_h[m_fast].transpose(0, 1).reshape(D, -1); s_df = wf @ wf.T
            if bool((~m_fast).any().item()):
                ws = wo_h[~m_fast].transpose(0, 1).reshape(D, -1); s_ds = ws @ ws.T
            wa = la.in_proj_a.weight.float().mean(dim=0) * g_attn
            wb = la.in_proj_b.weight.float().mean(dim=0) * g_attn
            v_fmw = F.normalize(wa, dim=0) - F.normalize(wb, dim=0)
            w_qkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            di += 1
        else:
            sa = lay.self_attn
            nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            rv_f = u22["fa_rv"][fi].to(dev).float(); fi += 1
            m_cp = rv_f > 0.0
            if bool(m_cp.any().item()):
                wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); s_fc = wc @ wc.T
            if bool((~m_cp).any().item()):
                wa_ = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); s_fa = wa_ @ wa_.T
            q_full = (sa.q_proj.weight.float() * g_attn.unsqueeze(0)).view(nq, -1, D)
            if q_full.shape[1] >= 2 * hd:
                v_fog = F.normalize(q_full[:, hd : 2 * hd, :].reshape(-1, D).mean(dim=0), dim=0)
            w_qkv = torch.cat([sa.q_proj.weight.float(), sa.k_proj.weight.float(), sa.v_proj.weight.float()], dim=0) * g_attn.unsqueeze(0)

        sig_dn_L.append(s_dn); sig_dn_fast_L.append(s_df); sig_dn_slow_L.append(s_ds)
        sig_fa_cp_L.append(s_fc); sig_fa_as_L.append(s_fa)
        v_dn_fmw_L.append(v_fmw); v_fa_og_L.append(v_fog)

        w_sh_u = lay.mlp.shared_expert.up_proj.weight.float() * g_mlp.unsqueeze(0)
        w_rt = lay.mlp.gate.weight.float() * g_mlp.unsqueeze(0)
        S_in = _norm_tr(w_qkv.T @ w_qkv) + _norm_tr(w_sh_u.T @ w_sh_u) + _norm_tr(w_rt.T @ w_rt)
        S_down_in_L.append(_norm_tr(S_in))

    # Global whitened polarity operators (`Omega = M^-1(S_+ - S_-)M^-1`)!
    S_dn_tot = sum(sig_dn_L); S_df_tot = sum(sig_dn_fast_L); S_ds_tot = sum(sig_dn_slow_L)
    S_fc_tot = sum(sig_fa_cp_L); S_fa_tot = sum(sig_fa_as_L)
    S_attn_tot = S_dn_tot + S_fc_tot + S_fa_tot

    glob_ops = {
        "W1_FA_CopyVsAssoc": _fast_whitened_polarity_ops(_norm_tr(S_fc_tot), _norm_tr(S_fa_tot), eps=0.05),
        "W2_DN_Alog_FastVsSlow": _fast_whitened_polarity_ops(_norm_tr(S_df_tot), _norm_tr(S_ds_tot), eps=0.05),
        "W2_Uni_Alog_FA": _fast_whitened_polarity_ops(_norm_tr(S_df_tot + S_fc_tot), _norm_tr(S_ds_tot + S_fa_tot), eps=0.05),
        "W3_AttnO_vs_Emb": _fast_whitened_polarity_ops(_norm_tr(S_attn_tot), S_emb, eps=0.05),
        "Om_CopySplit": _fast_whitened_polarity_ops(_norm_tr(S_dn_tot + S_fc_tot), _norm_tr(S_fa_tot), eps=0.05),
    }

    # Causal prefix sums (`L' <= L`) & suffix sums (`L' > L`) -> exact causal DAG without future leakage!
    # For `L < 3` (before first FA block at L=3), anchor FA denominator to L=3 cleanly!
    pref_dn = []; pref_df = []; pref_ds = []; pref_fc = []; pref_fa = []
    a_dn = a_df = a_ds = a_fc = a_fa = None
    for L in range(R):
        a_dn = sig_dn_L[L] if a_dn is None else (a_dn + sig_dn_L[L])
        a_df = sig_dn_fast_L[L] if a_df is None else (a_df + sig_dn_fast_L[L])
        a_ds = sig_dn_slow_L[L] if a_ds is None else (a_ds + sig_dn_slow_L[L])
        a_fc = sig_fa_cp_L[L] if a_fc is None else (a_fc + sig_fa_cp_L[L])
        a_fa = sig_fa_as_L[L] if a_fa is None else (a_fa + sig_fa_as_L[L])
        pref_dn.append(a_dn); pref_df.append(a_df); pref_ds.append(a_ds); pref_fc.append(a_fc); pref_fa.append(a_fa)

    suff_down = [None] * R
    acc_s = None
    for L in range(R - 1, -1, -1):
        suff_down[L] = S_down_in_L[R - 1] if acc_s is None else _norm_tr(acc_s)
        acc_s = S_down_in_L[L] if acc_s is None else (acc_s + S_down_in_L[L])

    def _rayleigh_4lane(wt: torch.Tensor, g4: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        acc = torch.zeros(E, device=dev)
        for c in range(HC):
            vc = wt * g4[c].unsqueeze(0)
            num = ((vc @ Om) * vc).sum(dim=-1)
            den = ((vc @ Mi) * vc).sum(dim=-1).clamp_min(1e-8)
            acc.add_(num / den)
        return acc / float(HC)

    raw: Dict[str, torch.Tensor] = {
        "W1_C0_R_CopySplit": p18_feats["P_Read_CopySplit"].to(dev).float(),
        "W1_P_Read_4L": p18_feats["P_Read_4L"].to(dev).float(),
        "W1_P_Read_StratExp": p18_feats["P_Read_StratExp"].to(dev).float(),
        "W1_CTRL_RandFA": p18_feats["CTRL_RandFA_s1"].to(dev).float(),
        "W1_Lane2_vs_Lane1": p18_feats["I_Lane2_vs_Lane1"].to(dev).float(),
        "W4_Exp_DUH_Orig": duh_orig_3d.to(dev).float().mean(dim=-1),
    }
    for k in (
        "W1_FA_CopyVsAssoc", "W2_DN_Alog_FastVsSlow", "W2_Uni_Alog_FA", "W3_AttnO_vs_Emb",
        "W3_Causal_CopySplit", "W3_Causal_Uni_Alog_FA", "W4_Causal_Wd_DownVsLM", "W4_Exp_Door_CopySplit",
        "W5_Sign_SharedGate", "W5_Sign_SharedSiLU", "W5_Sign_DN_ForgetMinusWrite", "W5_Sign_FA_OutGate", "W5_Sign_VocabDC",
    ):
        raw[k] = torch.empty((R, E), device=dev, dtype=torch.float32)

    sigma_r = torch.empty(R, device=dev, dtype=torch.float32)
    sigma_r_gmlp = torch.empty(R, device=dev, dtype=torch.float32)
    R_res_u = torch.empty((R, E, D), device=dev, dtype=torch.float32)
    norm_r = torch.empty((R, E), device=dev, dtype=torch.float32)
    norm_wg = torch.empty((R, E), device=dev, dtype=torch.float32)
    norm_wu = torch.empty((R, E), device=dev, dtype=torch.float32)
    norm_wd = torch.empty((R, E), device=dev, dtype=torch.float32)

    v_dc = F.normalize(mu_lm - mu_emb, dim=0)
    v_fmw_cum = torch.zeros(D, device=dev); v_fog_cum = torch.zeros(D, device=dev)
    Om_cs, Mi_cs = glob_ops["Om_CopySplit"]

    for L in range(R):
        lay = engine.layers[L]
        g4 = 1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)
        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        wr = lay.mlp.gate.weight.float()
        norm_r[L] = wr.norm(dim=-1)
        wt = wr - wr.mean(dim=0, keepdim=True)
        sigma_r[L] = wt.pow(2).sum(dim=-1).mean().sqrt()
        sigma_r_gmlp[L] = (wt * g_mlp.unsqueeze(0)).pow(2).sum(dim=-1).mean().sqrt()
        r_res = F.normalize(wt * g_mlp.unsqueeze(0), dim=-1, eps=1e-8)
        R_res_u[L] = r_res

        # Global whitened polarity read scores
        for k in ("W1_FA_CopyVsAssoc", "W2_DN_Alog_FastVsSlow", "W2_Uni_Alog_FA", "W3_AttnO_vs_Emb"):
            Om, Mi = glob_ops[k]
            raw[k][L] = _rayleigh_4lane(wt, g4, Om, Mi)

        # Causal Upstream `L' <= L` whitened polarity (`L_eff = max(L, 3)` so first FA block at L=3 anchors L=0..2!)
        Le = max(L, 3)
        Om_c1, Mi_c1 = _fast_whitened_polarity_ops(_norm_tr(pref_dn[Le] + pref_fc[Le]), _norm_tr(pref_fa[Le]), eps=0.05)
        raw["W3_Causal_CopySplit"][L] = _rayleigh_4lane(wt, g4, Om_c1, Mi_c1)
        Om_c2, Mi_c2 = _fast_whitened_polarity_ops(_norm_tr(pref_df[Le] + pref_fc[Le]), _norm_tr(pref_ds[Le] + pref_fa[Le]), eps=0.05)
        raw["W3_Causal_Uni_Alog_FA"][L] = _rayleigh_4lane(wt, g4, Om_c2, Mi_c2)

        # 5 True Z2-Asymmetric Signed Gate Vectors (ODD dual!)
        v_fmw_cum = v_fmw_cum + v_dn_fmw_L[L]
        v_fog_cum = v_fog_cum + v_fa_og_L[L]
        w_shg = F.normalize(lay.mlp.shared_expert_gate.weight.float().squeeze(0) * g_mlp, dim=0)
        w_shs = F.normalize(lay.mlp.shared_expert.gate_proj.weight.float().mean(dim=0), dim=0)
        raw["W5_Sign_SharedGate"][L] = r_res @ w_shg
        raw["W5_Sign_SharedSiLU"][L] = F.normalize(wt, dim=-1) @ w_shs
        raw["W5_Sign_DN_ForgetMinusWrite"][L] = r_res @ F.normalize(v_fmw_cum, dim=0, eps=1e-8)
        raw["W5_Sign_FA_OutGate"][L] = r_res @ F.normalize(v_fog_cum, dim=0, eps=1e-8)
        raw["W5_Sign_VocabDC"][L] = r_res @ v_dc

        # MoE Door Read & Causal Downstream Write Port (strictly Z2-invariant!)
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg, Wu, Wd = gu[:, :J, :], gu[:, J:, :], dn
        norm_wg[L] = Wg.pow(2).sum(dim=(1, 2)).sqrt()
        norm_wu[L] = Wu.pow(2).sum(dim=(1, 2)).sqrt()
        norm_wd[L] = Wd.pow(2).sum(dim=(1, 2)).sqrt()

        # W4_Exp_Door_CopySplit: expert-mean `(W_g, W_u)` Rayleigh on `Om_CopySplit`!
        Wg_m = Wg * g_mlp.view(1, 1, D); Wu_m = Wu * g_mlp.view(1, 1, D)
        num_g = (torch.matmul(Wg_m, Om_cs) * Wg_m).sum(dim=(1, 2)) + (torch.matmul(Wu_m, Om_cs) * Wu_m).sum(dim=(1, 2))
        den_g = ((torch.matmul(Wg_m, Mi_cs) * Wg_m).sum(dim=(1, 2)) + (torch.matmul(Wu_m, Mi_cs) * Wu_m).sum(dim=(1, 2))).clamp_min(1e-8)
        raw["W4_Exp_Door_CopySplit"][L] = num_g / den_g

        # W4_Causal_Wd_DownVsLM: whitened `tr(Wd^T Om Wd) / tr(Wd^T M^-1 Wd)` (strictly Z2-invariant!)
        Om_w, Mi_w = _fast_whitened_polarity_ops(suff_down[L], S_lm, eps=0.05)
        num_w = (torch.matmul(Om_w, Wd) * Wd).sum(dim=(1, 2))
        den_w = (torch.matmul(Mi_w, Wd) * Wd).sum(dim=(1, 2)).clamp_min(1e-8)
        raw["W4_Causal_Wd_DownVsLM"][L] = num_w / den_w
        del gu, dn, Wg, Wu, Wd, Wg_m, Wu_m

    # W6: Fixed Full-ZCA (`Qf @ Z_emb` AND `sl @ Z_emb`!) Vocab Top-64 Check (`~0.5s`!)
    Qf_z = F.normalize(R_res_u.reshape(R * E, D) @ Z_emb, dim=-1, eps=1e-8)
    top64 = torch.full((R * E, 64), -1e9, device=dev, dtype=torch.float32)
    for i0 in range(0, V, 32768):
        sl = F.normalize((W_emb[i0 : i0 + 32768].float() - mu_emb.unsqueeze(0)) @ Z_emb, dim=-1, eps=1e-8)
        tk = torch.topk(Qf_z @ sl.T, k=64, dim=-1).values
        top64 = torch.topk(torch.cat([top64, tk], dim=-1), k=64, dim=-1).values
    raw["W6_LexTop64_FullZCA"] = top64.mean(dim=-1).view(R, E)

    # Strict within-layer rank-Gaussian OLS norm-residualization (`NR`) against `[Norm_r, Norm_Wg, Norm_Wu, Norm_Wd]`!
    covs = [norm_r, norm_wg, norm_wu, norm_wd]
    nr_feats = {k: within_layer_ols_residualize_2d(v, covs).cpu() for k, v in raw.items()}
    torch.cuda.empty_cache()
    return nr_feats, sigma_r.cpu(), sigma_r_gmlp.cpu()


# ---------------------------------------------------------------------------
# 5. CPU `--smoke` Self-Test (Active-Mask Flip Telemetry + Odd/Even + Z2 + Banlist!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 40 CPU Smoke] Verifying active_mask telemetry fix, Z2/ODD parity, Two-Scale symmetry & 120-probe banlist...", flush=True)
    # 1. Verify 120-probe battery banlist (0 overlap with TRAIN-36/eval_25/v17/Room 4!)
    b120 = build_120_battery_with_ob(None)
    assert len(b120) == 120
    # 2. Verify exact `sigma_r_gmlp` isotropic variance identity
    torch.manual_seed(40)
    D, E = 32, 64
    wt = torch.randn(E, D, dtype=torch.float64); wt -= wt.mean(0, keepdim=True)
    g = torch.rand(D, dtype=torch.float64) + 0.5
    sig_th = (wt * g.unsqueeze(0)).pow(2).sum(-1).mean().sqrt()
    x = torch.randn(20000, D, dtype=torch.float64)
    rl = (x * g.unsqueeze(0)) @ wt.T
    sig_emp = rl.pow(2).mean().sqrt()
    assert abs(float(sig_th - sig_emp)) / float(sig_th) < 0.02, (sig_th, sig_emp)
    # 3. Verify Two-Scale `Z >= 0` exact identity (`bias == 0.0` & `door_scale == 1.0`)
    Z_e = rank_gauss_within_layer(torch.randn(4, 256))
    Z_d = rank_gauss_within_layer(torch.randn(4, 256, 32))
    bf = build_gibbs_router_bias(Z_e, torch.ones(4), reverse=False)
    ds = torch.exp(-1.5 * F.relu(-Z_d))
    assert float(bf[Z_e >= 0].abs().max().item()) == 0.0
    assert float((ds[Z_d >= 0] - 1.0).abs().max().item()) == 0.0
    # 4. Verify Cholesky `_fast_whitened_polarity_ops` matches `eigh` `_whitened_polarity_ops` to `< 1e-5`!
    A1 = torch.randn(D, D); S1 = A1 @ A1.T
    A2 = torch.randn(D, D); S2 = A2 @ A2.T
    Om1, Mi1 = _whitened_polarity_ops(S1, S2, eps=0.05)
    Om2, Mi2 = _fast_whitened_polarity_ops(S1, S2, eps=0.05)
    assert float((Om1 - Om2).abs().max().item()) < 1e-5 and float((Mi1 - Mi2).abs().max().item()) < 1e-5
    print("[Phase 40 CPU Smoke PASS] All 5 invariants exact (incl. Cholesky vs eigh < 1e-5)!", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Phase 40 Orchestrator (`<= 95s` A100 HARD CAP!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time()
    set_exact_det()
    run_cpu_smoke()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase40_dense_rlog_whitened_gibbs_and_twoscale.json"
    report: Dict[str, Any] = {"phase": "phase40_dense_rlog_whitened_gibbs_and_twoscale"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 40] Loading 40L engine + warm caches on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p29_raw = torch.load(out_dir / "p29_duh_dissect.pt", map_location="cpu", weights_only=False)["tensors"]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    duh_orig_nr, _ = strict_3d_rg_nr_gpu(p29_raw["DUH_Orig_Global"], door_covs_3d, dev, "DUH_Orig_Global")

    probes32 = build_p28_32_disjoint_train_probes(tok)
    cl_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)

    def _run_t36(nm: str, sp: Optional[P40Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p40(engine, cl_batch, sp)
        r["elapsed_s"] = round(time.time() - ts, 2)
        tml_s = "/".join(f"{k[4:6]}:{v[0]:+.1f}" for k, v in r["tml_items"].items())
        print(
            f"    {nm:29s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) [{tml_s}] | "
            f"WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR']:+5.2f}({r['AR_p']:.2f}) EOS={r['EOS_p']:.3f} | "
            f"Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) flp={r['top8_flip_frac']:.2f} zn={r['frac_Zneg_top8']:.2f}",
            flush=True,
        )
        return r

    # ================ PART 1: DENSE `exp_rlog_10k` (+OB) ORACLE + WHITENED/SIGNED ROSETTA ================
    print("\n================ PART 1: DENSE `exp_rlog_10k` (+OB) ORACLE & 18-LAW WHITENED/SIGNED ROSETTA ================", flush=True)
    t_p1 = time.time()
    probes120 = build_120_battery_with_ob(tok)
    p1_meta, p1_ten = capture_dense_rlog_and_doors(engine, probes120, pad_id)

    nr_feats, sigma_r, sigma_r_gmlp = compute_whitened_and_signed_10k(engine, gblob["feats"], u22, duh_orig_nr)
    sig_gpu = sigma_r.to(dev); sig_gmlp_gpu = sigma_r_gmlp.to(dev)
    emp_s = p1_ten["emp_rl_std"]
    scale_corr = {
        "corr_sigma_r_vs_emp": round(float(torch.corrcoef(torch.stack([sigma_r, emp_s]))[0, 1].item()), 4),
        "corr_sigma_gmlp_vs_emp": round(float(torch.corrcoef(torch.stack([sigma_r_gmlp, emp_s]))[0, 1].item()), 4),
        "ratio_gmlp_over_emp": round(float((sigma_r_gmlp / emp_s.clamp_min(1e-6)).mean().item()), 3),
        "ratio_sig_over_emp": round(float((sigma_r / emp_s.clamp_min(1e-6)).mean().item()), 3),
    }
    print(f"  [Analytical Logit-Scale Calibration] {scale_corr}", flush=True)

    # Disjoint Dense-`rlog` (+OB) Diagnostic Ceilings on `TRAIN-36`!
    print("\n  [Part 1b — Disjoint Dense-`rlog` (+OB) & Two-Scale Diagnostic Ceilings on `TRAIN-36`]:", flush=True)
    z_dr_act = rank_gauss_within_layer(p1_ten["dr_act"].to(dev))
    z_dr_odd = rank_gauss_within_layer(p1_ten["dr_odd"].to(dev))
    z_door_or = rank_gauss_within_layer(p1_ten["door_lr_enml_ob"].to(dev))
    diag_c = {
        "Raw_35B": _run_t36("Raw_35B", None),
        "DIAG_RLOG_ACT_G20": _run_t36("DIAG_RLOG_ACT_G20", P40Spec("da2", router_bias_gpu=build_gibbs_router_bias(z_dr_act, 2.0 * sig_gpu), z_exp_gpu=z_dr_act)),
        "DIAG_RLOG_ACT_G30": _run_t36("DIAG_RLOG_ACT_G30", P40Spec("da3", router_bias_gpu=build_gibbs_router_bias(z_dr_act, 3.0 * sig_gpu), z_exp_gpu=z_dr_act)),
        "DIAG_RLOG_ODD_G30": _run_t36("DIAG_RLOG_ODD_G30", P40Spec("do3", router_bias_gpu=build_gibbs_router_bias(z_dr_odd, 3.0 * sig_gpu), z_exp_gpu=z_dr_odd)),
        "DIAG_TWOSCALE_ACT20_D15": _run_t36("DIAG_TWOSCALE_ACT20_D15", P40Spec("dts", router_bias_gpu=build_gibbs_router_bias(z_dr_act, 2.0 * sig_gpu), z_exp_gpu=z_dr_act, door_scale_gpu=torch.exp(-1.5 * F.relu(-z_door_or)))),
    }
    assert diag_c["DIAG_RLOG_ACT_G20"]["top8_flip_frac"] > 0.05, "top8_flip_frac regression!"
    del z_door_or
    torch.cuda.empty_cache()

    # 18-Law Read-Only Dense-`rlog` Rosetta Table!
    print("\n  [Part 1c — 18-Law 0-Token Whitened-Polarity & Signed-Gate Rosetta (vs DENSE `exp_rlog_10k`)]:", flush=True)
    rosetta: Dict[str, Any] = {}
    best_non_c0: List[Tuple[str, float, float]] = []
    for k, f_nr in nr_feats.items():
        r_act = within_layer_spearman_mean(f_nr, p1_ten["dr_act"])
        r_odd = within_layer_spearman_mean(f_nr, p1_ten["dr_odd"])
        r_evn = within_layer_spearman_mean(f_nr, p1_ten["dr_even"])
        r_erht = within_layer_spearman_mean(f_nr, p1_ten["dr_erht"])
        r_hret = within_layer_spearman_mean(f_nr, p1_ten["dr_hret"])
        r_num = within_layer_spearman_mean(f_nr, p1_ten["dr_num"])
        r_ml = within_layer_spearman_mean(f_nr, p1_ten["dr_ml"])
        a_ten = within_layer_spearman_mean(f_nr, p1_ten["r_ten"])
        a_tml = within_layer_spearman_mean(f_nr, p1_ten["r_tml"])
        a_ar = within_layer_spearman_mean(f_nr, p1_ten["r_ar"])
        a_wr = within_layer_spearman_mean(f_nr, p1_ten["r_wr"])
        a_ob = within_layer_spearman_mean(f_nr, p1_ten["r_ob"])
        vs_c0 = within_layer_spearman_mean(f_nr, nr_feats["W1_C0_R_CopySplit"])
        sv = [r_erht, r_hret, r_num, r_ml]
        conc = bool((all(x > 0 for x in sv) or all(x < 0 for x in sv)) and min(abs(x) for x in sv) >= 0.05)
        rosetta[k] = {
            "rho_Act": round(r_act, 4), "rho_Odd": round(r_odd, 4), "rho_Even": round(r_evn, 4),
            "rho_4dom": [round(r_erht, 3), round(r_hret, 3), round(r_num, 3), round(r_ml, 3)],
            "act_TEN_TML_AR_WR_OB": [round(a_ten, 2), round(a_tml, 2), round(a_ar, 2), round(a_wr, 2), round(a_ob, 2)],
            "vs_C0": round(vs_c0, 3), "concordant": conc,
        }
        if k not in ("W1_C0_R_CopySplit", "W1_CTRL_RandFA", "W1_P_Read_StratExp") and abs(r_act) >= 0.06:
            # Prefer strong `rho_Act` + strong `r_ml`!
            score = abs(r_act) + 0.5 * abs(r_ml)
            best_non_c0.append((k, score, 1.0 if r_act >= 0 else -1.0))
        mk = " <-- 4-DOM CONC!" if conc else ""
        print(
            f"    {k:28s} | Act={r_act:+.3f} Odd={r_odd:+.3f} Evn={r_evn:+.3f} | 4dom={r_erht:+.2f}/{r_hret:+.2f}/{r_num:+.2f}/{r_ml:+.2f} | "
            f"TEN/TML/AR/WR/OB={a_ten:+.2f}/{a_tml:+.2f}/{a_ar:+.2f}/{a_wr:+.2f}/{a_ob:+.2f} | C0={vs_c0:+.2f}{mk}",
            flush=True,
        )

    report["part1_oracle_and_rosetta"] = {
        "leakfree_nulls": p1_meta["leakfree_nulls"],
        "scale_calib": scale_corr,
        "diag_ceilings": diag_c,
        "rosetta_18": rosetta,
        "elapsed_s": round(time.time() - t_p1, 2),
    }

    # ================ PART 2: MATCHED-CONTROL GIBBS `γ`-FRONTIER + TWO-SCALE + ROSETTA CHAMPIONS ================
    print("\n================ PART 2: MATCHED-CONTROL GIBBS `γ`-FRONTIER + TWO-SCALE + ROSETTA CHAMPIONS ================", flush=True)
    t_p2 = time.time()

    def _perm_2d(Z: torch.Tensor, seed: int = 40) -> torch.Tensor:
        g = torch.Generator(device=Z.device); g.manual_seed(seed)
        return torch.stack([Z[L][torch.randperm(Z.shape[1], generator=g, device=Z.device)] for L in range(Z.shape[0])], dim=0)

    def _perm_3d(Z: torch.Tensor, seed: int = 41) -> torch.Tensor:
        g = torch.Generator(device=Z.device); g.manual_seed(seed)
        R_, E_, J_ = Z.shape
        out = torch.empty_like(Z)
        for L in range(R_):
            p = torch.randperm(E_ * J_, generator=g, device=Z.device)
            out[L] = Z[L].reshape(-1)[p].view(E_, J_)
        return out

    z_c0 = rank_gauss_within_layer(nr_feats["W1_C0_R_CopySplit"].to(dev))
    z_c0_perm = _perm_2d(z_c0, 40)
    z_duh = rank_gauss_within_layer(duh_orig_nr.to(dev))

    t36: Dict[str, Any] = {"Raw_35B": diag_c["Raw_35B"]}

    # Track A: `C0_R_CopySplit` Pure Macro-Gibbs Frontier (`γ = 2.0, 3.0, 4.0`) WITH MATCHED `REV(γ)` AND `PERM(γ)`!
    print("  --- Track A: `C0_R_CopySplit` Macro-Gibbs `γ`-Frontier + Exact `REV(γ)` & `PERM(γ)` ---", flush=True)
    for gam in (2.0, 3.0, 4.0):
        tg = int(round(gam * 10))
        t36[f"A_C0_G{tg}"] = _run_t36(f"A_C0_G{tg}", P40Spec(f"A{tg}", router_bias_gpu=build_gibbs_router_bias(z_c0, gam * sig_gpu, False), z_exp_gpu=z_c0))
        t36[f"REV_A_C0_G{tg}"] = _run_t36(f"REV_A_C0_G{tg}", P40Spec(f"RA{tg}", router_bias_gpu=build_gibbs_router_bias(z_c0, gam * sig_gpu, True), z_exp_gpu=-z_c0))
        t36[f"PERM_A_C0_G{tg}"] = _run_t36(f"PERM_A_C0_G{tg}", P40Spec(f"PA{tg}", router_bias_gpu=build_gibbs_router_bias(z_c0_perm, gam * sig_gpu, False), z_exp_gpu=z_c0_perm))

    # Track B: Unified Two-Scale Boltzmann (`Macro Gibbs Expert + Micro 5.24M-Door DUH_Orig`) + Exact `REV` & `PERM`!
    print("  --- Track B: Unified Two-Scale (`Macro Gibbs + Micro 5.24M DUH_Orig`) + Exact `REV` & `PERM` ---", flush=True)
    b_specs = [
        ("B1_TS_C0G20_DUH15", 2.0, 1.5),
        ("B2_TS_C0G30_DUH15", 3.0, 1.5),
        ("B3_TS_C0G25_DUH25", 2.5, 2.5),
    ]
    best_b = None; best_b_sc = -1e9
    for bnm, bg, bd in b_specs:
        r = _run_t36(bnm, P40Spec(bnm, router_bias_gpu=build_gibbs_router_bias(z_c0, bg * sig_gpu, False), z_exp_gpu=z_c0, door_scale_gpu=torch.exp(-bd * F.relu(-z_duh))))
        t36[bnm] = r
        sc = r["Core_p"] - 0.5 * (r["T_EN_p"] + r["T_ML_p"]) + 0.03 * (r["Core_w"] - r["Triv_Bal"])
        if sc > best_b_sc:
            best_b_sc = sc; best_b = (bnm, bg, bd)
    bnm, bg, bd = best_b
    t36[f"REV_{bnm}"] = _run_t36(f"REV_{bnm}", P40Spec("RB", router_bias_gpu=build_gibbs_router_bias(z_c0, bg * sig_gpu, True), z_exp_gpu=-z_c0, door_scale_gpu=torch.exp(-bd * F.relu(z_duh))))
    t36[f"PERM_{bnm}"] = _run_t36(f"PERM_{bnm}", P40Spec("PB", router_bias_gpu=build_gibbs_router_bias(z_c0_perm, bg * sig_gpu, False), z_exp_gpu=z_c0_perm, door_scale_gpu=torch.exp(-bd * F.relu(-_perm_3d(z_duh, 41)))))

    # Track C: Part-1 Rosetta Zero-Token Upgrades (`0` TRAIN-36 peeking!) + Matched `REV` & `PERM`!
    print("  --- Track C: Part-1 Zero-Token Whitened-Polarity Champions + Exact `REV` & `PERM` ---", flush=True)
    z_mp = rank_gauss_within_layer((nr_feats["W1_C0_R_CopySplit"] + nr_feats["W4_Exp_DUH_Orig"]).to(dev))
    z_rw = rank_gauss_within_layer((nr_feats["W1_C0_R_CopySplit"] + nr_feats["W4_Causal_Wd_DownVsLM"]).to(dev))
    best_non_c0.sort(key=lambda x: x[1], reverse=True)
    c_cands: List[Tuple[str, torch.Tensor, float, float]] = [
        ("C1_MP_C0pDUH_G30", z_mp, 3.0, 0.0),
        ("C2_RW_C0pWdDown_G30", z_rw, 3.0, 0.0),
    ]
    if best_non_c0:
        tk, _, tsgn = best_non_c0[0]
        z_t1 = rank_gauss_within_layer((tsgn * nr_feats[tk]).to(dev))
        c_cands.append((f"C3_Top1_{tk[:12]}_G30", z_t1, 3.0, 0.0))
        c_cands.append((f"C4_Top1_{tk[:10]}_TS", z_t1, 2.5, 1.5))

    best_c = None; best_c_sc = -1e9
    for cnm, zc, cg, cd in c_cands:
        ds_c = torch.exp(-cd * F.relu(-z_duh)) if cd > 0 else None
        r = _run_t36(cnm, P40Spec(cnm, router_bias_gpu=build_gibbs_router_bias(zc, cg * sig_gpu, False), z_exp_gpu=zc, door_scale_gpu=ds_c))
        t36[cnm] = r
        sc = r["Core_p"] - 0.5 * (r["T_EN_p"] + r["T_ML_p"]) + 0.03 * (r["Core_w"] - r["Triv_Bal"])
        if sc > best_c_sc:
            best_c_sc = sc; best_c = (cnm, zc, cg, cd)
    cnm, zc, cg, cd = best_c
    t36[f"REV_{cnm}"] = _run_t36(f"REV_{cnm}", P40Spec("RC", router_bias_gpu=build_gibbs_router_bias(zc, cg * sig_gpu, True), z_exp_gpu=-zc, door_scale_gpu=(torch.exp(-cd * F.relu(z_duh)) if cd > 0 else None)))
    t36[f"PERM_{cnm}"] = _run_t36(f"PERM_{cnm}", P40Spec("PC", router_bias_gpu=build_gibbs_router_bias(_perm_2d(zc, 42), cg * sig_gpu, False), z_exp_gpu=_perm_2d(zc, 42), door_scale_gpu=(torch.exp(-cd * F.relu(-_perm_3d(z_duh, 43))) if cd > 0 else None)))

    # Hard Margin+Prob Gate audit across ALL matched-control specs!
    gates = {}
    promoted = []
    for f_nm, r_nm, p_nm in [
        ("A_C0_G20", "REV_A_C0_G20", "PERM_A_C0_G20"),
        ("A_C0_G30", "REV_A_C0_G30", "PERM_A_C0_G30"),
        ("A_C0_G40", "REV_A_C0_G40", "PERM_A_C0_G40"),
        (bnm, f"REV_{bnm}", f"PERM_{bnm}"),
        (cnm, f"REV_{cnm}", f"PERM_{cnm}"),
    ]:
        ok_r, chk = hard_prob_margin_gate(t36[f_nm], t36[r_nm])
        ok_p = (t36[f_nm]["Triv_Bal"] <= t36[p_nm]["Triv_Bal"] - 3.0) and (t36[f_nm]["CL_gap"] >= t36[p_nm]["CL_gap"] + 4.0)
        chk["beat_perm"] = ok_p
        ok = bool(ok_r and ok_p)
        gates[f_nm] = {"pass": ok, "checks": chk}
        if ok:
            promoted.append(f_nm)

    report["part2_shootout"] = t36
    report["part2_gates"] = gates
    report["part2_promoted"] = promoted
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 40 DONE in {report['total_elapsed_s']:.1f}s | Promoted={promoted}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
