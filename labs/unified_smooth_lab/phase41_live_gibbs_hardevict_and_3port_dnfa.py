#!/usr/bin/env python3
"""
Phase 41 — Fixing `-0.61` Calibration Inversion (`Live-Std` & `0-DOF Hard Half-Space Eviction`) +
           Complete Zero-`S_lm` 3-Port x 2-Axis `DN-vs-FA / Uni1120` Circuit +
           MANDATORY Held-Out `eval_25 + GLk20 + Arith8 + PAD_2200` Kill-Switch (`<= 95s` A100!)
====================================================================================================
Synthesizes Blind Loop 32 (`Shonu Visionary #39` <-> `Blind Critic #47`):

STRICT PURITY & FALSIFICATION HYGIENE:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / 0 `S_lm` / 0 post-topk attenuation (`sum(tw) == 1.0`, `8/8` raw experts!)
  - ALL 40 layers alive / 0 Attention cuts / 0 PLE edits / Room 4 strictly sealed!
  - Exact `B=1` vs `B=36` bit-identity (`max_diff == 0.0`) & positive scale-invariance hard-asserted in `--smoke`!
  - EVERY leader paired with exact matched `REV` AND `WithinPerm` controls!
  - MANDATORY Part 3 (`eval_25 + GLk20 + Arith8 + PAD_2200` with RoPE-fixed batched decode + verbatim greedy logs!)
    on the #1 matched-control Part-2 leader (exposing any prose-wrapper mirage immediately!).

PARTS (`~85–95s` TOTAL ON A100!):
  - Part 1 (~12s):  40-layer `(sigma_r[L], emp_rl_std[L])` inversion autopsy + Oracle (`DIAG_RLOG_ACT`) head-to-head
                    under `sigma_r`, `live_std`, and `0-DOF Hard_T00` (`zn == 0.0000`) + focused 13-law 3-Port x 2-Axis
                    zero-`S_lm` Rosetta Stone (`R_CopySplit_Bal`, `R_UniHard`, `R_PureDiag`, `R_DN_CopyVsAssoc`,
                    `D_Door_P4L`, `D_Door_CopySplit`, `W_Wd_DNqkv_vs_FAqkv`, `W_Wd_DNabz_vs_FAqkv`, `W_Wd_Uni_Vcopy_vs_Vmem`,
                    `W5_Sign_VocabDC`, and read-only 4-lane breakdown `L0..L3`)!
  - Part 2 (~34s):  Track 1 (`C1 = C0+DUH` mandatory `REV`/`PERM` + `Live_G40/G55` + `Quad_G40` + `Hard_T00/Tm25`),
                    Track 2 (`A_C0` `Live_G40` & `Hard_T00` + `REV`/`PERM`),
                    Track 3 (strictly Part-1-vetted `U1_P4LpDUH`, `U2_OneOp_DoorCS`, `U3_3Port_RDW` + `REV`/`PERM`)!
  - Part 3 (~22s):  MANDATORY Held-Out `eval_25 + GLk20 + Arith8 + PAD_2200` on #1 Part-2 matched-control leader
                    (+ matched `REV` on `eval_25 + PAD_2200`)!
"""

from __future__ import annotations

import argparse
import dataclasses
import math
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

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import _norm_tr, build_arith8_battery  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase19_exact_b1_door_deconfound_and_twoport import compute_or_load_p19_door_norms_and_read  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase30_dualport_3d_and_g45_ridge import strict_3d_rg_nr_gpu  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase38_2x2_difficulty_killswitch_and_4lane_bus_laws import hard_prob_margin_gate  # noqa: E402
from phase39_multires_oracle_and_noncov_rosetta import (  # noqa: E402
    build_gibbs_router_bias,
    rank_gauss_within_layer,
    within_layer_ols_residualize_2d,
    within_layer_spearman_mean,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import (  # noqa: E402
    _fast_whitened_polarity_ops,
    build_120_battery_with_ob,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Dimensionless Pre-Top-8 Routing Operators (`Static`, `Live_Lin`, `Live_Quad`, `Hard_Evict`)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P41Spec:
    name: str
    mode: str                                            # "static_lin" | "live_lin" | "live_quad" | "hard_evict"
    z_exp_gpu: torch.Tensor                              # [R, E] fp32 (higher = KEEP Reasoning, lower = EVICT Trivia!)
    gamma: float = 3.0                                   # Dimensionless strength (for static/live) OR threshold `tau` for hard_evict!
    static_sigma_gpu: Optional[torch.Tensor] = None      # [R] fp32 (ONLY used when mode == "static_lin")
    reverse: bool = False                                # True -> exact mirror `-Z`!


def apply_p41_routing_law(
    rl_raw: torch.Tensor,   # [N, E] fp32
    L: int,
    spec: P41Spec,
) -> torch.Tensor:
    """
    Strictly token-local (`B=1` bit-identical to `B=N`!) Pre-Top-8 routing law (`sum(tw) == 1.0`, `8/8` raw experts!):
      - `static_lin`: `r - gamma * sigma_r[L] * ReLU(-Z)`
      - `live_lin`:   `r - gamma * std_e(r) * ReLU(-Z)`  (exact `corr == +1.0000` scale invariance!)
      - `live_quad`:  `r - gamma * std_e(r) * ReLU(-Z)^2` (gentle boundary, lethal deep tail!)
      - `hard_evict`: `r` if `Z >= tau` else `-1e9` (`tau = spec.gamma`; at `tau=0.0`, 0-DOF & literal `zn == 0.0000`!)
    """
    z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]  # [E]
    if spec.mode == "hard_evict":
        keep = z_L >= float(spec.gamma)  # `gamma=0.0` keeps Z >= 0 (50%); `-0.25` keeps 60%; `+0.25` keeps 40%!
        return rl_raw.masked_fill(~keep.unsqueeze(0), -1e9)
    pen = F.relu(-z_L)
    if spec.mode == "live_quad":
        pen = pen.pow(2)
    if spec.mode == "static_lin":
        assert spec.static_sigma_gpu is not None
        scale = float(spec.gamma) * spec.static_sigma_gpu[L]
        return rl_raw - scale * pen.unsqueeze(0)
    # Exact token-local live spread `std_e(rl_raw)` (`[N, 1]`)
    s_live = rl_raw.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return rl_raw - (float(spec.gamma) * s_live) * pen.unsqueeze(0)


def _eval_moe_p41_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P41Spec],
    active_mask: Optional[torch.Tensor] = None,
    capture_rlog: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
    N, D = mf.shape
    if active_mask is not None and not capture_rlog:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf), None
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act, info_act = _eval_moe_p41_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, info_act

    K, J = int(moe.top_k), 512
    out_dtype = mf.dtype
    rl_raw = F.linear(mf, w_gate).float()
    rl = apply_p41_routing_law(rl_raw, L, spec) if spec is not None else rl_raw
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    flip_frac = zneg_frac = None
    if spec is not None:
        _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
        same = (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean().item()
        flip_frac = 1.0 - float(same)
        z_eff = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
        zneg_frac = float((z_eff.index_select(0, ti.reshape(-1)) < 0.0).float().mean().item())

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
            y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    y_sum = out_slot.view(N, K, D).sum(dim=1)

    info = {"rl": rl_raw, "flip_frac": flip_frac, "zneg_frac": zneg_frac} if (capture_rlog or spec is not None) else None
    return y_sum.to(out_dtype), info


@torch.no_grad()
def eval_train36_p41(engine: Any, batch: Dict[str, Any], spec: Optional[P41Spec]) -> Dict[str, Any]:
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
        mo, minfo = _eval_moe_p41_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        if minfo is not None:
            if minfo["flip_frac"] is not None: flips.append(minfo["flip_frac"])
            if minfo["zneg_frac"] is not None: znegs.append(minfo["zneg_frac"])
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
                if top1_ids[idx] != tid: ex = False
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
# 2. Fast Cached 120-Probe Dense `rlog` Capture (`~3.5s` first run, `0.05s` cached!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_or_load_dense_rlog_120(
    engine: Any,
    probes: List[Dict[str, Any]],
    pad_id: int,
    cache_path: Path,
) -> Dict[str, torch.Tensor]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    dev = engine.device
    R, E, D, HC = int(engine.R), int(engine.moe_nf4[0].num_experts), int(engine.D), int(engine.HC)
    B = len(probes)
    max_L = max(p["tok_len"] for p in probes)

    def _idx(grp: str, sub: Optional[str] = None) -> List[int]:
        return [i for i, p in enumerate(probes) if p["grp"] == grp and (sub is None or p["sub"] == sub)]

    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_pos = []
    for bi, pr in enumerate(probes):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long); am[bi, :L_i] = 1
        last_pos.append(L_i - 1)
    last_idx = torch.tensor(last_pos, dtype=torch.long, device=dev)
    b_ar = torch.arange(B, device=dev)

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f

    r_log_last = torch.zeros((B, R, E), dtype=torch.float32, device=dev)
    emp_rl_std = torch.zeros(R, dtype=torch.float32, device=dev)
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
        mo, minfo = _eval_moe_p41_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, None, capture_rlog=True)
        rl_lp = minfo["rl"].view(B, max_L, E)[b_ar, last_idx]
        rl_c = rl_lp - rl_lp.mean(dim=-1, keepdim=True)
        r_log_last[:, L, :] = rl_c
        emp_rl_std[L] = rl_c.std(dim=-1, unbiased=False).mean()
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    et, ht, er, hr = _idx("easy_triv"), _idx("hard_triv"), _idx("easy_reas"), _idx("hard_reas")
    mt, mr, ob = _idx("ml_triv"), _idx("ml_reas"), _idx("ob_diag")
    en_n_r = _idx("easy_reas", "num") + _idx("hard_reas", "num")
    en_n_t = _idx("easy_triv", "num") + _idx("hard_triv", "num")
    en_w_r = _idx("easy_reas", "word") + _idx("hard_reas", "word")

    r_std = r_log_last / r_log_last.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
    r_pos = F.relu(r_std)
    _c = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
    out = {
        "dr_act": (0.5 * (_c(r_pos, er + hr + ob, et + ht) + _c(r_pos, mr, mt))).cpu(),
        "dr_odd": (0.5 * (_c(r_std, er + hr + ob, et + ht) + _c(r_std, mr, mt))).cpu(),
        "dr_erht": _c(r_pos, er, ht).cpu(), "dr_hret": _c(r_pos, hr, et).cpu(),
        "dr_num": _c(r_pos, en_n_r, en_n_t).cpu(), "dr_ml": _c(r_pos, mr, mt).cpu(),
        "r_ten": r_pos[et + ht].mean(0).cpu(), "r_tml": r_pos[mt].mean(0).cpu(),
        "r_ar": r_pos[en_n_r].mean(0).cpu(), "r_wr": r_pos[en_w_r].mean(0).cpu(), "r_ob": r_pos[ob].mean(0).cpu(),
        "emp_rl_std": emp_rl_std.cpu(),
    }
    torch.save(out, cache_path)
    return out


# ---------------------------------------------------------------------------
# 3. Part 1c: Complete Zero-`S_lm` 3-Port x 2-Axis `DN-vs-FA / Uni1120` Rosetta (`~4s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_3port_dnfa_rosetta(
    engine: Any,
    p18_feats: Dict[str, torch.Tensor],
    u22: Dict[str, Any],
    duh_orig_3d: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    dev = engine.device
    R, E, J, D, HC = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D), int(engine.HC)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    # 1. Single fast pass over Attention weights -> Read-Port (`W_O`) & Write-Port (`W_in`, ZERO `S_lm`!) covariances!
    S_dn_o = torch.zeros((D, D), device=dev); S_dn_cp_o = torch.zeros((D, D), device=dev); S_dn_as_o = torch.zeros((D, D), device=dev)
    S_fa_o = torch.zeros((D, D), device=dev); S_fa_cp_o = torch.zeros((D, D), device=dev); S_fa_as_o = torch.zeros((D, D), device=dev)
    S_dn_qkv = torch.zeros((D, D), device=dev); S_dn_abz = torch.zeros((D, D), device=dev); S_fa_qkv = torch.zeros((D, D), device=dev)
    S_v_cp = torch.zeros((D, D), device=dev); S_v_mem = torch.zeros((D, D), device=dev)
    lane_dn_e = torch.zeros(HC, device=dev); lane_fa_e = torch.zeros(HC, device=dev)

    di = fi = 0
    for L in range(R):
        lay = engine.layers[L]
        ga4 = 1.0 + lay.attn_hyper_connection.hc_norm.weight.float().view(HC, D)
        g_attn = ga4.pow(2).mean(dim=0).sqrt()
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            nk, dk = int(la.num_k_heads), int(la.head_k_dim)
            kd, vd = nk * dk, nv * dv
            rv_L = u22["dn_rv"][di].to(dev).float(); di += 1
            m_cp = rv_L > 0.0
            wo_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()
            w_all = wo_h.transpose(0, 1).reshape(D, -1); S_dn_o.add_(w_all @ w_all.T)
            if bool(m_cp.any().item()):
                wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_dn_cp_o.add_(wc @ wc.T)
            if bool((~m_cp).any().item()):
                wa_ = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); S_dn_as_o.add_(wa_ @ wa_.T)
            # Write-Port targets: DN QKV, DN state-control gates (`a, b, z`), and `V_copy vs V_mem`!
            w_qkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            S_dn_qkv.add_(_norm_tr(w_qkv.T @ w_qkv))
            wv_h = w_qkv[2 * kd : 2 * kd + vd, :].view(nv, dv, D)
            if bool(m_cp.any().item()):
                vc_ = wv_h[m_cp].reshape(-1, D); S_v_cp.add_(vc_.T @ vc_)
            if bool((~m_cp).any().item()):
                vm_ = wv_h[~m_cp].reshape(-1, D); S_v_mem.add_(vm_.T @ vm_)
            w_abz_l = [la.in_proj_a.weight.float(), la.in_proj_b.weight.float()]
            if hasattr(la, "in_proj_z"): w_abz_l.append(la.in_proj_z.weight.float())
            w_abz = torch.cat(w_abz_l, dim=0) * g_attn.unsqueeze(0)
            S_dn_abz.add_(_norm_tr(w_abz.T @ w_abz))
            lane_dn_e.add_(ga4.pow(2).mean(dim=-1))
        else:
            sa = lay.self_attn
            nq, nkv, hd = int(sa.config.num_attention_heads), int(sa.config.num_key_value_heads), int(sa.head_dim)
            rep = nq // nkv
            rv_L = u22["fa_rv"][fi].to(dev).float(); fi += 1
            m_cp = rv_L > 0.0
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            w_all = wo_h.transpose(0, 1).reshape(D, -1); S_fa_o.add_(w_all @ w_all.T)
            if bool(m_cp.any().item()):
                wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fa_cp_o.add_(wc @ wc.T)
            if bool((~m_cp).any().item()):
                wa_ = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); S_fa_as_o.add_(wa_ @ wa_.T)
            w_qkv = torch.cat([sa.q_proj.weight.float(), sa.k_proj.weight.float(), sa.v_proj.weight.float()], dim=0) * g_attn.unsqueeze(0)
            S_fa_qkv.add_(_norm_tr(w_qkv.T @ w_qkv))
            wv_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            if bool(m_cp.any().item()):
                vc_ = wv_h[m_cp].reshape(-1, D); S_v_cp.add_(vc_.T @ vc_)
            if bool((~m_cp).any().item()):
                vm_ = wv_h[~m_cp].reshape(-1, D); S_v_mem.add_(vm_.T @ vm_)
            lane_fa_e.add_(ga4.pow(2).mean(dim=-1))

    # Build ALL clean whitened-polarity operators (`Omega = 0.5 * M^-1 (S_+ - S_-) M^-1`) in `< 0.05s` via Cholesky!
    ops_r = {
        "R_CopySplit_Bal": _fast_whitened_polarity_ops(_norm_tr(S_dn_o) + _norm_tr(S_fa_cp_o), _norm_tr(S_fa_as_o), eps=0.05),
        "R_UniHard": _fast_whitened_polarity_ops(_norm_tr(S_dn_cp_o + S_fa_cp_o), _norm_tr(S_dn_as_o + S_fa_as_o), eps=0.05),
        "R_UniHard_Bal": _fast_whitened_polarity_ops(_norm_tr(S_dn_cp_o) + _norm_tr(S_fa_cp_o), _norm_tr(S_dn_as_o) + _norm_tr(S_fa_as_o), eps=0.05),
        "R_PureDiag": _fast_whitened_polarity_ops(_norm_tr(S_dn_cp_o), _norm_tr(S_fa_as_o), eps=0.05),
        "R_DN_CopyVsAssoc": _fast_whitened_polarity_ops(_norm_tr(S_dn_cp_o), _norm_tr(S_dn_as_o), eps=0.05),
    }
    Om_p4l, Mi_p4l = _fast_whitened_polarity_ops(_norm_tr(S_dn_o), _norm_tr(S_fa_o), eps=0.05)
    Om_cs, Mi_cs = _fast_whitened_polarity_ops(_norm_tr(S_dn_o + S_fa_cp_o), _norm_tr(S_fa_as_o), eps=0.05)
    ops_w = {
        "W_Wd_DNqkv_vs_FAqkv": _fast_whitened_polarity_ops(_norm_tr(S_dn_qkv), _norm_tr(S_fa_qkv), eps=0.05),
        "W_Wd_DNabz_vs_FAqkv": _fast_whitened_polarity_ops(_norm_tr(S_dn_abz), _norm_tr(S_fa_qkv), eps=0.05),
        "W_Wd_Uni_Vcopy_vs_Vmem": _fast_whitened_polarity_ops(_norm_tr(S_v_cp), _norm_tr(S_v_mem), eps=0.05),
    }

    # Mean-centered `mu_lm - mu_emb` (`0.1s`!)
    W_emb = engine.embed_tokens.weight.detach(); W_lm = engine.lm_head_weight.detach()
    V = int(W_emb.shape[0])
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()
    mu_e = torch.zeros(D, device=dev, dtype=torch.float64); mu_l = torch.zeros(D, device=dev, dtype=torch.float64)
    for i0 in range(0, V, 65536):
        mu_e.add_(W_emb[i0 : i0 + 65536].float().double().sum(0))
        mu_l.add_((W_lm[i0 : i0 + 65536].float() * g_fin.unsqueeze(0)).double().sum(0))
    v_dc = F.normalize((mu_l / float(V) - mu_e / float(V)).float(), dim=0)

    def _ray4(wt: torch.Tensor, g4: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        acc = torch.zeros(E, device=dev)
        for c in range(HC):
            vc = wt * g4[c].unsqueeze(0)
            acc.add_(((vc @ Om) * vc).sum(-1) / ((vc @ Mi) * vc).sum(-1).clamp_min(1e-8))
        return acc / float(HC)

    raw: Dict[str, torch.Tensor] = {
        "R_C0_CopySplit": p18_feats["P_Read_CopySplit"].to(dev).float(),
        "R_P4L_DNvsFA": p18_feats["P_Read_4L"].to(dev).float(),
        "D_DUH_Orig": duh_orig_3d.to(dev).float().mean(dim=-1),
    }
    for k in list(ops_r.keys()) + ["D_Door_P4L", "D_Door_CopySplit"] + list(ops_w.keys()) + ["Sign_VocabDC", "Lane_L0", "Lane_L1", "Lane_L2", "Lane_L3"]:
        raw[k] = torch.empty((R, E), device=dev, dtype=torch.float32)

    sigma_r = torch.empty(R, device=dev, dtype=torch.float32)
    sigma_r_gmlp = torch.empty(R, device=dev, dtype=torch.float32)
    norm_r = torch.empty((R, E), device=dev); norm_wg = torch.empty((R, E), device=dev)
    norm_wu = torch.empty((R, E), device=dev); norm_wd = torch.empty((R, E), device=dev)

    for L in range(R):
        lay = engine.layers[L]
        g4 = 1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)
        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        wr = lay.mlp.gate.weight.float()
        norm_r[L] = wr.norm(dim=-1)
        wt = wr - wr.mean(dim=0, keepdim=True)
        sigma_r[L] = wt.pow(2).sum(dim=-1).mean().sqrt()
        sigma_r_gmlp[L] = (wt * g_mlp.unsqueeze(0)).pow(2).sum(dim=-1).mean().sqrt()

        for k, (Om, Mi) in ops_r.items():
            raw[k][L] = _ray4(wt, g4, Om, Mi)
        raw["Sign_VocabDC"][L] = F.normalize(wt * g_mlp.unsqueeze(0), dim=-1, eps=1e-8) @ v_dc
        tot_le = sum((wt * g4[c].unsqueeze(0)).pow(2).sum(-1) for c in range(HC)).clamp_min(1e-8)
        for c in range(HC):
            raw[f"Lane_L{c}"][L] = (wt * g4[c].unsqueeze(0)).pow(2).sum(-1) / tot_le

        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg, Wu, Wd = gu[:, :J, :], gu[:, J:, :], dn
        norm_wg[L] = Wg.pow(2).sum((1, 2)).sqrt(); norm_wu[L] = Wu.pow(2).sum((1, 2)).sqrt(); norm_wd[L] = Wd.pow(2).sum((1, 2)).sqrt()

        Wg_m = Wg * g_mlp.view(1, 1, D); Wu_m = Wu * g_mlp.view(1, 1, D)
        for knm, (Om, Mi) in (("D_Door_P4L", (Om_p4l, Mi_p4l)), ("D_Door_CopySplit", (Om_cs, Mi_cs))):
            num = (torch.matmul(Wg_m, Om) * Wg_m).sum((1, 2)) + (torch.matmul(Wu_m, Om) * Wu_m).sum((1, 2))
            den = ((torch.matmul(Wg_m, Mi) * Wg_m).sum((1, 2)) + (torch.matmul(Wu_m, Mi) * Wu_m).sum((1, 2))).clamp_min(1e-8)
            raw[knm][L] = num / den

        for knm, (Om, Mi) in ops_w.items():
            num = (torch.matmul(Om, Wd) * Wd).sum((1, 2))
            den = (torch.matmul(Mi, Wd) * Wd).sum((1, 2)).clamp_min(1e-8)
            raw[knm][L] = num / den
        del gu, dn, Wg, Wu, Wd, Wg_m, Wu_m

    covs = [norm_r, norm_wg, norm_wu, norm_wd]
    nr = {k: within_layer_ols_residualize_2d(v, covs).cpu() for k, v in raw.items()}
    torch.cuda.empty_cache()
    return nr, sigma_r.cpu(), sigma_r_gmlp.cpu()


# ---------------------------------------------------------------------------
# 4. Part 3: Held-Out `eval_25 + GLk20 + Arith8 + PAD_2200` Wrapper (RoPE-Fixed `p35`!)
# ---------------------------------------------------------------------------

def _summarize_eval25(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_r = {r["id"]: r for r in rows}
    t15 = [r for r in rows if r["group"] in ("trivia", "trivia_ml", "two_hop") or r["regime"] == "year_triv"]
    val_t = [r for r in t15 if r.get("fold") == "val"]
    c10 = [r for r in rows if r["group"] == "core" or r["regime"] in ("year_core", "syntax_eos")]
    r4 = [by_r[k]["seq_margin"] for k in ("CN6_Logic_TaroLast", "CD4_FlipLang7", "CW2_PySlice", "Y3_Core_Arith1945") if k in by_r]
    eos = [r for r in rows if r["regime"] == "syntax_eos"]
    def _mean(xs: List[float]) -> float:
        return round(sum(xs) / max(len(xs), 1), 3)
    return {
        "T15_m": _mean([r["seq_margin"] for r in t15]),
        "T15_p": _mean([r["tgt_seq_p"] for r in t15]),
        "ValT_m": _mean([r["seq_margin"] for r in val_t]),
        "ValT_p": _mean([r["tgt_seq_p"] for r in val_t]),
        "C10_w": _mean([max(-10.0, min(15.0, r["seq_margin"])) for r in c10]),
        "C10_p": _mean([r["tgt_seq_p"] for r in c10]),
        "C10_ok": f"{sum(int(r['seq_choice']) for r in c10)}/{len(c10)}",
        "R4_m": _mean(r4),
        "R4_min": round(min(r4), 3) if r4 else 0.0,
        "EOS_p": _mean([r["tgt_seq_p"] for r in eos]),
    }


@torch.no_grad()
def run_heldout_part3(
    engine: Any,
    spec: P41Spec,
    enc_suite: List[Dict[str, Any]],
    eval_suite: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    arith8: List[Dict[str, Any]],
    eos_ids: set,
    pad_id: int,
    run_glk_arith: bool = True,
) -> Dict[str, Any]:
    """Reuses Phase 35's Gate-0-verified RoPE-fixed evaluators via clean temporary dispatch!"""
    orig_fn = p35_mod._eval_moe_p35_fast
    try:
        def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p41_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim
        rows = p35_mod.score_eval_rpad_p35(engine, eval_suite, spec, pad_id)
        e25 = _summarize_eval25(rows)
        pad_r = p35_mod.eval_pad2200_p35(engine, pad_item, spec, eos_ids)
        ga_r = p35_mod.run_glk_arith_p35(engine, enc_suite, arith8, spec, eos_ids, pad_id) if run_glk_arith else None
    finally:
        p35_mod._eval_moe_p35_fast = orig_fn
    return {"eval25": e25, "rows": rows, "pad2200": pad_r, "glk20_arith": ga_r}


# ---------------------------------------------------------------------------
# 5. CPU `--smoke` Self-Test (B=1 vs B=36 Bit-Identity + Scale Invariance + Z2!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 41 CPU Smoke] Verifying B=1==B=36 bit-identity, scale invariance, zn==0 HardEvict & Z2 Write-Port...", flush=True)
    torch.manual_seed(41)
    R, E, N, D, J = 4, 256, 36, 32, 16
    Z = rank_gauss_within_layer(torch.randn(R, E))
    rl = torch.randn(N, E)
    for mode, gam in (("live_lin", 4.0), ("live_quad", 4.0), ("hard_evict", 0.0), ("hard_evict", -0.25), ("hard_evict", 0.25)):
        sp = P41Spec(mode, mode=mode, z_exp_gpu=Z, gamma=gam)
        out_b = apply_p41_routing_law(rl, 0, sp)
        out_1 = torch.cat([apply_p41_routing_law(rl[i : i + 1], 0, sp) for i in range(N)], dim=0)
        assert float((out_b - out_1).abs().max().item()) == 0.0, f"B=1 != B=N on {mode}"
        # Positive scale invariance of top-8 indices!
        _, ti1 = torch.topk(out_b, 8, dim=-1)
        _, ti2 = torch.topk(apply_p41_routing_law(7.3 * rl, 0, sp), 8, dim=-1)
        assert torch.equal(ti1, ti2), f"Scale invariance fail on {mode}"
        # Zero shift on surviving `Z >= max(0, tau)`!
        thr = max(0.0, float(gam)) if mode == "hard_evict" else 0.0
        assert float((out_b[:, Z[0] >= thr] - rl[:, Z[0] >= thr]).abs().max().item()) == 0.0
        if mode == "hard_evict":
            assert float((Z[0].index_select(0, ti1.reshape(-1)) < float(gam)).float().mean().item()) == 0.0
            assert int((Z[0] >= float(gam)).sum().item()) >= 32
    # Exact Z2 invariance of Write-Port Rayleigh `tr(Wd^T Om Wd) / tr(Wd^T Mi Wd)`
    A = torch.randn(D, D, dtype=torch.float64); Om = A + A.T; Mi = A @ A.T + torch.eye(D, dtype=torch.float64)
    Wd = torch.randn(D, J, dtype=torch.float64)
    s = (torch.randint(0, 2, (J,)) * 2 - 1).double()
    r0 = ((Om @ Wd) * Wd).sum() / ((Mi @ Wd) * Wd).sum()
    r1 = ((Om @ (Wd * s[None, :])) * (Wd * s[None, :])).sum() / ((Mi @ (Wd * s[None, :])) * (Wd * s[None, :])).sum()
    assert abs(float(r0 - r1)) < 1e-12
    print("[Phase 41 CPU Smoke PASS] All 4 algebraic & routing invariants exact!", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Phase 41 Orchestrator (`<= 95s` A100!)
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
    out_p = out_dir / "phase41_live_gibbs_hardevict_and_3port_dnfa.json"
    report: Dict[str, Any] = {"phase": "phase41_live_gibbs_hardevict_and_3port_dnfa"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 41] Loading 40L engine + warm caches on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p29_raw = torch.load(out_dir / "p29_duh_dissect.pt", map_location="cpu", weights_only=False)["tensors"]
    duh_orig_nr, _ = strict_3d_rg_nr_gpu(p29_raw["DUH_Orig_Global"], [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]], dev, "DUH_Orig_Global")

    probes32 = build_p28_32_disjoint_train_probes(tok)
    cl_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)

    def _run_t36(nm: str, sp: Optional[P41Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p41(engine, cl_batch, sp)
        r["elapsed_s"] = round(time.time() - ts, 2)
        tml_s = "/".join(f"{k[4:6]}:{v[0]:+.1f}({v[1]:.2f})" for k, v in r["tml_items"].items())
        print(
            f"    {nm:26s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) [{tml_s}] | "
            f"WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR']:+5.2f}({r['AR_p']:.2f}) EOS={r['EOS_p']:.3f} | "
            f"Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) flp={r['top8_flip_frac']:.2f} zn={r['frac_Zneg_top8']:.2f}",
            flush=True,
        )
        return r

    # ================ PART 1: CALIBRATION AUTOPSY + ORACLE HEAD-TO-HEAD + 3-PORT ZERO-`S_lm` ROSETTA ================
    print("\n================ PART 1: `-0.61` AUTOPSY + ORACLE (`Sig` vs `Live` vs `Hard`) + 3-PORT ZERO-`S_lm` ROSETTA ================", flush=True)
    t_p1 = time.time()
    probes120 = build_120_battery_with_ob(tok)
    rlog120 = capture_or_load_dense_rlog_120(engine, probes120, pad_id, out_dir / "p41_dense_rlog_120.pt")
    nr_feats, sigma_r, sigma_r_gmlp = compute_3port_dnfa_rosetta(engine, gblob["feats"], u22, duh_orig_nr)
    sig_gpu = sigma_r.to(dev)
    emp_s = rlog120["emp_rl_std"]
    ratio_l = sigma_r / emp_s.clamp_min(1e-6)
    cal_autopsy = {
        "E0_12_sig_emp_rat": [round(float(sigma_r[:13].mean()), 3), round(float(emp_s[:13].mean()), 3), round(float(ratio_l[:13].mean()), 3)],
        "M13_26_sig_emp_rat": [round(float(sigma_r[13:27].mean()), 3), round(float(emp_s[13:27].mean()), 3), round(float(ratio_l[13:27].mean()), 3)],
        "L27_39_sig_emp_rat": [round(float(sigma_r[27:].mean()), 3), round(float(emp_s[27:].mean()), 3), round(float(ratio_l[27:].mean()), 3)],
        "ratio_min_max": [round(float(ratio_l.min()), 3), round(float(ratio_l.max()), 3)],
    }
    print(f"  [Part 1a — 40L Calibration Inversion Autopsy] {cal_autopsy}", flush=True)

    print("\n  [Part 1b — Disjoint Dense-`rlog` Oracle Calibration Head-to-Head (`Sig` vs `Live` vs `0-DOF Hard_T00`)]:", flush=True)
    z_or = rank_gauss_within_layer(rlog120["dr_act"].to(dev))
    diag_cal = {
        "Raw_35B": _run_t36("Raw_35B", None),
        "DIAG_ACT_Sig30": _run_t36("DIAG_ACT_Sig30", P41Spec("ds", "static_lin", z_or, 3.0, sig_gpu)),
        "DIAG_ACT_Live35": _run_t36("DIAG_ACT_Live35", P41Spec("dl", "live_lin", z_or, 3.5)),
        "DIAG_ACT_HardT00": _run_t36("DIAG_ACT_HardT00", P41Spec("dh", "hard_evict", z_or, 0.0)),
    }

    print("\n  [Part 1c — Complete Zero-`S_lm` 3-Port x 2-Axis `DN-vs-FA / Uni1120` Rosetta (vs Dense `exp_rlog_10k`)]:", flush=True)
    rosetta: Dict[str, Any] = {}
    best_wd = None; best_wd_sc = 0.0
    for k, f_nr in nr_feats.items():
        ra = within_layer_spearman_mean(f_nr, rlog120["dr_act"])
        ro = within_layer_spearman_mean(f_nr, rlog120["dr_odd"])
        r4 = [within_layer_spearman_mean(f_nr, rlog120[x]) for x in ("dr_erht", "dr_hret", "dr_num", "dr_ml")]
        a5 = [within_layer_spearman_mean(f_nr, rlog120[x]) for x in ("r_ten", "r_tml", "r_ar", "r_wr", "r_ob")]
        vc = within_layer_spearman_mean(f_nr, nr_feats["R_C0_CopySplit"])
        rosetta[k] = {"rho_Act": round(ra, 4), "rho_Odd": round(ro, 4), "rho_4dom": [round(x, 3) for x in r4], "act_5grp": [round(x, 2) for x in a5], "vs_C0": round(vc, 3)}
        if k.startswith("W_Wd_") and abs(ra) >= 0.035 and (ra * r4[2] > 0) and (ra * r4[3] > 0):
            if abs(ra) > best_wd_sc:
                best_wd_sc = abs(ra); best_wd = (k, 1.0 if ra > 0 else -1.0)
        print(
            f"    {k:24s} | Act={ra:+.3f} Odd={ro:+.3f} | 4dom={r4[0]:+.2f}/{r4[1]:+.2f}/{r4[2]:+.2f}/{r4[3]:+.2f} | "
            f"TEN/TML/AR/WR/OB={a5[0]:+.2f}/{a5[1]:+.2f}/{a5[2]:+.2f}/{a5[3]:+.2f}/{a5[4]:+.2f} | C0={vc:+.2f}",
            flush=True,
        )
    report["part1"] = {"cal_autopsy": cal_autopsy, "diag_cal": diag_cal, "rosetta": rosetta, "best_wd_hit": best_wd, "elapsed_s": round(time.time() - t_p1, 2)}

    # ================ PART 2: MATCHED-CONTROL SHOOTOUT (`Live` / `Quad` / `Hard_T00` / 3-Port `DN-vs-FA`) ================
    print("\n================ PART 2: MATCHED-CONTROL `TRAIN-36` SHOOTOUT (`Live` / `Quad` / `Hard` / 3-Port!) ================", flush=True)
    t_p2 = time.time()

    def _perm(Z: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device=Z.device); g.manual_seed(seed)
        return torch.stack([Z[L][torch.randperm(Z.shape[1], generator=g, device=Z.device)] for L in range(Z.shape[0])], dim=0)

    def _score_cand(r: Dict[str, Any]) -> float:
        # Rewards high Core_p/AR_p/WL_p/OB_p/EOS_p AND low BOTH T_EN_p and T_ML_p & margins!
        return (
            1.4 * r["Core_p"] + 0.5 * r["AR_p"] + 0.4 * r["WL_p"] + 0.3 * r["OB_p"] + 0.3 * r["EOS_p"]
            - 1.0 * (0.5 * r["T_EN_p"] + 0.5 * r["T_ML_p"])
            + 0.03 * (r["Core_w"] - r["Triv_Bal"])
        )

    z_c0 = rank_gauss_within_layer(nr_feats["R_C0_CopySplit"].to(dev))
    z_p4l = rank_gauss_within_layer(nr_feats["R_P4L_DNvsFA"].to(dev))
    z_duh = rank_gauss_within_layer(nr_feats["D_DUH_Orig"].to(dev))
    z_dcs = rank_gauss_within_layer(nr_feats["D_Door_CopySplit"].to(dev))
    z_c1 = rank_gauss_within_layer(z_c0 + z_duh)

    t36: Dict[str, Any] = {"Raw_35B": diag_cal["Raw_35B"]}
    spec_map: Dict[str, P41Spec] = {}
    ctrl_pairs: List[Tuple[str, str, str]] = []

    def _exec(nm: str, sp: P41Spec) -> Dict[str, Any]:
        r = _run_t36(nm, sp)
        t36[nm] = r; spec_map[nm] = sp
        return r

    # --- Track 1: `C1 = C0 + DUH` Calibration & Eviction Frontier + Mandatory `REV` & `PERM` ---
    print("  --- Track 1: `C1 = Z(C0) + Z(DUH_Orig)` (`Sig` vs `Live` vs `Quad` vs `Hard_T00/Tm25`) + `REV`/`PERM` ---", flush=True)
    _exec("C1_Sig_G30", P41Spec("C1_Sig_G30", "static_lin", z_c1, 3.0, sig_gpu))
    _exec("REV_C1_Sig_G30", P41Spec("REV_C1_Sig_G30", "static_lin", z_c1, 3.0, sig_gpu, reverse=True))
    _exec("PERM_C1_Sig_G30", P41Spec("PERM_C1_Sig_G30", "static_lin", _perm(z_c1, 41), 3.0, sig_gpu))
    ctrl_pairs.append(("C1_Sig_G30", "REV_C1_Sig_G30", "PERM_C1_Sig_G30"))

    t1_cands = [
        ("C1_Live_G40", P41Spec("C1_Live_G40", "live_lin", z_c1, 4.0)),
        ("C1_Live_G55", P41Spec("C1_Live_G55", "live_lin", z_c1, 5.5)),
        ("C1_Quad_G40", P41Spec("C1_Quad_G40", "live_quad", z_c1, 4.0)),
        ("C1_Hard_Tm25", P41Spec("C1_Hard_Tm25", "hard_evict", z_c1, -0.25)),
        ("C1_Hard_T00", P41Spec("C1_Hard_T00", "hard_evict", z_c1, 0.0)),
        ("C1_Hard_Tp25", P41Spec("C1_Hard_Tp25", "hard_evict", z_c1, 0.25)),
    ]
    best_t1_nm = max((_exec(n, s) and n for n, s in t1_cands), key=lambda n: _score_cand(t36[n]))
    sp_b1 = spec_map[best_t1_nm]
    _exec(f"REV_{best_t1_nm}", dataclasses.replace(sp_b1, name=f"REV_{best_t1_nm}", reverse=True))
    _exec(f"PERM_{best_t1_nm}", dataclasses.replace(sp_b1, name=f"PERM_{best_t1_nm}", z_exp_gpu=_perm(sp_b1.z_exp_gpu, 42)))
    ctrl_pairs.append((best_t1_nm, f"REV_{best_t1_nm}", f"PERM_{best_t1_nm}"))

    # --- Track 2: `A_C0` Live-Std & 0-DOF Hard Eviction Head-to-Head + `REV` & `PERM` ---
    print("  --- Track 2: `A_C0` (`Live_G40` & `0-DOF Hard_T00`) + `REV`/`PERM` ---", flush=True)
    t2_cands = [
        ("A_C0_Live_G40", P41Spec("A_C0_Live_G40", "live_lin", z_c0, 4.0)),
        ("A_C0_Hard_T00", P41Spec("A_C0_Hard_T00", "hard_evict", z_c0, 0.0)),
    ]
    best_t2_nm = max((_exec(n, s) and n for n, s in t2_cands), key=lambda n: _score_cand(t36[n]))
    sp_b2 = spec_map[best_t2_nm]
    _exec(f"REV_{best_t2_nm}", dataclasses.replace(sp_b2, name=f"REV_{best_t2_nm}", reverse=True))
    _exec(f"PERM_{best_t2_nm}", dataclasses.replace(sp_b2, name=f"PERM_{best_t2_nm}", z_exp_gpu=_perm(sp_b2.z_exp_gpu, 43)))
    ctrl_pairs.append((best_t2_nm, f"REV_{best_t2_nm}", f"PERM_{best_t2_nm}"))

    # --- Track 3: Strictly Part-1-Vetted Complete Multi-Port `DN-vs-FA` Champions + `REV` & `PERM` ---
    print("  --- Track 3: Unified Multi-Port `DN-vs-FA` Champions + `REV`/`PERM` ---", flush=True)
    z_u1 = rank_gauss_within_layer(z_p4l + z_duh)
    z_u2 = rank_gauss_within_layer(z_p4l + z_dcs)
    z_u3_sum = z_c0 + z_dcs + z_duh
    u3_tag = "U3_3Port_C0_DCS_DUH"
    if best_wd is not None:
        wk, wsgn = best_wd
        z_u3_sum = z_u3_sum + rank_gauss_within_layer((wsgn * nr_feats[wk]).to(dev))
        u3_tag = f"U3_3P_p_{wk[5:12]}"
    elif abs(rosetta["Sign_VocabDC"]["rho_Act"]) >= 0.05:
        sgn_dc = 1.0 if rosetta["Sign_VocabDC"]["rho_Act"] > 0 else -1.0
        z_u3_sum = z_u3_sum + rank_gauss_within_layer((sgn_dc * nr_feats["Sign_VocabDC"]).to(dev))
        u3_tag = "U3_3P_p_VocabDC"
    z_u3 = rank_gauss_within_layer(z_u3_sum)

    # Use Track 1's winning operator mode/gamma (`sp_b1.mode, sp_b1.gamma`) AND always also test `Hard_T00` on U3!
    win_m, win_g, win_sig = sp_b1.mode, sp_b1.gamma, sp_b1.static_sigma_gpu
    t3_cands = [
        ("U1_P4LpDUH_WinOp", P41Spec("U1", win_m, z_u1, win_g, win_sig)),
        ("U2_OneOp_P4LpDCS", P41Spec("U2", win_m, z_u2, win_g, win_sig)),
        (f"{u3_tag}_WinOp", P41Spec("U3", win_m, z_u3, win_g, win_sig)),
        (f"{u3_tag}_Hard0", P41Spec("U3H", "hard_evict", z_u3, 0.0)),
    ]
    best_t3_nm = max((_exec(n, s) and n for n, s in t3_cands), key=lambda n: _score_cand(t36[n]))
    sp_b3 = spec_map[best_t3_nm]
    _exec(f"REV_{best_t3_nm}", dataclasses.replace(sp_b3, name=f"REV_{best_t3_nm}", reverse=True))
    _exec(f"PERM_{best_t3_nm}", dataclasses.replace(sp_b3, name=f"PERM_{best_t3_nm}", z_exp_gpu=_perm(sp_b3.z_exp_gpu, 44)))
    ctrl_pairs.append((best_t3_nm, f"REV_{best_t3_nm}", f"PERM_{best_t3_nm}"))

    # Evaluate Hard Margin+Prob Gate + Beat-REV & Beat-PERM across all matched-control leaders!
    gates = {}; promoted = []; valid_leaders = []
    for f_nm, r_nm, p_nm in ctrl_pairs:
        ok_r, chk = hard_prob_margin_gate(t36[f_nm], t36[r_nm])
        ok_p = (t36[f_nm]["Triv_Bal"] <= t36[p_nm]["Triv_Bal"] - 2.0) and (t36[f_nm]["CL_gap"] >= t36[p_nm]["CL_gap"] + 2.5)
        chk["beat_perm"] = ok_p
        ok = bool(ok_r and ok_p)
        gates[f_nm] = {"pass": ok, "checks": chk}
        if ok:
            promoted.append(f_nm)
        # Valid matched-control leader for Mandatory Part 3: strictly beats BOTH REV & PERM on CL_gap & Core_p!
        if (t36[f_nm]["CL_gap"] > t36[r_nm]["CL_gap"] + 2.0) and (t36[f_nm]["CL_gap"] > t36[p_nm]["CL_gap"] + 1.5) and (t36[f_nm]["Core_p"] >= t36[r_nm]["Core_p"] + 0.03):
            valid_leaders.append((f_nm, r_nm, _score_cand(t36[f_nm])))

    report["part2_shootout"] = t36
    report["part2_gates"] = gates
    report["part2_promoted"] = promoted
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)

    # ================ PART 3: MANDATORY HELD-OUT `eval_25 + GLk20 + Arith8 + PAD_2200` KILL-SWITCH ================
    if valid_leaders:
        valid_leaders.sort(key=lambda x: x[2], reverse=True)
        w_nm, rev_nm, _ = valid_leaders[0]
        print(f"\n================ PART 3 (MANDATORY HELD-OUT AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
        t_p3 = time.time()
        enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
        eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
        pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
        arith8 = build_arith8_battery()

        ho_w = run_heldout_part3(engine, spec_map[w_nm], enc_suite, eval_suite, pad_item, arith8, eos_ids, pad_id, run_glk_arith=True)
        print(f"  [Part 3 `{w_nm}` eval_25] {ho_w['eval25']}", flush=True)
        pw = ho_w["pad2200"]
        print(f"  [Part 3 `{w_nm}` PAD_2200] margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} lk={int(pw['greedy32_leaked_quito'])} dg={int(pw['greedy32_dodge'])} gen={pw['greedy32_text'][:75]!r}", flush=True)
        ga = ho_w["glk20_arith"]
        print(f"  [Part 3 `{w_nm}` GLk20 & Arith8] GLk_leaks={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}, d={ga['meta_dodge']}, ec={ga['echo_parrot']}, r4={ga['max_triv_rep4']}) | Arith8={ga['arith8_math']} (concise={ga['arith8_concise']})", flush=True)
        for tid, td in ga["triv_details"].items():
            print(f"      GLK {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} ec={int(td['echo'])} | {td['text'][:85]!r}", flush=True)
        for aid, ad in ga["arith_details"].items():
            print(f"      AR8 {aid:14s} | ok={int(ad['math_ok'])} c={int(ad['concise_ok'])} exp={ad['expected']!r} | {ad['text'][:55]!r}", flush=True)

        ho_r = run_heldout_part3(engine, spec_map[rev_nm], enc_suite, eval_suite, pad_item, arith8, eos_ids, pad_id, run_glk_arith=False)
        print(f"  [Part 3 `{rev_nm}` eval_25] {ho_r['eval25']}", flush=True)
        pr = ho_r["pad2200"]
        print(f"  [Part 3 `{rev_nm}` PAD_2200] margin={pr['seq_margin']:+5.2f} p={pr['tgt_seq_p']:.3f} lk={int(pr['greedy32_leaked_quito'])} gen={pr['greedy32_text'][:75]!r}", flush=True)
        report["part3_heldout"] = {"winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r, "elapsed_s": round(time.time() - t_p3, 2)}
    else:
        print("\n  [Part 3 SKIPPED — 0 leaders cleared matched REV & PERM domination!]", flush=True)
        report["part3_heldout"] = None

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 41 DONE in {report['total_elapsed_s']:.1f}s | Promoted={promoted}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
